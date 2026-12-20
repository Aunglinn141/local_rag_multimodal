"""Persistent media index. Practice uploads are private to the question that names them."""

import hashlib
import math
import os
import re
import sqlite3
import threading
from collections import Counter
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path

from ..storage import staging_dir, uid
from .course_graph import CourseGraph, course_bound
from .courseware import CoursePage, Courseware
from . import pose_match
from .config import KNOWLEDGE_ROOT, PROJECT, annotation_path, source_paths
from .media import IMAGES, VIDEOS, SAMPLING_VERSION, descriptor, jpeg, nearby_video_frames, sample
from .media_vectors import MediaVectors, english_media_query
from .reranker import Reranker
from .retrieval import course_form_aliases, course_matches, related_lesson_pages, single_form_name, terms
from .text_library import MOVEMENT_DETAIL, TEXT_REQUEST, TEXT_RESULT_LIMIT, TextLibrary, teaching_section

PHOTO_REQUEST = re.compile(r"照片|图片|图像|找图|图搜图|\b(?:photos?|pictures?|images?)\b", re.I)
VIDEO_REQUEST = re.compile(r"视频|录像|\bvideos?\b", re.I)
COURSE_REQUEST = re.compile(r"课件|教材|配图|动图|第?\s*[\d一二三四五六七八九十]+\s*页|\b(?:pptx?|slides?|pages?)\b", re.I)


class UploadTooLarge(ValueError):
    pass


@dataclass(frozen=True)
class Source:
    id: str
    name: str
    kind: str
    frame: int
    ms: int | None
    caption: str
    shared_pose: str = ""
    lesson: CoursePage | None = None
    interval_ms: tuple[int, int] | None = None

    def public(self):
        url = self.lesson.url if self.lesson else None
        if self.kind == "video" and self.ms is not None:
            times = self.interval_ms or (self.ms,)
            url = f"/api/rag/videos/{self.id}#t=" + ",".join(f"{t / 1000:.3f}" for t in times)
        return dict(
            media_id=self.id,
            name=self.name,
            kind=self.kind,
            time_ms=self.ms,
            caption=self.caption,
            preview=f"/api/rag/sources/{self.id}/{self.frame}",
            **({"url": url} if url else {}),
            **({"interval_ms": self.interval_ms} if self.interval_ms else {}),
        )


class Library:
    def __init__(self, root, corpus, courseware=None, text_library=None):
        self.root = Path(root).resolve()
        self.corpus, self.course_path, text_library = source_paths(corpus, courseware, text_library)
        self.annotations = annotation_path(self.course_path.parent if self.course_path else self.corpus)
        self.public_uploads = (self.corpus if self.corpus == KNOWLEDGE_ROOT else self.root) / "uploads"
        library_mb = int(os.environ.get("SMA_RAG_LIBRARY_MAX_MB", "1000"))
        if library_mb < 1:
            raise ValueError("SMA_RAG_LIBRARY_MAX_MB 必须为正整数")
        self.upload_limits = {
            "library": library_mb * 1_000_000,
            "practice": 100_000_000,
        }
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = self.root / "library.sqlite"
        self.text_library = TextLibrary(text_library, self.root / "text-search.sqlite") if text_library else None
        self.sync_lock = threading.Lock()
        self.upload_lock = threading.Lock()
        with closing(self.connect()) as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS asset(
                    id TEXT PRIMARY KEY, scope TEXT NOT NULL, name TEXT NOT NULL,
                    kind TEXT NOT NULL, signature TEXT NOT NULL, suffix TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS frame(
                    asset TEXT REFERENCES asset(id) ON DELETE CASCADE, n INTEGER, ms INTEGER,
                    jpeg BLOB NOT NULL, visual BLOB NOT NULL, caption TEXT NOT NULL DEFAULT '',
                    caption_model TEXT NOT NULL DEFAULT '', relevant INTEGER,
                    PRIMARY KEY(asset,n));
                CREATE TABLE IF NOT EXISTS scoring_task(
                    request_key TEXT PRIMARY KEY, task_id TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS video_sampling(
                    asset TEXT PRIMARY KEY REFERENCES asset ON DELETE CASCADE, version INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS frame_embedding(
                    asset TEXT, n INTEGER, encoder TEXT NOT NULL, vector BLOB NOT NULL,
                    PRIMARY KEY(asset,n), FOREIGN KEY(asset,n) REFERENCES frame(asset,n) ON DELETE CASCADE);
                CREATE TABLE IF NOT EXISTS frame_pose(
                    asset TEXT, n INTEGER, encoder TEXT NOT NULL, directions BLOB NOT NULL,
                    PRIMARY KEY(asset,n), FOREIGN KEY(asset,n) REFERENCES frame(asset,n) ON DELETE CASCADE);
            """)
        self.courseware = Courseware(self.connect)
        self.graph_enabled = os.getenv("SMA_RAG_GRAPH", "1") != "0"
        self.course_graph = CourseGraph(self.courseware.pages() if self.graph_enabled and self.course_path else [])
        self.reranker = Reranker()
        self.media_vectors = MediaVectors(self.connect, PROJECT)

    def connect(self):
        db = sqlite3.connect(self.db, timeout=20)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def rows(self, query, args=()):
        with closing(self.connect()) as db:
            return db.execute(query, args).fetchall()

    def save(self, path, asset_id, scope, name, suffix, signature, *, extend_existing=False):
        public_video = suffix in VIDEOS and scope != "practice"
        kind, frames = sample(path, suffix, extended=public_video)
        contents = [
            (asset_id, n, ms, jpeg(image), descriptor(image).tobytes())
            for n, (ms, image) in enumerate(frames)
        ]
        with closing(self.connect()) as db, db:
            if extend_existing:
                db.execute("BEGIN IMMEDIATE")
                current = db.execute("SELECT signature FROM asset WHERE id=?", (asset_id,)).fetchone()
                if not current or current[0] != signature:
                    return
                old = dict(db.execute("SELECT ms,n FROM frame WHERE asset=?", (asset_id,)))
                next_id = max(old.values(), default=-1) + 1
                additions = [r for r in contents if r[2] not in old]
                contents = [(a, next_id+i, ms, pic, vec) for i,(a,_,ms,pic,vec) in enumerate(additions)]
            else:
                db.execute("INSERT OR REPLACE INTO asset VALUES(?,?,?,?,?,?)",
                           (asset_id, scope, name, kind, signature, suffix))
            db.executemany("INSERT INTO frame(asset,n,ms,jpeg,visual) VALUES(?,?,?,?,?)", contents)
            if public_video:
                db.execute("INSERT OR REPLACE INTO video_sampling VALUES(?,?)", (asset_id, SAMPLING_VERSION))
        return dict(
            id=asset_id, name=name, kind=kind, scope=scope, frames=len(contents)
        )

    def sync(self):
        """Refresh only changed corpus files. Replacing a file invalidates its captions."""
        if not self.corpus.is_dir():
            raise ValueError(f"找不到 RAG 资料目录 {self.corpus.name}")
        with self.sync_lock, self.upload_lock:
            if self.text_library:
                self.text_library.sync()
            course_pages = None
            embedded = set()
            if self.course_path:
                course_pages = self.courseware.sync(self.course_path, self.annotations)
                media_root = self.course_path.parent / "TaiChi" / "media"
                if media_root.is_relative_to(self.corpus) or self.corpus.is_relative_to(media_root):
                    embedded = {row["name"].casefold() for row in self.rows(
                        """SELECT m.name FROM course_media m JOIN course c ON c.id=m.course
                           WHERE c.filename=? AND m.origin LIKE 'TaiChi/media/original/%'""",
                        (self.course_path.name,),
                    )}
            self.courseware.discard_inactive_imports(self.course_path.name if self.course_path else None)
            if self.graph_enabled:
                self.course_graph = CourseGraph(self.courseware.pages())
            indexed = {
                r["id"]: r["signature"]
                for r in self.rows(
                    "SELECT id,signature FROM asset WHERE scope='corpus'"
                )
            }
            present, skipped = set(), []
            managed = {r["id"] + r["suffix"] for r in self.rows("SELECT id,suffix FROM asset WHERE scope='library'")}
            outdated = {r["id"]: r for r in self.rows("""SELECT a.* FROM asset a LEFT JOIN video_sampling s ON a.id=s.asset
                WHERE a.kind='video' AND a.scope IN ('corpus','library') AND COALESCE(s.version,0) < ?""", (SAMPLING_VERSION,))}
            for path in sorted(self.corpus.rglob("*")):
                suffix = path.suffix.lower()
                if suffix not in IMAGES | VIDEOS or not path.is_file():
                    continue
                resolved = path.resolve()
                if (
                    not resolved.is_relative_to(self.corpus)
                    or resolved.is_relative_to(self.root / "uploads")
                    or (path.parent == self.public_uploads and path.name in managed)
                ):
                    continue
                if embedded:
                    if path.parent == media_root / "original" and path.name.casefold() in embedded:
                        continue
                    if (path.parent.parent == media_root / "frames"
                            and path.parent.name.casefold() + ".gif" in embedded
                            and re.fullmatch(r"frame_\d+\.png", path.name, re.IGNORECASE)):
                        continue
                name = path.relative_to(self.corpus).as_posix()
                key = hashlib.sha256(name.encode()).hexdigest()[:32]
                try:
                    stat = path.stat()
                    signature = f"{stat.st_size}-{stat.st_mtime_ns}"
                    if indexed.get(key) != signature:
                        self.save(path, key, "corpus", name, suffix, signature)
                    elif key in outdated:
                        present.add(key)
                        self.save(path, key, "corpus", name, suffix, signature, extend_existing=True)
                    present.add(key)
                except (OSError, ValueError) as exc:
                    skipped.append(dict(name=name, reason=str(exc)))
            for key, row in outdated.items():
                if row["scope"] == "library":
                    try:
                        self.save(self.public_uploads / (key + row["suffix"]), key, "library", row["name"],
                                  row["suffix"], row["signature"], extend_existing=True)
                    except (OSError, ValueError) as exc:
                        skipped.append(dict(name=row["name"], reason=str(exc)))
            with closing(self.connect()) as db, db:
                db.executemany(
                    "DELETE FROM asset WHERE id=?",
                    [(key,) for key in indexed.keys() - present],
                )
            frames, _ = self.media_vectors.snapshot()
            summary = dict(indexed=len(present), skipped=skipped)
            if self.text_library:
                summary["text_chunks"] = self.text_library.count
            if course_pages is not None:
                summary["course_pages"] = course_pages
                summary["course_frames"] = sum(r["course"] is not None for r in frames)
            return summary

    def upload(self, stream, filename, scope):
        name = Path((filename or "").replace("\\", "/")).name
        suffix = Path(name).suffix.lower()
        if scope not in {"library", "practice"} or suffix not in IMAGES | VIDEOS:
            raise ValueError("资料类型或文件格式不受支持")
        limit = self.upload_limits[scope]
        uploads = self.public_uploads if scope == "library" else self.root / "uploads"
        uploads.mkdir(exist_ok=True)
        digest = hashlib.sha256(name.encode() + b"\0")
        size = 0
        with staging_dir(uploads) as stage:
            tmp = stage / ("input" + suffix)
            with tmp.open("wb") as out:
                while chunk := stream.read(1024**2):
                    size += len(chunk)
                    if size > limit:
                        raise UploadTooLarge(
                            f"此入口单个文件最大为 {limit // 1_000_000} MB"
                        )
                    digest.update(chunk)
                    out.write(chunk)
            asset_id = digest.hexdigest()[:32] if scope == "library" else uid()
            path = uploads / (asset_id + suffix)
            with self.upload_lock:
                existing = self.rows(
                    """SELECT id,name,kind,scope,count(n) AS frames
                                        FROM asset JOIN frame ON asset.id=frame.asset
                                        WHERE id=? GROUP BY id""",
                    (asset_id,),
                )
                if existing and path.is_file():
                    return dict(existing[0])
                tmp.replace(path)
                try:
                    return self.save(
                        path, asset_id, scope, name[:240], suffix, digest.hexdigest()
                    )
                except BaseException:
                    path.unlink(missing_ok=True)
                    raise

    def practice(self, asset_id):
        rows = self.rows(
            "SELECT * FROM asset WHERE id=? AND scope='practice'", (asset_id,)
        )
        if not rows:
            raise KeyError("本次练习文件不存在")
        return dict(rows[0])

    def library_media(self, asset_id):
        rows = self.rows(
            "SELECT * FROM asset WHERE id=? AND scope!='practice'", (asset_id,)
        )
        if not rows:
            raise KeyError("资料库中没有这份媒体")
        return dict(rows[0])

    def matching_course_figures(self, asset):
        if asset["kind"] != "image":
            return []
        if asset["scope"] == "course":
            with closing(self.connect()) as db:
                rows = db.execute("""SELECT v.course,v.page,m.id,m.name,m.mime FROM course_visual v
                                     JOIN course_media m ON m.id=v.media WHERE v.asset=?""", (asset["id"],))
                return self.courseware._figure_pages(db, rows)
        _, path = self._media_path(asset)
        return self.courseware.pages_for_identical_image(path) if path.is_file() else []

    def frames(self, asset_id, *, overview=False):
        return self.rows(
            "SELECT n,ms,jpeg,visual FROM frame WHERE asset=? ORDER BY n" + (" LIMIT 4" if overview else ""), (asset_id,)
        )

    def _media_path(self, row):
        if row["scope"] == "corpus":
            return self.corpus, self.corpus / row["name"]
        base = self.public_uploads if row["scope"] == "library" else self.root / "uploads"
        return base, base / (row["id"] + row["suffix"])

    def public_video(self, key):
        row = self.library_media(key)
        base, path = self._media_path(row)
        path = path.resolve()
        if row["kind"] != "video" or not path.is_relative_to(base) or not path.is_file():
            raise KeyError("资料视频不存在")
        return path, row["signature"]

    def video_neighbors(self, source):
        try:
            path, signature = self.public_video(source.id)
        except KeyError:
            return []
        return nearby_video_frames(path, signature, source.ms)

    def index_poses(self, stopping=None):
        matcher = pose_match.matcher()
        if not matcher:
            return 0
        identity = matcher.identity
        rows = self.rows("""SELECT a.id,a.signature,f.n FROM asset a JOIN frame f ON f.asset=a.id
                            LEFT JOIN frame_pose p ON p.asset=a.id AND p.n=f.n
                            WHERE a.scope!='practice' AND f.relevant IS NOT 0 AND (p.encoder IS NULL OR p.encoder!=?)""",
                         (identity,))
        count = 0
        with closing(self.connect()) as db:
            for asset, signature, n in rows:
                if stopping is not None and stopping.is_set():
                    break
                image = db.execute("SELECT jpeg FROM frame WHERE asset=? AND n=?", (asset, n)).fetchone()
                if not image:
                    continue
                people = matcher.people(image[0])
                with db:
                    count += db.execute("""INSERT OR REPLACE INTO frame_pose SELECT ?,?,?,? WHERE EXISTS
                        (SELECT 1 FROM asset JOIN frame ON asset.id=frame.asset WHERE asset.id=?
                         AND asset.signature=? AND frame.n=? AND asset.scope!='practice')""",
                                        (asset, n, identity, people.tobytes(), asset, signature, n)).rowcount
        return count

    def pose_scores(self, rows, asset_id, crop):
        if not asset_id or not any(r["directions"] for r in rows):
            return {}
        matcher = pose_match.matcher()
        if matcher is None:
            return {}
        if crop is None:
            asset = self.rows("""SELECT a.kind,p.encoder,p.directions FROM asset a LEFT JOIN frame_pose p
                                 ON p.asset=a.id AND p.n=0 WHERE a.id=?""", (asset_id,))
            if not asset or asset[0][0] != "image":
                return {}
            if asset[0]["encoder"] == matcher.identity:
                query = pose_match.unpack(asset[0]["directions"])
            else:
                query = matcher.query(self.picture(asset_id, 0, library_only=False))
        else:
            query = matcher.query(crop)
        if not len(query) or (crop is None and len(query) > 1):
            return {}
        return {i: matcher.similarity(query, pose_match.unpack(row["directions"]))
                for i, row in enumerate(rows) if row["directions"] and row["pose_encoder"] == matcher.identity}

    def picture(self, key, n, *, library_only=True):
        rows = self.rows(
            """SELECT jpeg FROM frame JOIN asset ON asset.id=frame.asset
                            WHERE asset.id=? AND n=? AND (?=0 OR scope!='practice')""",
            (key, n, int(library_only)),
        )
        if not rows:
            raise KeyError("资料画面不存在")
        return rows[0]["jpeg"]

    def counts(self):
        counts = dict(
            self.rows(
                "SELECT kind,count(*) FROM asset WHERE scope IN ('corpus','library') GROUP BY kind"
            )
        )
        pages = self.rows("SELECT count(*) FROM course_page")[0][0]
        if pages:
            counts["page"] = pages
        if self.text_library:
            counts["text"] = self.text_library.count
        return counts

    def caption_counts(self, identity):
        row = self.rows(
            """SELECT count(*) AS total, count(CASE WHEN caption_model=? THEN 1 END) AS ready
                           FROM frame JOIN asset ON frame.asset=asset.id WHERE scope IN ('corpus','library')""",
            (identity,),
        )[0]
        return dict(row)

    def search_text(self, query, limit, *, form=None, catalog=None, teaching_only=False):
        if limit <= 0:
            return []
        depth = max(24, limit) if self.reranker.enabled else limit

        def rerank(passages):
            return self.reranker.rank(query, passages, lambda p: p.title + "\n" + p.excerpt)[:limit]

        if form is None and not MOVEMENT_DETAIL.search(query):
            return rerank(self.text_library.search(query, depth))
        pages = self.courseware.pages() if catalog is None else catalog
        aliases = course_form_aliases(pages)
        if teaching_only and form:
            aliases.setdefault(form, form)
        form = single_form_name(form or query, aliases)
        if form is None:
            return [] if teaching_only else rerank(self.text_library.search(query, depth))
        pattern = re.compile("|".join(re.escape(a) for a in sorted(aliases, key=len, reverse=True)))
        passages = self.text_library.search(query, max(24, limit))
        focused, seen = [], set()
        for passage in passages:
            result = teaching_section(passage, form, aliases, pattern)
            if result is None:
                continue
            wording = "".join(result.excerpt.split()).casefold()
            if wording in seen:
                continue
            focused.append(result)
            seen.add(wording)
        # Give a named instruction or numbered lesson priority over a passing mention.
        instruction = re.compile(re.escape(form) + r"[”’\x22]?式?\s*(?:要求|动作要领|做法|[。:]?\s*[\n\r]+\s*1)")
        focused.sort(key=lambda p: not instruction.match(p.excerpt))
        return rerank(focused if teaching_only or focused else passages)

    def search(self, query, practice_id=None, limit=None, *, expansion="", subject_picture=None):
        if limit is not None and limit <= 0:
            return []
        if self.text_library and TEXT_REQUEST.search(query):
            return self.search_text(query, TEXT_RESULT_LIMIT if limit is None else limit)
        photo, video = bool(PHOTO_REQUEST.search(query)), bool(VIDEO_REQUEST.search(query))
        course_request = bool(COURSE_REQUEST.search(query))
        media_request = (photo or video) and not course_request
        use_text = self.text_library and not (practice_id or media_request or course_request)
        catalog = self.courseware.pages()
        page_limit = limit
        if page_limit is None:
            page_limit = TEXT_RESULT_LIMIT if use_text else 5
        names = set(re.findall(r"(?<![a-z0-9])(?:image|audio)\d+(?![a-z0-9])", query.casefold()))
        if names and (matches := self.courseware.pages_for_media(names, page_limit)):
            return related_lesson_pages(matches, catalog, query, page_limit)
        pages, targeted = course_matches(catalog, query, expansion)
        if self.graph_enabled and not (practice_id or photo or video):
            hits = self.course_graph.search(query, pages, page_limit, self.reranker)
            if hits:
                # A numbered succession is resolved by the course itself. A PDF
                # describing another routine must not override the order.
                if use_text and len(hits) < page_limit and not course_bound(query, hits):
                    hits.extend(self.search_text(query, page_limit - len(hits), catalog=catalog))
                return hits
        if targeted and (course_request or not (media_request or practice_id)):
            # A section can span five pages, including the closing set of oral cues.
            hits = related_lesson_pages([p for _, p in pages], catalog, query, page_limit)
            if use_text and len(hits) < page_limit:
                hits.extend(self.search_text(query, page_limit - len(hits), catalog=catalog))
            return hits
        if limit is None:
            limit = TEXT_RESULT_LIMIT if use_text else 3
            if media_request and photo != video and re.search(
                r"一[张段幅部个]|\b(?:a|an|one)\s+(?:photo|picture|image|video)\b", query, re.I
            ):
                limit = 1
        rows, frame_index = self.media_vectors.snapshot()
        english = english_media_query(query, expansion) if media_request and not practice_id else ""
        poses = self.pose_scores(rows, practice_id, subject_picture)
        # When a type is requested, even a short video must compete within that type.
        depth = len(rows) if media_request or poses else max(limit * 8, 32)
        image_scores, text_scores = self.media_vectors.scores(frame_index, practice_id, english, depth, subject_picture)
        query_terms = set(terms(query + " " + expansion))
        documents, frequency = [], Counter()
        for row in rows:
            kind = "照片 图片 image photo" if row["kind"] == "image" else "视频 video"
            words = set(terms(f"{row['name']} {row['caption']} {kind}"))
            documents.append(words)
            frequency.update(words)
        weights = {
            word: math.log1p((len(rows) + 0.5) / (frequency[word] + 0.5))
            for word in query_terms
            if frequency[word]
        }
        ranked = []
        for pos, (row, words) in enumerate(zip(rows, documents)):
            if row["id"] == practice_id or (media_request and photo != video
                    and row["kind"] != ("image" if photo else "video")):
                continue
            lex = sum(weights[w] for w in words & weights.keys()) / max(
                sum(weights.values()), 1
            )
            if lex or pos in image_scores or pos in text_scores:
                score = lex + 0.7 * image_scores.get(pos, 0) + text_scores.get(pos, 0) + pose_match.WEIGHT * poses.get(pos, 0)
                ranked.append((score, row))
        hits, seen = ([] if media_request else list(pages)), set()
        page_lookup = {(p.course, p.page): p for p in catalog}
        ranked.sort(key=lambda item: -item[0])
        for score, row in ranked:
            if row["id"] in seen:
                continue
            page = page_lookup.get((row["course"], row["page"]))
            if page:
                page = replace(page, picture_id=row["id"], selected_id=row["id"], selected_name=row["figure_name"],
                               frame_asset=row["id"], frame_n=row["n"],
                               phase=row["caption"].removeprefix(page.heading + " · ") if row["caption"] != page.heading else None)
            source = Source(row["id"], row["name"], row["kind"], row["n"], row["ms"], row["caption"],
                            lesson=page)
            hits.append((score, page if page and not media_request else source))
            seen.add(row["id"])
            if len(seen) == limit:
                break
        ranked = [hit for _, hit in sorted(hits, key=lambda item: -item[0])[:limit]]
        if use_text:
            text_hits = self.search_text(query, limit, catalog=catalog)
            # Include the best course/media match when both libraries have evidence.
            if ranked and text_hits and limit > 1:
                return [text_hits[0], ranked[0], *text_hits[1:], *ranked[1:]][:limit]
            return text_hits or ranked
        return ranked

    def caption_index(self, model, stopping=None):
        """Resume enrichment after interruption, skipping already described frames."""
        rows = self.rows(
            """SELECT asset,n,signature FROM frame JOIN asset ON frame.asset=asset.id
                            WHERE scope IN ('corpus','library') AND caption_model!=? ORDER BY name,n""",
            (model.identity,),
        )
        done = 0
        for row in rows:
            if stopping is not None and stopping.is_set():
                break
            image = self.picture(row["asset"], row["n"])
            caption, relevant = model.caption(image)
            with closing(self.connect()) as db, db:
                updated = db.execute(
                    """UPDATE frame SET caption=?,relevant=?,caption_model=?
                    WHERE asset=? AND n=? AND EXISTS(SELECT 1 FROM asset WHERE id=? AND signature=?)""",
                    (
                        caption,
                        relevant,
                        model.identity,
                        row["asset"],
                        row["n"],
                        row["asset"],
                        row["signature"],
                    ),
                )
                done += updated.rowcount
        return done
