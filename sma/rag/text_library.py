"""Read the BGE-M3 export in place and return passages with stable PDF citations."""

import json
import re
import sqlite3
import threading
import time
from collections import OrderedDict
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import quote

import httpx
import numpy as np

from .ollama import local_origin
from .retrieval import GENERIC, terms
from . import bge, vector_index

TEXT_RESULT_LIMIT = 8
MOVEMENT_DETAIL = re.compile(
    r"手法|手脚|脚步|步型|重心|姿势|姿态|动作|怎么(?:放|练|做|合)|怎样(?:练|做|配合)|"
    r"\b(?:hands?|feet|footwork|stance|weight|posture|perform)\b", re.I
)
TEACHING_CUE = re.compile(r"[左右双两](?:手|臂|掌|腿|脚|膝|肘)|重心|虚步|弓步|屈膝|沉肩|转腰|后坐|承重")

TEXT_REQUEST = re.compile(
    r"文献|论文|研究|文本库|文本知识库|文本资料库|文字资料|\b(?:pdfs?|papers?|articles?|research|studies|study|text (?:knowledge )?library)\b",
    re.IGNORECASE,
)
STOP = GENERIC | set(
    terms(
        "a an and are as at be by can do does for from how in is it me more of on or tell the to what which with"
    )
)


@dataclass(frozen=True)
class TextPassage:
    id: str
    title: str
    page: int | None
    end: int | None
    excerpt: str
    about_form: str | None = None

    @classmethod
    def from_row(cls, chunk_id, data, excerpt=None):
        doc = json.loads(data)
        return cls(
            chunk_id,
            doc.get("title") or doc.get("document_id") or chunk_id,
            doc.get("page_start"),
            doc.get("page_end"),
            doc.get("text", "") if excerpt is None else excerpt,
        )

    @property
    def name(self):
        if self.page is None:
            return self.title
        pages = (
            f"{self.page}–{self.end}"
            if self.end and self.end != self.page
            else str(self.page)
        )
        return f"{self.title} · p. {pages}"

    def public(self):
        return {
            "kind": "text",
            "chunk_id": self.id,
            "name": self.name,
            "title": self.title,
            "page": self.page,
            "page_end": self.end,
            "caption": self.excerpt,
            "preview": None,
            "url": "/api/rag/text/" + quote(self.id, safe=""),
            **({"about_form": self.about_form} if self.about_form else {}),
        }


def teaching_section(passage, form, aliases, pattern):
    """Keep the requested form's own instructions in a passage that covers several forms."""
    sections = []
    start = None
    for match in pattern.finditer(passage.excerpt):
        if aliases[match[0]] == form:
            if start is None:
                start = match.start()
        elif start is not None:
            section = passage.excerpt[start:match.start()]
            # A comparison with another form can finish a sentence about this one.
            if not re.search(r"(?:比|不同于|相似于|类似于|区别于)\s*[“「《]?$", section):
                sections.append(re.sub(r"(?:下一[动式]|转入|从)\s*[，,:：]?\s*$", "", section))
                start = None
    if start is not None:
        sections.append(passage.excerpt[start:])
    if not sections and form in passage.title and not pattern.search(passage.excerpt):
        sections = [passage.excerpt]
    teaching = [
        s.strip() for s in sections
        if TEACHING_CUE.search(s) and not re.match(r".{2,9}\s*\d+[.．、]\s*(?:复习|学习)", s)
    ]
    if teaching:
        section = max(teaching, key=lambda s: len(set(TEACHING_CUE.findall(s))))
        return replace(passage, excerpt=section)
    return None


class TextLibrary:
    def __init__(self, path, index):
        self.path = Path(path).resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"找不到文本知识库 {self.path}")
        self.uri = self.path.as_uri() + "?mode=ro"
        self.index = Path(index)
        self.faiss_index = None
        self.index_signature = None
        self.encoder_state = "untried"
        self.retry_encoder_after = 0.0
        self.encoder_lock = threading.Lock()
        self.encoder_backend = None
        self.alignment = None
        self.alignment_input = None
        self.encoder_error = None
        self.query_cache = OrderedDict()
        with closing(sqlite3.connect(self.uri, uri=True)) as db:
            self.count = db.execute("SELECT count(*) FROM chunks").fetchone()[0]
            state = json.loads(
                db.execute("SELECT state FROM progress LIMIT 1").fetchone()[0]
            )
            self.model = state["config"]["model"]
            self.revision = state["config"].get("revision")
            self.max_tokens = max(1, min(8192, int(state["config"].get("max_tokens", 1024))))

    def connect(self):
        db = sqlite3.connect(self.index, uri=True, timeout=120)
        db.execute("ATTACH DATABASE ? AS corpus", (self.uri,))
        return db

    def sync(self):
        stat = self.path.stat()
        signature = json.dumps([str(self.path), stat.st_size, stat.st_mtime_ns, 1])
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS indexed_source(signature TEXT)")
            if db.execute("SELECT signature FROM indexed_source").fetchone() != (signature,):
                db.execute("DROP TABLE IF EXISTS passages")
                db.execute("CREATE VIRTUAL TABLE passages USING fts5(words, content='')")
                rows = db.execute("SELECT rowid, excerpt FROM corpus.vectors")
                db.executemany(
                    "INSERT INTO passages(rowid,words) VALUES(?,?)",
                    ((i, " ".join(terms(excerpt))) for i, excerpt in rows),
                )
                db.execute("DELETE FROM indexed_source")
                db.execute("INSERT INTO indexed_source VALUES(?)", (signature,))
            if self.index_signature != signature:
                self.faiss_index = vector_index.text_index(db, self.index.with_suffix(".faiss"), signature, 1024)
                self.index_signature = signature
                self.count = db.execute("SELECT count(*) FROM corpus.chunks").fetchone()[0]

    def vector_status(self):
        return {
            "backend": "faiss",
            "faiss_vectors": self.faiss_index.ntotal if self.faiss_index is not None else 0,
            "model": self.model, "dimension": 1024, "query_encoder": self.encoder_state,
            "query_backend": self.encoder_backend, "alignment_cosine": self.alignment,
            "alignment_input": self.alignment_input,
            "encoder_error": self.encoder_error,
            "lexical_feedback": self.faiss_index is not None and self.encoder_state == "unavailable",
        }

    def detail(self, chunk_id):
        with closing(sqlite3.connect(self.uri, uri=True)) as db:
            row = db.execute(
                "SELECT chunk_id,data FROM chunks WHERE chunk_id=?", (chunk_id,)
            ).fetchone()
        if row is None:
            raise KeyError("找不到这条文献资料")
        return TextPassage.from_row(*row)

    def _alignment_examples(self):
        """Choose short stored windows from different parts of the export."""
        samples = []
        seen = set()
        with closing(sqlite3.connect(self.uri, uri=True)) as db:
            first, last = db.execute("SELECT (SELECT min(rowid) FROM vectors), (SELECT max(rowid) FROM vectors)").fetchone()
            if first is None:
                return samples
            for start in (first, (first + last) // 2, max(first, last - 23)):
                rows = db.execute("""SELECT v.excerpt,v.vector,c.data FROM vectors v JOIN chunks c ON c.id=v.chunk
                                     WHERE v.rowid>=? ORDER BY v.rowid LIMIT 24""", (start,))
                choices = [(s, blob, json.loads(data)) for s, blob, data in rows if s.strip() and s not in seen]
                if not choices:
                    continue
                excerpt, blob, doc = min(choices, key=lambda row: (row[0] != row[2].get("text"), len(row[0])))
                section = doc.get("section_path") or ""
                if isinstance(section, list):
                    section = " > ".join(str(part) for part in section if part)
                context = "\n".join(filter(None, (doc.get("title"), section, excerpt)))
                samples.append((excerpt, context, np.frombuffer(blob, "<f4")))
                seen.add(excerpt)
        return samples

    def _calibrated_vector(self, backend, query):
        samples = self._alignment_examples()
        # Some exports encode only a window, others include its title and section.
        # Require the same document format to agree with every probe. Questions use their own plain text.
        formats = {"excerpt": [p[0] for p in samples], "title_section_excerpt": [p[1] for p in samples]}
        texts = list(dict.fromkeys([*formats["excerpt"], *formats["title_section_excerpt"], query]))
        encoded = dict(zip(texts, self._encode(backend, texts), strict=True))
        if samples:
            expected = bge.unit_vectors([p[2] for p in samples], len(samples))
            scores = {name: float(np.min(np.sum(np.stack([encoded[t] for t in inputs]) * expected, axis=1)))
                      for name, inputs in formats.items()}
            name = max(scores, key=scores.get)
            if scores[name] < .90:
                raise ValueError(f"与原库向量不匹配（余弦 {scores[name]:.3f}）")
            self.alignment_input, self.alignment = name, round(scores[name], 4)
        return encoded[query]

    def query_vector(self, query):
        if self.model != bge.MODEL:
            self.encoder_state = "unavailable"
            return None
        with self.encoder_lock:
            if query in self.query_cache:
                self.query_cache.move_to_end(query)
                return self.query_cache[query]
            if time.monotonic() < self.retry_encoder_after:
                return None
            backends = ("local", "ollama") if self.encoder_backend != "ollama" else ("ollama", "local")
            errors = []
            for backend in backends:
                try:
                    if self.encoder_backend != backend:
                        vector = self._calibrated_vector(backend, query)
                    else:
                        vector = self._encode(backend, [query])[0]
                except (httpx.HTTPError, ImportError, OSError, RuntimeError, KeyError, TypeError, ValueError) as exc:
                    errors.append(f"{backend}: {exc}")
                    continue
                self.encoder_state, self.encoder_backend, self.encoder_error = "ready", backend, None
                self.query_cache[query] = vector
                if len(self.query_cache) > 256:
                    self.query_cache.popitem(last=False)
                return vector
            self.encoder_state, self.encoder_backend = "unavailable", None
            self.alignment, self.alignment_input = None, None
            self.encoder_error = " / ".join(errors)
            self.retry_encoder_after = time.monotonic() + 60
            return None

    def _encode(self, backend, texts):
        if backend == "local":
            folder = bge.checkpoint(self.revision)
            if folder is None:
                raise FileNotFoundError("未找到本地 BGE-M3 权重")
            values = bge.load_local(folder).encode(texts, self.max_tokens)
        else:
            origin = local_origin()
            if origin is None:
                raise ValueError("未配置本机 Ollama")
            response = httpx.post(str(origin.join("/api/embed")), trust_env=False,
                                  json={"model": "bge-m3", "input": texts, "keep_alive": -1},
                                  timeout=httpx.Timeout(30, connect=.75))
            response.raise_for_status()
            values = response.json()["embeddings"]
        return bge.unit_vectors(values, len(texts))

    def nearest(self, vector, limit):
        scores, ids = self.faiss_index.search(vector_index.unit_rows([vector]), limit)
        return [int(i) for score, i in zip(scores[0], ids[0]) if i >= 0 and score >= 0.5]

    def search(self, query, limit):
        if limit <= 0:
            return []
        candidates = max(limit * 8, 32)
        words = list(
            dict.fromkeys(
                w for w in terms(TEXT_REQUEST.sub(" ", query)) if w not in STOP
            )
        )[:48]
        expression = " OR ".join(f'"{w}"' for w in words)
        with closing(self.connect()) as db:
            lexical = (
                [
                    r[0]
                    for r in db.execute(
                        "SELECT rowid FROM passages WHERE passages MATCH ? ORDER BY rank LIMIT ?",
                        (expression, candidates),
                    )
                ]
                if expression
                else []
            )
            rankings = [lexical]
            vector = self.query_vector(query)
            if (vector is None and self.faiss_index is not None and lexical
                    and self.encoder_state == "unavailable"):
                # Pseudo-relevance feedback uses the export's own embedding space.
                # Distinct chunks avoid over-weighting a split passage.
                seeds = {}
                for rowid in lexical[:12]:
                    chunk, blob = db.execute("SELECT chunk,vector FROM corpus.vectors WHERE rowid=?", (rowid,)).fetchone()
                    seeds.setdefault(chunk, np.frombuffer(blob, dtype="<f4"))
                    if len(seeds) == 4:
                        break
                centroid = sum(v / rank for rank, v in enumerate(seeds.values(), 1))
                if np.linalg.norm(centroid) > 1e-8:
                    vector = centroid
            if vector is not None:
                rankings.append(self.nearest(vector, candidates))
            # Reciprocal rank fusion avoids comparing BM25 weights to cosine similarities.
            scores = {}
            for ranking in rankings:
                for rank, rowid in enumerate(ranking, 1):
                    scores[rowid] = scores.get(rowid, 0) + 1 / (60 + rank)
            hits, seen_chunks, seen_excerpts = [], set(), set()
            for rowid in sorted(scores, key=scores.get, reverse=True):
                row = db.execute(
                    """SELECT c.chunk_id,c.data,v.excerpt FROM corpus.vectors v
                       JOIN corpus.chunks c ON c.id=v.chunk WHERE v.rowid=?""",
                    (rowid,),
                ).fetchone()
                if row is None:
                    continue
                chunk_id, data, excerpt = row
                wording = "".join((excerpt or "").split()).casefold()
                if not wording or chunk_id in seen_chunks or wording in seen_excerpts:
                    continue
                hits.append(TextPassage.from_row(chunk_id, data, excerpt))
                seen_chunks.add(chunk_id)
                seen_excerpts.add(wording)
                if len(hits) == limit:
                    break
            return hits
