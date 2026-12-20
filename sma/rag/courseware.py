"""Import the source PowerPoint as page-citable knowledge with its original media."""

import hashlib
import posixpath
import re
from contextlib import closing
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from PIL import Image

from .media import jpeg
from . import course_gallery

NS = {
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}
RID = "{" + NS["r"] + "}"
MIME = {
    ".png": "image/png",
    ".jpeg": "image/jpeg",
    ".jpg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".wav": "audio/wav",
}
NUMBER = "零〇一二三四五六七八九十两"
FORM = re.compile(rf"^([{NUMBER}0-9]+)\s*[：:]\s*([^，。；：:、]{{1,20}})$")

SCHEMA = """
    CREATE TABLE IF NOT EXISTS course(
        id TEXT PRIMARY KEY, filename TEXT NOT NULL, title TEXT NOT NULL, signature TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS course_page(
        course TEXT REFERENCES course ON DELETE CASCADE, page INTEGER, heading TEXT NOT NULL,
        body TEXT NOT NULL, PRIMARY KEY(course,page));
    CREATE TABLE IF NOT EXISTS course_media(
        id TEXT PRIMARY KEY, course TEXT REFERENCES course ON DELETE CASCADE, name TEXT NOT NULL,
        origin TEXT NOT NULL, mime TEXT NOT NULL, content BLOB NOT NULL, preview BLOB);
    CREATE TABLE IF NOT EXISTS course_figure(
        course TEXT, page INTEGER, position INTEGER, media TEXT REFERENCES course_media ON DELETE CASCADE,
        role TEXT NOT NULL, PRIMARY KEY(course,page,position),
        FOREIGN KEY(course,page) REFERENCES course_page ON DELETE CASCADE);
"""


def key(value):
    return hashlib.sha256(value.encode()).hexdigest()[:32]


def relationships(archive, part):
    folder, name = posixpath.split(part)
    rels = posixpath.join(folder, "_rels", name + ".rels")
    if rels not in archive.namelist():
        return {}
    return {
        rel.get("Id"): posixpath.normpath(
            posixpath.join(folder, rel.get("Target"))
        ).lstrip("/")
        for rel in ET.fromstring(archive.read(rels))
        if rel.get("TargetMode") != "External"
    }


def paragraphs(slide):
    tree = slide.find("p:cSld/p:spTree", NS)
    if tree is None:
        return []
    result = []
    for para in tree.findall(".//a:p", NS):
        line = "".join(
            node.text or "" if node.tag.endswith("}t") else "\n"
            for node in para.iter()
            if node.tag in {"{" + NS["a"] + "}t", "{" + NS["a"] + "}br"}
        ).strip()
        if line:
            result.append(line)
    return result


def heading_for(lines, previous, slide):
    for line in lines:
        clean = "".join(line.split())
        if FORM.fullmatch(clean):
            return clean
        if clean in {
            "简介",
            "预备势",
            "注意事项",
            "二十四式太极拳口令",
            "24式简化太极拳动作",
        }:
            return clean
    for shape in slide.findall(".//p:sp", NS):
        placeholder = shape.find("p:nvSpPr/p:nvPr/p:ph", NS)
        if placeholder is not None and placeholder.get("type") in {"title", "ctrTitle"}:
            title = "".join(shape.itertext()).strip()
            if title and len(title) <= 36 and not re.search(r"[。；：]", title):
                return title
    if lines and (not previous or lines == ["周而复始", "生生不息"]):
        return " · ".join(lines[:2])[:100]
    return previous or "课件"


def media_links(slide, rels):
    # Background art and transition sounds belong to the page, with their own roles.
    pictures = {id(n) for pic in slide.findall(".//p:pic", NS) for n in pic.iter()}
    seen = set()
    for node in slide.iter():
        part = rels.get(node.get(RID + "embed") or node.get(RID + "link"))
        if not part or not part.startswith("ppt/media/") or part in seen:
            continue
        suffix = PurePosixPath(part).suffix.lower()
        if suffix in MIME:
            seen.add(part)
            role = (
                "audio"
                if suffix == ".wav"
                else "figure"
                if id(node) in pictures
                else "background"
            )
            yield part, role


@dataclass(frozen=True)
class CoursePage:
    course: str
    title: str
    filename: str
    page: int
    heading: str
    body: str
    picture_id: str | None
    media_names: str | None
    selected_id: str | None = None
    selected_name: str | None = None
    frame_asset: str | None = None
    frame_n: int = 0
    phase: str | None = None
    shared_pose: str = ""
    graph_relation: str = ""
    sequence_fact: bool = False

    @property
    def name(self):
        name = f"{self.heading} · 第 {self.page} 页"
        return f"{name} · {self.selected_name}" if self.selected_name else name

    @property
    def url(self):
        anchor = f"#media-{self.selected_id}" if self.selected_id else ""
        return f"/api/rag/courses/{self.course}/pages/{self.page}{anchor}"

    def public(self):
        return {
            "kind": "page",
            "name": self.name,
            "title": self.title,
            "filename": self.filename,
            "page": self.page,
            "heading": self.heading,
            "caption": self.body,
            **({"graph_relation": self.graph_relation} if self.graph_relation else {}),
            **({"phase": self.phase} if self.phase else {}),
            "url": self.url,
            "preview": f"/api/rag/sources/{self.frame_asset}/{self.frame_n}" if self.frame_asset else
            f"/api/rag/course-media/{self.picture_id}/preview"
            if self.picture_id
            else None,
        }


PAGE_SELECT = """
    SELECT p.course,c.title,c.filename,p.page,p.heading,p.body,
        (SELECT media FROM course_figure f WHERE f.course=p.course AND f.page=p.page
         AND role='figure' ORDER BY position LIMIT 1) AS picture_id,
        (SELECT group_concat(m.name,' ') FROM course_figure f JOIN course_media m ON m.id=f.media
         WHERE f.course=p.course AND f.page=p.page) AS media_names
    FROM course_page p JOIN course c ON c.id=p.course
"""


class Courseware:
    def __init__(self, connect):
        self.connect = connect
        with closing(connect()) as db:
            db.executescript(SCHEMA + course_gallery.SCHEMA)

    def discard_inactive_imports(self, active):
        """Drop only PPTX caches created by sync(), leaving independent course records intact."""
        with closing(self.connect()) as db, db:
            cached = db.execute("SELECT id,filename FROM course WHERE filename IS NOT ?", (active,)).fetchall()
            db.executemany("DELETE FROM course WHERE id=?", [
                (course,) for course, filename in cached if course == key("course/" + filename)
            ])

    def sync(self, path, annotations=None):
        path = Path(path)
        original = path.parent / "TaiChi" / "media" / "original"
        digest = hashlib.sha256(b"ppt-pages-v1\0")
        deck_digest = hashlib.sha256()
        with path.open("rb") as stream:
            while block := stream.read(1024 * 1024):
                digest.update(block)
                deck_digest.update(block)
        if original.is_dir():
            for file in sorted(original.iterdir()):
                stat = file.stat()
                digest.update(
                    f"{file.name}/{stat.st_size}/{stat.st_mtime_ns}\n".encode()
                )
        signature = digest.hexdigest()
        course = key("course/" + path.name)
        with closing(self.connect()) as db, db:
            if not db.execute(
                "SELECT 1 FROM course WHERE id=? AND signature=?", (course, signature)
            ).fetchone():
                with ZipFile(path) as archive:
                    self._import(db, archive, course, path.name, signature, original)
            course_gallery.sync_gallery(db, course, deck_digest.hexdigest(), annotations)
            return db.execute(
                "SELECT count(*) FROM course_page WHERE course=?", (course,)
            ).fetchone()[0]

    def _import(self, db, archive, course, filename, signature, original):
        part = "ppt/presentation.xml"
        presentation = ET.fromstring(archive.read(part))
        rels = relationships(archive, part)
        slides = [
            rels[s.get(RID + "id")]
            for s in presentation.findall("p:sldIdLst/p:sldId", NS)
        ]
        if not slides:
            raise ValueError("课件中没有幻灯片")
        # Readers see the old or the complete new edition in one SQLite transaction.
        db.execute("DELETE FROM course WHERE id=?", (course,))
        db.execute(
            "INSERT INTO course VALUES(?,?,?,?)",
            (course, filename, Path(filename).stem, signature),
        )
        section, saved = "", {}
        for number, part in enumerate(slides, 1):
            slide = ET.fromstring(archive.read(part))
            lines = paragraphs(slide)
            section = heading_for(lines, section, slide)
            if number == 1 and lines:
                db.execute("UPDATE course SET title=? WHERE id=?", (section, course))
            heading = section
            if section == "注意事项":
                topic = next(
                    (
                        re.match(rf"^[{NUMBER}]+、([^。]{{1,16}})。", line)
                        for line in lines
                        if "、" in line
                    ),
                    None,
                )
                if topic:
                    heading += " · " + topic[1]
            db.execute(
                "INSERT INTO course_page VALUES(?,?,?,?)",
                (course, number, heading, "\n".join(lines)),
            )
            for index, (media, role) in enumerate(
                media_links(slide, relationships(archive, part))
            ):
                if media not in saved:
                    name = PurePosixPath(media).name
                    content = archive.read(media)
                    local = original / name
                    origin = media
                    if local.is_file() and local.read_bytes() == content:
                        origin = "TaiChi/media/original/" + name
                    mime = MIME[PurePosixPath(media).suffix.lower()]
                    preview = None
                    if mime.startswith("image/"):
                        with Image.open(BytesIO(content)) as image:
                            image.thumbnail((640, 640))
                            preview = jpeg(image.convert("RGB"))
                    asset = saved[media] = key(course + "/" + media)
                    db.execute(
                        "INSERT INTO course_media VALUES(?,?,?,?,?,?,?)",
                        (asset, course, name, origin, mime, content, preview),
                    )
                db.execute(
                    "INSERT INTO course_figure VALUES(?,?,?,?,?)",
                    (course, number, index, saved[media], role),
                )

    def pages(self, *, limit=-1, offset=0):
        with closing(self.connect()) as db:
            rows = db.execute(
                PAGE_SELECT + " ORDER BY p.course,p.page LIMIT ? OFFSET ?",
                (limit, offset),
            )
            return [CoursePage(**dict(row)) for row in rows]

    def pages_for_media(self, names, limit):
        params = ",".join("?" for _ in names)
        with closing(self.connect()) as db:
            rows = db.execute(
                f"""SELECT f.course,f.page,m.id,m.name,m.mime FROM course_figure f
                 JOIN course_media m ON m.id=f.media WHERE lower(substr(m.name,1,instr(m.name,'.')-1))
                 IN ({params}) ORDER BY f.course,f.page,f.position LIMIT ?""",
                (*sorted(names), limit),
            )
            return self._figure_pages(db, rows)

    def pages_for_identical_image(self, path, limit=3):
        with closing(self.connect()) as db:
            size = path.stat().st_size
            if not db.execute(
                "SELECT 1 FROM course_media WHERE mime LIKE 'image/%' AND length(content)=? LIMIT 1",
                (size,),
            ).fetchone():
                return []
            rows = db.execute(
                """SELECT f.course,f.page,m.id,m.name,m.mime FROM course_media m
                   JOIN course_figure f ON f.media=m.id WHERE m.mime LIKE 'image/%'
                   AND length(m.content)=? AND m.content=? ORDER BY f.course,f.page,f.position LIMIT ?""",
                (size, path.read_bytes(), limit),
            )
            return self._figure_pages(db, rows)

    @staticmethod
    def _figure_pages(db, rows):
        result = []
        for row in rows:
            page = dict(
                db.execute(
                    PAGE_SELECT + " WHERE p.course=? AND p.page=?",
                    (row["course"], row["page"]),
                ).fetchone()
            )
            page["picture_id"] = row["id"] if row["mime"].startswith("image/") else None
            result.append(
                CoursePage(**page, selected_id=row["id"], selected_name=row["name"])
            )
        return result

    def detail(self, course, page):
        with closing(self.connect()) as db:
            row = db.execute(
                PAGE_SELECT + " WHERE p.course=? AND p.page=?", (course, page)
            ).fetchone()
            if not row:
                raise KeyError("课件页不存在")
            media = db.execute(
                """SELECT m.id,m.name,m.origin,m.mime,f.role FROM course_figure f
                               JOIN course_media m ON m.id=f.media WHERE f.course=? AND f.page=?
                               ORDER BY f.position""",
                (course, page),
            ).fetchall()
            count = db.execute(
                "SELECT count(*) FROM course_page WHERE course=?", (course,)
            ).fetchone()[0]
        return CoursePage(**dict(row)), media, count

    def media(self, asset, *, thumbnail=False):
        with closing(self.connect()) as db:
            fields = "preview,'image/jpeg'" if thumbnail else "content,mime"
            row = db.execute(
                f"SELECT {fields} FROM course_media WHERE id=?", (asset,)
            ).fetchone()
            if not row or row[0] is None:
                raise KeyError("课件素材不存在")
            return row[0], row[1]
