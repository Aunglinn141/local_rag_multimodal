"""Make the actual teaching illustrations searchable without treating draft labels as facts."""

import hashlib
import json
from io import BytesIO
from pathlib import PurePosixPath

from PIL import Image

from .media import descriptor, jpeg


SCHEMA = """
    CREATE TABLE IF NOT EXISTS course_visual(
        asset TEXT PRIMARY KEY REFERENCES asset ON DELETE CASCADE,
        course TEXT NOT NULL, page INTEGER NOT NULL, media TEXT REFERENCES course_media ON DELETE CASCADE,
        FOREIGN KEY(course,page) REFERENCES course_page ON DELETE CASCADE);
    CREATE TRIGGER IF NOT EXISTS remove_course_visual AFTER DELETE ON course_visual BEGIN
        DELETE FROM asset WHERE id=OLD.asset AND scope='course';
    END;
    CREATE TABLE IF NOT EXISTS course_gallery_version(
        course TEXT PRIMARY KEY REFERENCES course ON DELETE CASCADE, signature TEXT NOT NULL);
"""


def sync_gallery(db, course, deck_hash, manifest):
    raw = manifest.read_bytes() if manifest and manifest.is_file() else b""
    version = hashlib.sha256(b"course-visual-v1\0" + raw).hexdigest()
    previous = db.execute("SELECT signature FROM course_gallery_version WHERE course=?", (course,)).fetchone()
    if previous and previous[0] == version:
        return
    existing = {r[0]: r[1] for r in db.execute(
        "SELECT v.asset,a.signature FROM course_visual v JOIN asset a ON v.asset=a.id WHERE v.course=?", (course,)
    )}
    keep = set()
    for line in raw.decode("utf-8-sig").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        source = item.get("source") or {}
        if item.get("include_in_action_search") is not True or source.get("sha256") != deck_hash:
            continue
        name = PurePosixPath(source["part"]).name
        figures = db.execute(
            """SELECT m.id,m.content,f.page,p.heading FROM course_media m
               JOIN course_figure f ON f.media=m.id JOIN course_page p ON p.course=f.course AND p.page=f.page
               WHERE m.course=? AND m.name=? AND f.role='figure' AND m.mime LIKE 'image/%' ORDER BY f.page""",
            (course, name),
        )
        row = next((r for r in figures if r["page"] in source.get("media_pages", [])), None)
        if row is None or hashlib.sha256(row["content"]).hexdigest() != item.get("sha256"):
            continue
        asset, page, heading = row["id"], row["page"], row["heading"]
        caption = heading
        if item.get("reviewer") and item.get("review_status") in {"已复核", "已确认", "approved"}:
            phase = item.get("reviewed_phase") or item.get("phase_draft")
            if isinstance(phase, str) and phase.strip():
                caption += " · " + phase.strip()
        signature = f"{item['sha256']}:{page}:{caption}"
        keep.add(asset)
        if existing.get(asset) == signature:
            continue
        db.execute("DELETE FROM course_visual WHERE asset=?", (asset,))
        db.execute("INSERT INTO asset VALUES(?,?,?,?,?,?)",
                   (asset, "course", f"{heading} · {name}", "image", signature, PurePosixPath(name).suffix.lower()))
        db.execute("INSERT INTO course_visual VALUES(?,?,?,?)", (asset, course, page, asset))
        with Image.open(BytesIO(row["content"])) as image:
            total = getattr(image, "n_frames", 1)
            # Each view links to the same original slide/GIF. Its specific phase is not inferred from the page.
            for n, idx in enumerate(sorted({0, total // 3, 2 * total // 3, total - 1})):
                image.seek(idx)
                frame = image.convert("RGB")
                frame.thumbnail((960, 960))
                db.execute("""INSERT INTO frame(asset,n,jpeg,visual,caption,relevant) VALUES(?,?,?,?,?,1)""",
                           (asset, n, jpeg(frame), descriptor(frame).tobytes(), caption))
    db.executemany("DELETE FROM course_visual WHERE asset=?", [(asset,) for asset in existing.keys() - keep])
    db.execute("INSERT OR REPLACE INTO course_gallery_version VALUES(?,?)", (course, version))
