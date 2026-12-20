import contextlib
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import time
import uuid


def uid():
    return uuid.uuid4().hex


def workspace_signature(root, ui, *sources):
    location = os.path.normcase(str(Path(root).resolve()))
    parts = [location, str(ui), *(os.path.normcase(str(p)) if p else "" for p in sources)]
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


def lock_file(file):
    """Acquire an exclusive, nonblocking lock until this file is closed."""
    file.seek(0)
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)


@contextlib.contextmanager
def staging_dir(parent):
    """Inherit the private storage directory's ACL on Windows."""
    import shutil

    path = Path(parent) / (".stage-" + uid())
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path)


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


@contextlib.contextmanager
def atomic(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".stage-", suffix=path.suffix)
    os.close(fd)
    tmp = Path(name)
    try:
        yield tmp
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path, obj):
    with atomic(path) as tmp:
        tmp.write_text(encode(obj), encoding="utf8")


def read_json(path):
    return Path(path).read_text(encoding="utf8")


def arrays(destination, **kwargs):
    import numpy as np

    with atomic(destination) as tmp:
        np.savez_compressed(tmp, **kwargs)


class Store:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = self.root / "sma.sqlite"
        with self.transaction() as con:
            con.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS config(id TEXT PRIMARY KEY, data TEXT NOT NULL, created REAL, active INTEGER);
            CREATE TABLE IF NOT EXISTS media(id TEXT PRIMARY KEY, owner TEXT, sha TEXT, meta TEXT, source TEXT, consent_at REAL);
            CREATE INDEX IF NOT EXISTS media_content ON media(owner,sha);
            CREATE TABLE IF NOT EXISTS task(id TEXT PRIMARY KEY, owner TEXT, kind TEXT, payload TEXT, config TEXT,
              status TEXT, stage TEXT, progress REAL DEFAULT 0, attempt INTEGER DEFAULT 0, cancel INTEGER DEFAULT 0,
              lease_until REAL DEFAULT 0, after_at REAL DEFAULT 0, error_code TEXT, error TEXT, created REAL, result TEXT);
            CREATE INDEX IF NOT EXISTS task_queue ON task(status,after_at,created);
            CREATE TABLE IF NOT EXISTS reference(id TEXT, version INTEGER, owner TEXT, task TEXT UNIQUE, media TEXT,
              meta TEXT, status TEXT, reviewer TEXT, signature TEXT, artifact TEXT, quality TEXT, PRIMARY KEY(id,version));
            CREATE TABLE IF NOT EXISTS assessment(id TEXT PRIMARY KEY, owner TEXT, media TEXT, ref TEXT, version INTEGER,
              task TEXT UNIQUE, report TEXT);
            CREATE TABLE IF NOT EXISTS audit(at REAL, owner TEXT, action TEXT, entity TEXT);
            CREATE TABLE IF NOT EXISTS performance(task TEXT, stage TEXT, seconds REAL, rss_mb REAL, gpu_mb REAL);
            """)

    @contextlib.contextmanager
    def transaction(self):
        con = sqlite3.connect(self.db, timeout=15, isolation_level=None)
        con.row_factory = sqlite3.Row
        try:
            con.execute("BEGIN IMMEDIATE")
            yield con
            con.commit()
        except BaseException:
            con.rollback()
            raise
        finally:
            con.close()

    def rows(self, sql, args=()):
        with contextlib.closing(sqlite3.connect(self.db, timeout=15)) as con:
            con.row_factory = sqlite3.Row
            return [dict(row) for row in con.execute(sql, args)]

    def one(self, sql, args=()):
        rows = self.rows(sql, args)
        return rows[0] if rows else None

    def media_path(self, owner, media_id):
        return self.root / "owners" / owner / "originals" / media_id

    def cache(self, owner, sha):
        return self.root / "owners" / owner / "cache" / sha

    def output(self, owner, assessment):
        return self.root / "owners" / owner / "assessments" / assessment

    def upload(self, source, owner, label, limit):
        from .media import UploadTimeline, VideoTooLarge, check_video_header, front_indexed_mp4, probe

        media_id = uid()
        path = self.media_path(owner, media_id)
        sha = hashlib.sha256()
        size = 0
        header = bytearray()
        receiving = not hasattr(source, "read")
        chunks = source if receiving else iter(lambda: source.read(1024 * 1024), b"")
        timeline = None
        with atomic(path) as tmp, contextlib.ExitStack() as resources:
            with tmp.open("wb") as out:
                for chunk in chunks:
                    size += len(chunk)
                    if size > limit:
                        raise VideoTooLarge(f"单个视频文件上限为 {limit:,} 字节")
                    if len(header) < 4096:
                        had_header = len(header) >= 16
                        header.extend(chunk[:4096 - len(header)])
                        if not had_header and len(header) >= 16:
                            check_video_header(header)
                        if receiving and timeline is None and front_indexed_mp4(header):
                            timeline = UploadTimeline(tmp, resources)
                    sha.update(chunk)
                    out.write(chunk)
                    if timeline:
                        out.flush()
                        timeline.update(size)
            if timeline:
                timeline.update(size, done=True)
            fingerprint = sha.hexdigest()
            known = self.one("SELECT meta FROM media WHERE owner=? AND sha=? LIMIT 1", (owner, fingerprint))
            meta = json.loads(known["meta"]) if known else probe(tmp, timeline)
        try:
            with self.transaction() as db:
                db.execute(
                    "INSERT INTO media VALUES(?,?,?,?,?,?)",
                    (media_id, owner, fingerprint, encode(meta), label, time.time()),
                )
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return media_id, meta
