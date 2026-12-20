"""Cosine search for public frames and the read-only BGE export."""

import os
import tempfile
from pathlib import Path

import faiss
import numpy as np


def unit_rows(values):
    matrix = np.asarray(values, dtype=np.float32, order="C")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("检索向量包含空值或无效数值")
    return np.ascontiguousarray(matrix / norms)


class FrameIndex:
    def __init__(self, values):
        matrix = unit_rows(values)
        self.size, self.dimension = matrix.shape
        self.native = faiss.IndexFlatIP(self.dimension)
        self.native.add(matrix)

    def search(self, queries, limit):
        queries = unit_rows(queries)
        k = min(limit, self.size)
        scores, positions = self.native.search(queries, k)
        best = {}
        for score, position in zip(scores.flat, positions.flat):
            pos = int(position)
            if pos >= 0:
                best[pos] = max(best.get(pos, -1.0), float(score))
        return best


def text_index(db, path, signature, dimension):
    """Publish a complete ID-mapped index. The caller holds the sidecar write lock."""
    db.execute("""CREATE TABLE IF NOT EXISTS faiss_cache(
        signature TEXT, size INTEGER, modified INTEGER, rows INTEGER)""")
    saved = db.execute("SELECT signature,size,modified,rows FROM faiss_cache").fetchone()
    if saved and path.is_file():
        stat = path.stat()
        if tuple(saved[:3]) == (signature, stat.st_size, stat.st_mtime_ns):
            try:
                with path.open("rb") as stream:
                    index = faiss.read_index(faiss.PyCallbackIOReader(stream.read))
                if (isinstance(index, faiss.IndexIDMap) and index.d == dimension
                        and index.ntotal == saved[3] and index.metric_type == faiss.METRIC_INNER_PRODUCT):
                    return index
            except (RuntimeError, OSError):
                pass

    index = faiss.IndexIDMap(faiss.IndexFlatIP(dimension))
    cursor = db.execute("SELECT rowid,vector FROM corpus.vectors ORDER BY rowid")
    while batch := cursor.fetchmany(512):
        matrix = np.stack([np.frombuffer(blob, dtype="<f4", count=-1) for _, blob in batch])
        if matrix.shape[1] != dimension:
            raise ValueError("文本库向量维度与 BGE-M3 不一致")
        ids = np.asarray([rowid for rowid, _ in batch], dtype=np.int64)
        index.add_with_ids(unit_rows(matrix), ids)

    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False) as stream:
            tmp = Path(stream.name)
            faiss.write_index(index, faiss.PyCallbackIOWriter(stream.write))
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    stat = path.stat()
    db.execute("DELETE FROM faiss_cache")
    db.execute("INSERT INTO faiss_cache VALUES(?,?,?,?)", (signature, stat.st_size, stat.st_mtime_ns, index.ntotal))
    return index
