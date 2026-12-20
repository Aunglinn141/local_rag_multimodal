"""Index reference photographs and video frames in a shared OpenCLIP space."""

import io
import logging
import os
import re
import threading
from contextlib import closing
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from . import vector_index
from .media import descriptor


class OpenClip:
    def __init__(self, path):
        import open_clip
        import torch

        self.torch = torch
        self.lock = threading.Lock()
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained=str(path), device="cpu",
        )
        self.model.eval()
        self.tokenize = open_clip.get_tokenizer("ViT-B-32")
        self.text("a person practicing tai chi")

    def images(self, pictures):
        with self.lock, self.torch.inference_mode():
            images = []
            for picture in pictures:
                with Image.open(io.BytesIO(picture)) as image:
                    images.append(self.preprocess(image.convert("RGB")))
            return self.model.encode_image(self.torch.stack(images), normalize=True).float().numpy()

    def text(self, text):
        with self.lock, self.torch.inference_mode():
            return self.model.encode_text(self.tokenize([text]), normalize=True).float().numpy()


@lru_cache(maxsize=1)
def load_clip(path, size, modified):
    # The shared model is also reused by distinct Library instances in this process.
    return OpenClip(path)


class MediaVectors:
    def __init__(self, connect, project):
        self.connect = connect
        self.weights = Path(os.environ.get("SMA_RAG_CLIP_WEIGHTS") or
                            project / "models" / "clip-vit-b-32-laion2b.safetensors")
        self.encoder = None
        self.encoder_id = ""
        self.encoder_checked = False
        self.encoder_error = None
        self.lock = threading.Lock()
        self.keys = None
        self.index = None

    def _load_encoder(self):
        if self.encoder_checked:
            return
        self.encoder_checked = True
        if not self.weights.is_file():
            self.encoder_error = "未找到 OpenCLIP 权重"
            return
        stat = self.weights.stat()
        try:
            self.encoder = load_clip(self.weights.resolve(), stat.st_size, stat.st_mtime_ns)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            self.encoder_error = str(exc)
            logging.getLogger(__name__).warning("OpenCLIP 加载失败：%s", exc)
            return
        self.encoder_id = f"openclip-vit-b-32-laion2b-v1:{self.weights.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"

    def _build(self, db, rows):
        stored = {}
        if self.encoder is not None:
            stored = {(r[0], r[1]): r[2] for r in db.execute(
                "SELECT asset,n,vector FROM frame_embedding WHERE encoder=?", (self.encoder_id,)
            )}
        computed = []
        vectors = []
        for start in range(0, len(rows), 8):
            batch = rows[start:start + 8]
            missing, pictures = [], []
            for row in batch:
                key = (row["id"], row["n"])
                if key in stored:
                    continue
                column = "jpeg" if self.encoder is not None else "visual"
                blob = db.execute(f"SELECT {column} FROM frame WHERE asset=? AND n=?", key).fetchone()[0]
                if self.encoder is None:
                    stored[key] = blob
                else:
                    missing.append(row)
                    pictures.append(blob)
            if pictures:
                for row, vector in zip(missing, self.encoder.images(pictures), strict=True):
                    key = (row["id"], row["n"])
                    stored[key] = vector.astype("<f4", copy=False).tobytes()
                    computed.append((*key, self.encoder_id, stored[key], row["signature"]))
            vectors.extend(np.frombuffer(stored[row["id"], row["n"]], "<f4") for row in batch)
        return vector_index.FrameIndex(vectors) if vectors else None, computed

    def snapshot(self):
        """Metadata and FAISS positions come from the same public-frame snapshot."""
        with self.lock, closing(self.connect()) as db:
            self._load_encoder()
            db.execute("BEGIN")
            rows = db.execute("""SELECT a.id,a.name,a.kind,a.signature,f.n,f.ms,f.caption,v.course,v.page,m.name AS figure_name,
                p.directions,p.encoder AS pose_encoder
                FROM frame f JOIN asset a ON a.id=f.asset
                LEFT JOIN course_visual v ON v.asset=a.id LEFT JOIN course_media m ON m.id=v.media
                LEFT JOIN frame_pose p ON p.asset=a.id AND p.n=f.n
                WHERE a.scope!='practice' AND f.relevant IS NOT 0 ORDER BY a.name,a.id,f.n""").fetchall()
            keys = tuple((r["id"], r["n"], r["signature"]) for r in rows)
            if keys != self.keys:
                index, computed = self._build(db, rows)
                db.commit()
                if computed:
                    # An upload can be replaced or removed while the encoder is running.
                    with db:
                        db.executemany("""INSERT OR REPLACE INTO frame_embedding(asset,n,encoder,vector)
                            SELECT ?1,?2,?3,?4 WHERE EXISTS (SELECT 1 FROM asset JOIN frame ON asset.id=frame.asset
                            WHERE asset.id=?1 AND frame.n=?2 AND asset.signature=?5 AND asset.scope!='practice')""",
                            computed)
                self.index, self.keys = index, keys
            return rows, self.index

    def _query_images(self, asset):
        with closing(self.connect()) as db:
            if self.encoder is None:
                return [np.frombuffer(row[0], "<f4") for row in db.execute(
                    "SELECT visual FROM frame WHERE asset=? ORDER BY n", (asset,))]
            rows = db.execute("""SELECT e.vector, CASE WHEN e.vector IS NULL THEN f.jpeg END AS jpeg
                FROM frame f LEFT JOIN frame_embedding e ON e.asset=f.asset AND e.n=f.n AND e.encoder=?
                WHERE f.asset=? ORDER BY f.n""", (self.encoder_id, asset)).fetchall()
        missing = [row["jpeg"] for row in rows if row["vector"] is None]
        computed = iter(self.encoder.images(missing)) if missing else iter(())
        return [np.frombuffer(row["vector"], "<f4") if row["vector"] is not None else next(computed) for row in rows]

    def scores(self, index, asset, english_query, limit, subject_picture=None):
        if index is None:
            return {}, {}
        images = {}
        if subject_picture is not None:
            if self.encoder is not None:
                vectors = self.encoder.images([subject_picture])
            else:
                with Image.open(io.BytesIO(subject_picture)) as image:
                    vectors = [descriptor(image)]
            images = index.search(vectors, limit)
        elif asset and (vectors := self._query_images(asset)):
            images = index.search(vectors, limit)
        words = {}
        if self.encoder is not None and english_query:
            # This checkpoint was trained with English captions. The chat router
            # supplies an English visual description for a Chinese media request.
            words = {pos: score for pos, score in index.search(self.encoder.text(english_query), limit).items()
                     if score >= 0.20}
        return images, words

    def status(self):
        rows, index = self.snapshot()
        return {
            "backend": "faiss",
            "model": "OpenCLIP ViT-B-32 laion2b_s34b_b79k" if self.encoder is not None else "spatial-histogram",
            "dimension": index.dimension if index is not None else 512,
            "frames": len(rows), "image_text_aligned": self.encoder is not None,
            "course_frames": sum(row["course"] is not None for row in rows),
            **({"encoder_error": self.encoder_error} if self.encoder_error else {}),
        }


def english_media_query(question, expansion):
    for text in (question, expansion):
        if re.search("[A-Za-z]{2}", text) and not re.search(r"[\u3400-\u9fff]", text):
            return text.strip()[:500]
    return ""
