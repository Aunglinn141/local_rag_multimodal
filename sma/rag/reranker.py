"""Bounded, offline pairwise relevance scoring for the local text and course indexes."""

import logging
import math
import os
import threading
from functools import lru_cache
from pathlib import Path

from .config import PROJECT

MODEL = "BAAI/bge-reranker-v2-m3"
REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
FILES = ["model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json",
         "special_tokens_map.json", "sentencepiece.bpe.model"]
CACHE = PROJECT / "models" / "hub"


def download():
    from huggingface_hub import snapshot_download
    return snapshot_download(MODEL, revision=REVISION, cache_dir=CACHE, allow_patterns=FILES)


def checkpoint():
    explicit = os.getenv("SMA_RAG_RERANKER_WEIGHTS")
    if explicit:
        path = Path(explicit).resolve()
        return path if (path / "model.safetensors").is_file() else None
    from huggingface_hub import try_to_load_from_cache
    cached = try_to_load_from_cache(MODEL, "model.safetensors", revision=REVISION, cache_dir=CACHE)
    return Path(cached).parent if isinstance(cached, str) else None


class CrossEncoder:
    def __init__(self, folder, device):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            folder, local_files_only=True, use_safetensors=True,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        ).eval().to(device)
        self.device = device

    def scores(self, query, documents):
        scores = []
        with self.torch.inference_mode():
            for start in range(0, len(documents), 4):
                batch = documents[start:start + 4]
                pairs = self.tokenizer([query] * len(batch), batch, padding=True,
                                       truncation=True, max_length=512, return_tensors="pt")
                scores.extend(self.model(**pairs.to(self.device)).logits.float().flatten().tolist())
        return scores


@lru_cache(maxsize=1)
def load(folder, device):
    return CrossEncoder(folder, device)


class Reranker:
    def __init__(self):
        self.mode = os.getenv("SMA_RAG_RERANKER", "auto").lower()
        if self.mode not in {"auto", "off", "cpu", "cuda"}:
            raise ValueError("SMA_RAG_RERANKER 应为 auto、off、cpu 或 cuda")
        self.folder = checkpoint() if self.mode != "off" else None
        self.state = "off" if self.mode == "off" else "pending" if self.folder else "missing"
        self.device = None
        self.error = None
        self.lock = threading.Lock()

    def status(self):
        return {"model": MODEL, "state": self.state, "device": self.device, "error": self.error}

    @property
    def enabled(self):
        return self.state in {"pending", "ready"}

    def rank(self, query, items, render):
        """Keep stable input order for ties, unavailable weights and inference failures."""
        if not self.enabled or len(items) < 2:
            return items
        with self.lock:
            if not self.enabled:
                return items
            documents = [render(item) for item in items]
            try:
                if self.device is None:
                    self.device = self.mode
                    if self.mode == "auto":
                        import torch
                        self.device = ("cuda" if torch.cuda.is_available() and
                                       torch.cuda.mem_get_info()[0] >= 2304 * 1024**2 else "cpu")
                try:
                    scores = load(self.folder, self.device).scores(query, documents)
                except RuntimeError:
                    if self.mode != "auto" or self.device != "cuda":
                        raise
                    self.device = "cpu"
                    load.cache_clear()
                    scores = load(self.folder, self.device).scores(query, documents)
                if len(scores) != len(items) or not all(math.isfinite(s) for s in scores):
                    raise ValueError("重排分数无效")
                self.state = "ready"
                return [items[i] for i in sorted(range(len(items)), key=scores.__getitem__, reverse=True)]
            except Exception as exc:
                # Tokenizers and safetensors can raise native exceptions when a
                # checkpoint is incomplete. Never discard the already retrieved hits.
                self.error, self.state = str(exc), "failed"
                logging.getLogger(__name__).warning("重排失败，保留原始排序。", exc_info=True)
                return items
