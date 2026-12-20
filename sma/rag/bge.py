"""Local dense query encoder for the BGE-M3 SQLite export."""

import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np


MODEL = "BAAI/bge-m3"
PROJECT_MODELS = Path(__file__).resolve().parents[2] / "models"


def checkpoint(revision):
    explicit = os.environ.get("SMA_RAG_BGE_WEIGHTS")
    if explicit:
        folder = Path(explicit)
        if (folder / "config.json").is_file():
            return folder.resolve()
    if not revision or not re.fullmatch(r"[a-f0-9]{40}", revision):
        return None
    from huggingface_hub import try_to_load_from_cache
    for cache in (PROJECT_MODELS / "hub", None):
        for name in ("model.safetensors", "pytorch_model.bin"):
            path = try_to_load_from_cache(MODEL, name, revision=revision, cache_dir=cache)
            if isinstance(path, str) and (Path(path).parent / "tokenizer.json").is_file():
                return Path(path).parent
    return None


def download(revision):
    from huggingface_hub import snapshot_download
    if not revision or not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("该知识库未记录 BGE-M3 的完整模型版本")
    return snapshot_download(MODEL, revision=revision, cache_dir=PROJECT_MODELS / "hub",
                             allow_patterns=["pytorch_model.bin", "config.json", "tokenizer*.json",
                                             "sentencepiece.bpe.model", "special_tokens_map.json"])


class LocalBge:
    def __init__(self, folder):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.model = AutoModel.from_pretrained(folder, local_files_only=True).eval()

    def encode(self, texts, max_tokens):
        inputs = self.tokenizer(texts, padding=True, truncation=True, max_length=max_tokens, return_tensors="pt")
        with self.torch.inference_mode():
            return self.model(**inputs).last_hidden_state[:, 0].float().cpu().numpy()


@lru_cache(maxsize=1)
def load_local(folder):
    return LocalBge(folder)


def unit_vectors(values, count):
    data = np.asarray(values, dtype=np.float32)
    if data.shape != (count, 1024):
        raise ValueError("查询向量的维数与知识库不匹配")
    norms = np.linalg.norm(data, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("查询编码器返回了无效向量")
    return data / norms
