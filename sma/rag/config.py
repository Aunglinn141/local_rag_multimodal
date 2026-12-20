"""RAG startup configuration shared by the launcher and the RAG interpreter."""

import argparse
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
KNOWLEDGE_ROOT = PROJECT / "data"
COURSE_FILE = "53b2aee02b57a408.pptx"
TEXT_FILE = "bge-m3.sqlite3"


def annotation_path(folder):
    return Path(os.environ.get("SMA_RAG_COURSE_ANNOTATIONS") or folder / "annotations" / "rag_annotations.jsonl")


def source_paths(corpus, courseware=None, text_library=None):
    corpus = Path(corpus).resolve()
    folder = KNOWLEDGE_ROOT if corpus.is_relative_to(KNOWLEDGE_ROOT / "TaiChi") else corpus

    def resolve(value, bundled_name):
        if value:
            return Path(value).resolve()
        default = folder / bundled_name
        return default if value is None and default.is_file() else None

    course = resolve(courseware, COURSE_FILE)
    if courseware is None and course is None:
        decks = [p for p in folder.glob("*.pptx") if p.is_file() and not p.name.startswith("~$")]
        if len(decks) == 1:
            course = decks[0]
        elif decks:
            raise ValueError("资料目录包含多份课件，请用 --courseware 指定要检索的课件。")
    return corpus, course, resolve(text_library, TEXT_FILE)


def argument_parser():
    parser = argparse.ArgumentParser(description="太极多模态问答与媒体索引")
    parser.add_argument("command", nargs="?", choices=["serve", "index", "prepare-bge", "prepare-reranker"], default="serve")
    parser.add_argument("--corpus", default=os.environ.get("SMA_RAG_CORPUS", KNOWLEDGE_ROOT),
                        help="公开检索资料根目录，默认 data/")
    parser.add_argument("--data", default=os.environ.get("SMA_RAG_DATA", PROJECT / "runtime" / "rag"),
                        help="索引、会话与个人附件目录，默认 runtime/rag/")
    parser.add_argument("--courseware", default=os.environ.get("SMA_RAG_COURSEWARE"),
                        help="纳入问答知识库的 PowerPoint 课件路径")
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument("--text-library", default=os.environ.get("SMA_RAG_TEXT_LIBRARY"),
                        help="BGE-M3 文本知识库 SQLite 文件路径")
    parser.add_argument("--captions", action="store_true", help="使用 Qwen-VL 为资料画面生成可检索描述")
    return parser
