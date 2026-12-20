"""Offline cross-media retrieval check using real course stills and separately sourced model animations."""

import argparse
from collections import defaultdict
from contextlib import closing
from itertools import zip_longest
import json
from pathlib import Path
import sqlite3

import numpy as np

from .vector_index import FrameIndex
from . import pose_match
from .config import KNOWLEDGE_ROOT, annotation_path


def top_three(scores, references, digest):
    seen, top = {digest}, []
    for pos in sorted(scores, key=scores.get, reverse=True):
        origin, title, _, _ = references[pos]
        if origin not in seen:
            seen.add(origin)
            top.append(title)
        if len(top) == 3:
            break
    return top


def evaluate(database, manifest, limit):
    by_name = {}
    for line in manifest.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("include_in_action_search"):
                by_name[(row["source"]["file"], Path(row["source"]["part"]).name)] = row
    references, vectors, queries = [], [], defaultdict(list)
    encoders, origins = set(), set()
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for name, deck, title, signature, n, encoder, blob, pose_id, directions in db.execute("""
            SELECT m.name,c.filename,p.heading,a.signature,e.n,e.encoder,e.vector,k.encoder,k.directions FROM frame_embedding e
            JOIN course_visual v ON v.asset=e.asset JOIN asset a ON a.id=v.asset
            JOIN course_media m ON m.id=v.media JOIN course c ON c.id=v.course
            JOIN course_page p ON p.course=v.course AND p.page=v.page
            LEFT JOIN frame_pose k ON k.asset=e.asset AND k.n=e.n ORDER BY p.course,p.page,m.name,e.n"""):
            item = by_name.get((deck, name))
            if not item or not signature.startswith(item["sha256"] + ":"):
                continue
            role = item["media_role"]
            vector = np.frombuffer(blob, "<f4")
            pose = pose_match.unpack(directions) if directions else []
            if role == "多视角模型动画":
                references.append((item["sha256"], title, pose_id, pose))
                vectors.append(vector)
                encoders.add(encoder)
            elif role == "真人示范定格" and n == 0 and item["sha256"] not in origins:
                queries[title].append((name, title, item["sha256"], vector, pose_id, pose))
                origins.add(item["sha256"])
                encoders.add(encoder)
    if not references or not queries or len(encoders) != 1:
        raise ValueError("需要同一编码器生成的课件示范和动画向量。请先运行 rag index。")
    index = FrameIndex(vectors)
    cases = []
    for group in zip_longest(*queries.values()):
        for item in group:
            if item is None:
                continue
            name, expected, digest, query, pose_id, pose = item
            scores = index.search([query], len(references))
            baseline = top_three(scores, references, digest)
            combined = scores.copy()
            if len(pose) == 1:
                for pos, score in scores.items():
                    ref = references[pos]
                    geometry = pose_match.PoseMatcher.similarity(pose, ref[3]) if ref[2] == pose_id else 0
                    combined[pos] = .7 * score + pose_match.WEIGHT * geometry
            cases.append({"photo": name, "expected": expected, "clip_top3": baseline,
                          "top3": top_three(combined, references, digest)})
            if len(cases) == limit:
                break
        if len(cases) == limit:
            break
    return {"cases": len(cases), "forms": len({c["expected"] for c in cases}),
            "reference_animations": len({r[0] for r in references}),
            "clip_top3_hits": sum(c["expected"] in c["clip_top3"] for c in cases),
            "top1_hits": sum(c["expected"] in c["top3"][:1] for c in cases),
            "top3_hits": sum(c["expected"] in c["top3"] for c in cases), "results": cases}


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="真人课件定格搜独立动画，统计同一课件招式的前三命中数")
    parser.add_argument("--database", type=Path, default=project / "runtime/rag/library.sqlite")
    parser.add_argument("--annotations", type=Path, default=annotation_path(KNOWLEDGE_ROOT))
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("--limit 必须为正整数")
    report = evaluate(args.database, args.annotations, args.limit)
    if not args.details:
        report.pop("results")
    print(json.dumps(report, ensure_ascii=False, indent=2))
