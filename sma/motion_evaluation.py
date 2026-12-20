"""Evaluate fixed A/B/C profiles on independent labeled cases from cached P0 feature packs."""

import argparse
import json
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np

from .algorithms import alignment, motion
from .algorithms.schema import Features
from .services.pipeline import unpack
from .settings import Settings


def ranks(data):
    _, inverse, counts = np.unique(data, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts + 1) / 2)[inverse]


def event_counts(expected, detected):
    matches = []
    for i, a in enumerate(expected):
        for j, b in enumerate(detected):
            if a["body_part"] != b["body_part"]:
                continue
            overlap = max(
                0, min(a["end_ms"], b["end_ms"]) - max(a["start_ms"], b["start_ms"]) + 1
            )
            span = max(a["end_ms"], b["end_ms"]) - min(a["start_ms"], b["start_ms"]) + 1
            if overlap / span >= 0.5:
                matches.append((overlap / span, i, j))
    truth, found = set(), set()
    for _, i, j in sorted(matches, reverse=True):
        if i not in truth and j not in found:
            truth.add(i)
            found.add(j)
    return np.array(
        [len(found), len(detected) - len(found), len(expected) - len(found)]
    )


def statistics(rows, common):
    def score_metrics(pairs):
        if not pairs:
            return {"n": 0, "mae": None, "spearman": None}
        target, pred = np.array(pairs).T
        corr = None
        if len(np.unique(target)) > 1 and len(np.unique(pred)) > 1:
            corr = float(np.corrcoef(ranks(target), ranks(pred))[0, 1])
        return {
            "n": len(pairs),
            "mae": float(np.mean(abs(target - pred))),
            "spearman": corr,
        }

    numeric = [r for r in rows if r["score"] is not None]
    tp, fp, fn = np.sum([r["counts"] for r in rows], axis=0).tolist()
    return {
        "clips": len(rows),
        "refusal_rate": 1 - len(numeric) / len(rows),
        "scorable": score_metrics([(r["truth"], r["score"]) for r in numeric]),
        "paired": score_metrics(
            [(r["truth"], r["score"]) for r in numeric if r["id"] in common]
        ),
        "event_precision": tp / (tp + fp) if tp + fp else None,
        "event_recall": tp / (tp + fn) if tp + fn else None,
        "alignment_scoring_seconds": sum(r["seconds"] for r in rows),
        "annotated_event_clips": sum(r["event_labels"] for r in rows),
    }


def read_bundle(root, case, report, key, with_rgb):
    path = root / case[key] / report["motion"][key + "_features"]
    with np.load(path.with_suffix(".motion.npz"), allow_pickle=False) as data:
        pack = dict(data)
    manifest = json.loads(str(pack["manifest"]))
    sha = report["input_sha256" if key == "practice" else "reference_sha256"]
    if (
        manifest["signature"] != report["pipeline_hash"]
        or manifest["source_sha256"] != sha
    ):
        raise ValueError("特征包与报告签名不符")
    if with_rgb:
        with np.load(root / case[key + "_rgb"], allow_pickle=False) as rgb:
            weights_hash = str(rgb["weights_sha256"])
            if str(rgb["source_sha256"]) != sha or not (
                len(weights_hash) == 64 and weights_hash.startswith("b3b3357e")
            ):
                raise ValueError("RGB 特征与视频或权重版本不符")
            pack["rgb_version"] = (
                weights_hash,
                str(rgb["torchvision_version"]),
                str(rgb["preprocessing"]),
            )
            clips, spans = rgb["rgb_clip"], rgb["clip_ms"]
            matrix = np.full((len(pack["timestamps_ms"]), 512), np.nan, np.float32)
            if len(spans):
                t = pack["timestamps_ms"]
                centers = spans.mean(axis=1)
                right = np.searchsorted(centers, t).clip(0, len(centers) - 1)
                left = np.maximum(0, right - 1)
                nearest = np.where(
                    abs(centers[left] - t) <= abs(centers[right] - t),
                    left,
                    right,
                )
                valid = (spans[nearest, 0] <= t) & (t <= spans[nearest, 1])
                matrix[valid] = motion.direction(clips[nearest[valid]], 1e-8)
            pack["rgb"] = matrix
    return unpack(Features, path), pack


def evaluate(manifest):
    root = manifest.parent
    cases = json.loads(manifest.read_text(encoding="utf8"))
    heldout = [c for c in cases if c["split"] == "test"]
    if not heldout or {c["subject"] for c in heldout} & {
        c["subject"] for c in cases if c["split"] != "test"
    }:
        raise ValueError("需要独立且与训练、验证人员不重合的测试集")
    if len({c["id"] for c in heldout}) != len(heldout):
        raise ValueError("测试样本 ID 重复")
    results = {key: [] for key in ("A", "B", "C")}
    if any("practice_rgb" in c or "reference_rgb" in c for c in heldout):
        if not all("practice_rgb" in c and "reference_rgb" in c for c in heldout):
            raise ValueError("D 组需对相同测试集提供参考与练习的 RGB 特征")
        results["D"] = []
    for case in heldout:
        scores = np.asarray(case["reviewer_scores"], float)
        if (
            not len(scores)
            or not (np.isfinite(scores) & (scores >= 0) & (scores <= 100)).all()
        ):
            raise ValueError("需要 0–100 范围内的独立评分")
        report = json.loads((root / case["report"]).read_text(encoding="utf8"))
        info = report["motion"]
        cfg = Settings.model_validate(report["config"])

        user, upack = read_bundle(root, case, report, "practice", "D" in results)
        ref, rpack = read_bundle(root, case, report, "reference", "D" in results)
        if "D" in results and upack["rgb_version"] != rpack["rgb_version"]:
            raise ValueError("参考与练习的 RGB 权重或预处理不兼容")
        usermeta, refmeta = (
            info["practice_declarations"],
            info["reference_declarations"],
        )
        for name, rows in results.items():
            profile = motion.VERSION if name == "C" else name

            get_path = partial(
                alignment.align,
                user,
                ref,
                cfg,
                refmeta["phase_ms"],
                active_metrics=motion.GEOMETRY if name == "A" else None,
            )
            start = perf_counter()
            outcome = motion.assess(
                user,
                ref,
                upack,
                rpack,
                cfg,
                usermeta,
                refmeta,
                info["reviewed"],
                {},
                get_path,
                profile=profile,
            )
            rows.append(
                {
                    "id": case["id"],
                    "score": outcome["score"],
                    "truth": float(scores.mean()),
                    "seconds": perf_counter() - start,
                    "event_labels": "events" in case,
                    "counts": event_counts(case["events"], outcome["events"])
                    if "events" in case
                    else np.zeros(3, int),
                }
            )
    common = set.intersection(
        *(
            {r["id"] for r in rows if r["score"] is not None}
            for rows in results.values()
        )
    )
    return {name: statistics(rows, common) for name, rows in results.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    print(json.dumps(evaluate(parser.parse_args().manifest), indent=2, allow_nan=False))
