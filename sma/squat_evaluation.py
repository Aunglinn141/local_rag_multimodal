"""Reproducible synthetic clips and evaluation of independently labeled squat reports."""

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .algorithms import squat
from .algorithms.schema import Pose
from .settings import SquatSettings
from .storage import atomic


def trajectory(depth=1.0, trunk=25, pace=1.0, repeats=1, width=3, fps=25):
    """A planted ankle and three rigid links, angles specified independently of the FSM."""
    t = np.arange(0, (0.6 + pace * 2.4) * repeats + 0.6, 1 / fps)
    phase = t % (0.6 + pace * 2.4)
    p = np.clip((phase - 0.6) / (2.4 * pace), 0, 1)
    bend = np.sin(np.pi * p) ** 2 * depth
    xy = np.zeros((len(t), 19, 2))

    def link(deg, length):
        rad = np.deg2rad(deg)
        return length * np.stack((np.sin(rad), -np.cos(rad)), axis=-1)

    ankle = np.tile([110, 245], (len(t), 1))
    knee = ankle + link(35 * bend, 60)
    hip = knee + link(-65 * bend, 65)
    shoulder = hip + link(trunk * bend, 75)
    for s in range(2):
        for joint, coords in zip(squat.SIDE[s], (shoulder, hip, knee, ankle)):
            xy[:, joint] = coords + [width * s, 0]
    confidence = np.ones(xy.shape[:2])
    return Pose(
        xy,
        confidence,
        confidence.astype(bool),
        np.round(t * 1000).astype(int),
        np.zeros(len(t), int),
        np.arange(len(t)),
    )


def save_fixture(folder, name, pose):
    coords = np.round(pose.xy).astype(int)
    path = folder / (name + ".mp4")
    with (
        atomic(path) as tmp,
        subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                "256x280",
                "-r",
                "25",
                "-i",
                "pipe:0",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(tmp),
            ],
            stdin=subprocess.PIPE,
        ) as encoder,
    ):
        for xy, mask in zip(coords, pose.valid):
            frame = np.full((280, 256, 3), 32, np.uint8)
            for side in squat.SIDE:
                for a, b in zip(side, side[1:]):
                    if mask[a] and mask[b]:
                        cv2.line(
                            frame,
                            tuple(xy[a]),
                            tuple(xy[b]),
                            (220, 194, 45),
                            3,
                            cv2.LINE_AA,
                        )
                for a in side:
                    if mask[a]:
                        cv2.circle(frame, tuple(xy[a]), 4, (230, 230, 230), -1)
            encoder.stdin.write(frame.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("生成 H.264 测试视频失败")


def fixtures(folder):
    folder.mkdir(parents=True, exist_ok=True)
    meta = dict(view="side", action_id="squat", side="neutral")
    cfg = SquatSettings()
    reference = trajectory(fps=30)
    _, reps, _ = squat.analyze(reference, "side", cfg)
    template = squat.build_template(reps, cfg)
    cases = [
        ("two_reps", dict(repeats=2), 2, None),
        ("slow", dict(pace=1.5), 1, None),
        ("trunk_lean", dict(trunk=56), 1, "trunk:high"),
        ("partial", dict(depth=0.45), 0, None),
        ("off_angle", dict(width=65), 0, None),
        ("occluded", {}, 0, None),
        ("still", dict(depth=0), 0, None),
    ]
    entries, reports = [], {}
    for name, kwargs, count, deviation in cases:
        pose = trajectory(**kwargs)
        if name == "occluded":
            pose.valid[36:50] = False
        save_fixture(folder, name, pose)
        reports[name] = squat.assess(pose, meta, meta, template, None)
        pace = kwargs.get("pace", 1.0)
        # Ground-truth movement intervals come from the motion generator clock.
        truth = [
            dict(
                start_ms=round((0.6 + i * (0.6 + 2.4 * pace)) * 1000),
                end_ms=round((i + 1) * (0.6 + 2.4 * pace) * 1000),
                deviation=deviation,
            )
            for i in range(count)
        ]
        entries.append(
            dict(
                id=name,
                video=name + ".mp4",
                split="test",
                participant="synthetic",
                repetitions=truth,
            )
        )
    manifest = dict(source="synthetic_landmarks", clips=entries)
    (folder / "labels.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    (folder / "reports.json").write_text(
        json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf8"
    )


def iou(a, b):
    overlap = max(0, min(a["end_ms"], b["end_ms"]) - max(a["start_ms"], b["start_ms"]))
    return overlap / max(
        1, a["end_ms"] - a["start_ms"] + b["end_ms"] - b["start_ms"] - overlap
    )


def f1(tp, fp, fn):
    return round(2 * tp / (2 * tp + fp + fn), 3) if 2 * tp + fp + fn else None


def evaluate(manifest, reports):
    clips = manifest["clips"]
    heldout = [c for c in clips if c["split"] == "test"]
    if not heldout:
        raise ValueError("缺少测试集")
    if {c["participant"] for c in heldout} & {
        c["participant"] for c in clips if c["split"] != "test"
    }:
        raise ValueError("同一参与者出现在测试和调参或参考集合中")
    if len(set(c["id"] for c in clips)) != len(clips):
        raise ValueError("样本编号重复")
    tp = fp = fn = etp = efp = efn = rejected = 0
    abs_errors = []
    for clip in heldout:
        report = reports[clip["id"]]
        detected, truth = report["squat"]["repetitions"], clip["repetitions"]
        rejected += report["score_status"] == "not_scorable"
        candidates = sorted(
            (
                (iou(a, b), i, j)
                for i, a in enumerate(truth)
                for j, b in enumerate(detected)
            ),
            reverse=True,
        )
        matched_truth, matched_det = set(), set()

        def predicted_error(rep):
            return (
                rep["deviation_metric"] + ":" + rep["deviation_direction"]
                if rep.get("deviation_metric")
                else None
            )

        for overlap, i, j in candidates:
            if overlap < 0.5:
                break
            if i in matched_truth or j in matched_det:
                continue
            matched_truth.add(i)
            matched_det.add(j)
            expected, observed = truth[i]["deviation"], predicted_error(detected[j])
            etp += bool(expected and expected == observed)
            efp += bool(observed and observed != expected)
            efn += bool(expected and observed != expected)
            if truth[i].get("reviewer_score") is not None:
                abs_errors.append(
                    abs(detected[j]["score"] - truth[i]["reviewer_score"])
                )
        tp += len(matched_truth)
        fp += len(detected) - len(matched_det)
        fn += len(truth) - len(matched_truth)
        efn += sum(
            bool(r["deviation"]) for i, r in enumerate(truth) if i not in matched_truth
        )
        efp += sum(
            bool(predicted_error(r))
            for i, r in enumerate(detected)
            if i not in matched_det
        )
    return dict(
        test_clips=len(heldout),
        rep_tp=tp,
        rep_fp=fp,
        rep_fn=fn,
        action_f1=f1(tp, fp, fn),
        deviation_tp=etp,
        deviation_fp=efp,
        deviation_fn=efn,
        deviation_f1=f1(etp, efp, efn),
        reviewer_score_mae=round(float(np.mean(abs_errors)), 2) if abs_errors else None,
        scored_reviewer_pairs=len(abs_errors),
        rejected_clips=rejected,
        rejection_rate=round(rejected / len(heldout), 3),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("fixtures").add_argument("folder", type=Path)
    ev = sub.add_parser("evaluate")
    ev.add_argument("labels", type=Path)
    ev.add_argument("reports", type=Path)
    args = parser.parse_args()
    if args.command == "fixtures":
        fixtures(args.folder)
    else:
        data = [
            json.loads(p.read_text(encoding="utf8"))
            for p in (args.labels, args.reports)
        ]
        print(json.dumps(evaluate(*data), indent=2))


if __name__ == "__main__":
    main()
