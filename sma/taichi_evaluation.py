"""Evaluate exported Tai Chi reports against independent coach annotations."""

import argparse
import json
from pathlib import Path
from statistics import mean

from .motion_evaluation import event_counts
from .practice import practice_demonstration


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def annotation(report_path):
    report = read(report_path)
    phases = report["taichi"]["phases"]
    return {
        "subject": "",
        "split": "test",
        "report": str(report_path.resolve()),
        "reviews": [
            {
                "reviewer": "",
                "complete": None,
                "phase_scores": {str(p["index"]): None for p in phases},
                "priority_phase": None,
                "events": None,
            }
            for _ in range(2)
        ],
    }


def load_cases(manifest):
    cases, subjects, videos, seen = [], {}, {}, set()
    for case in read(manifest):
        subject, split = case["subject"].strip(), case["split"]
        if not subject or split not in ("calibration", "test"):
            raise ValueError("请填写练习者编号和 calibration 或 test 分组")
        report = read(manifest.parent / case["report"])
        sha = report["input_sha256"]
        if subjects.setdefault(subject, split) != split or videos.setdefault(
            sha, (subject, split)
        ) != (subject, split):
            raise ValueError("同一练习者或原始练习视频不能跨组或重复归属")
        key = (sha, tuple(report["practice_segment"]))
        if key in seen:
            raise ValueError("同一练习片段重复，不能重复计数")
        seen.add(key)
        reviews = case["reviews"]
        reviewers = {r["reviewer"].strip() for r in reviews}
        if len(reviewers) < 2 or "" in reviewers or len(reviewers) != len(reviews):
            raise ValueError("每段练习需要至少两位不同教练独立填写")
        phases = {str(p["index"]) for p in report["taichi"]["phases"]}
        for review in reviews:
            priority = review.get("priority_phase")
            if priority is not None and (type(priority) is not int or (priority != 0 and str(priority) not in phases)):
                raise ValueError("优先跟练阶段应为有效阶段编号，0 表示无需优先跟练")
            if type(review["complete"]) is not bool:
                raise ValueError("每位教练须标记是否完成整套参考")
            for phase, score in review["phase_scores"].items():
                if phase not in phases or (
                    score is not None
                    and (type(score) not in (int, float) or not 0 <= score <= 100)
                ):
                    raise ValueError("阶段编号或教练分数无效")
            if review["events"] is not None:
                for e in review["events"]:
                    if (
                        not e["body_part"]
                        or type(e["start_ms"]) is not int
                        or type(e["end_ms"]) is not int
                        or not 0
                        <= e["start_ms"]
                        <= e["end_ms"]
                        <= report["duration_ms"]
                    ):
                        raise ValueError("偏差标注须包含身体部位和原视频内的时间区间")
        cases.append((split, report, reviews))
    if not any(split == "test" for split, _, _ in cases):
        raise ValueError("至少需要一位独立测试练习者")
    return cases


def phase_pairs(cases):
    for _, report, reviews in cases:
        for phase in report["taichi"]["phases"]:
            scores = [
                review["phase_scores"].get(str(phase["index"])) for review in reviews
            ]
            if all(s is not None for s in scores):
                yield (
                    report["taichi"]["weights"],
                    phase,
                    mean(scores),
                    max(scores) - min(scores),
                )


def reweighted(weights, p, form_weight):
    if form_weight is None or p.get("form_score") is None or p["score"] is None:
        return p["score"]
    phase = p["general_phase_score"] * (1 - form_weight) + p["form_score"] * form_weight
    return weights["skeleton"] * p["skeleton_score"] + weights["phase"] * phase


def mean_or_none(values):
    return round(mean(values), 4) if values else None


def evaluate(manifest):
    cases = load_cases(manifest)
    train = [c for c in cases if c[0] == "calibration"]
    test = [c for c in cases if c[0] == "test"]
    tune = [
        (w, p, y)
        for w, p, y, _ in phase_pairs(train)
        if p.get("score") is not None
        and p.get("form_score") is not None
        and p["form_score"] != p["general_phase_score"]
    ]
    weight = None
    if tune:
        weight = min(
            (i / 10 for i in range(11)),
            key=lambda f: (
                mean(abs(reweighted(w, p, f) - y) for w, p, y in tune),
                abs(f - 0.5),
            ),
        )
    negatives = false_whole = positives = missed_whole = disagreements = 0
    tp = fp = fn = event_reviews = 0
    priority_cases = priority_hits = priority_disagreements = 0
    for _, report, reviews in test:
        choices = [r.get("priority_phase") for r in reviews]
        if None not in choices:
            if len(set(choices)) != 1:
                priority_disagreements += 1
            else:
                demo = practice_demonstration(report, "")
                priority_cases += 1
                priority_hits += (demo["phase"] or 0) == choices[0]
        complete = {r["complete"] for r in reviews}
        if len(complete) > 1:
            disagreements += 1
        elif True in complete:
            positives += 1
            missed_whole += report["score"] is None
        else:
            negatives += 1
            false_whole += report["score"] is not None
        for review in reviews:
            if review["events"] is not None:
                a, b, c = event_counts(review["events"], report["events"])
                tp, fp, fn = tp + int(a), fp + int(b), fn + int(c)
                event_reviews += 1
    pairs = list(phase_pairs(test))
    scored = [(w, p, y) for w, p, y, _ in pairs if p["score"] is not None]
    return {
        "calibration_clips": len(train),
        "calibration_phases": len(tune),
        "candidate_form_weight": weight,
        "test_clips": len(test),
        "priority_consensus_clips": priority_cases,
        "priority_disagreements": priority_disagreements,
        "priority_hits": priority_hits,
        "priority_accuracy": priority_hits / priority_cases if priority_cases else None,
        "incomplete_clips": negatives,
        "false_whole": false_whole,
        "false_whole_rate": false_whole / negatives if negatives else None,
        "complete_clips": positives,
        "missed_whole": missed_whole,
        "completeness_disagreements": disagreements,
        "jointly_rated_phases": len(pairs),
        "scored_phases": len(scored),
        "phase_mae": mean_or_none([abs(p["score"] - y) for _, p, y in scored]),
        "candidate_phase_mae": mean_or_none(
            [abs(reweighted(w, p, weight) - y) for w, p, y in scored]
        )
        if weight is not None
        else None,
        "reviewer_phase_spread": mean_or_none([spread for _, _, _, spread in pairs]),
        "event_reviews": event_reviews,
        "event_tp": tp,
        "event_fp": fp,
        "event_fn": fn,
        "event_precision": tp / (tp + fp) if tp + fp else None,
        "event_recall": tp / (tp + fn) if tp + fn else None,
    }


def main():
    parser = argparse.ArgumentParser(description="用教练标注评估太极阶段评分")
    parser.add_argument("file", type=Path, nargs="+")
    parser.add_argument(
        "--template", action="store_true", help="从报告生成待填写的标注表"
    )
    parser.add_argument(
        "-o", "--output", type=Path, help="以 UTF-8 保存标注表或评估结果"
    )
    args = parser.parse_args()
    if not args.template and len(args.file) != 1:
        parser.error("评估时只传一份标注表")
    try:
        result = (
            [annotation(p) for p in args.file]
            if args.template
            else evaluate(args.file[0])
        )
        payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        if args.output:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(payload + "\n")
        else:
            print(payload)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(1, f"无法读取评估数据。{exc}\n")


if __name__ == "__main__":
    main()
