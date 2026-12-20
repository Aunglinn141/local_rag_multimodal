import json

import pytest

from sma.taichi_evaluation import annotation, evaluate


def test_coach_evaluation_fits_only_calibration_people_and_counts_false_wholes(work):
    manifest = work / "labels.json"
    cases = []
    event = {"body_part": "left_elbow", "start_ms": 300, "end_ms": 600}
    for split, digit in (("calibration", "a"), ("test", "b")):
        path = work / (split + ".json")
        report = {
            "input_sha256": digit * 64,
            "reference_sha256": "c" * 64,
            "practice_segment": [0, 1000],
            "reference_segment": [0, 3000],
            "duration_ms": 1000,
            "score": 74.0,
            "score_status": "partial",
            "events": [event],
            "taichi": {
                "weights": {"skeleton": 0.7, "phase": 0.3},
                "phases": [
                    {
                        "index": 1,
                        "reference_start_ms": 0,
                        "reference_end_ms": 3000,
                        "score": 74.0,
                        "skeleton_score": 80.0,
                        "general_phase_score": 100.0,
                        "form_score": 20.0,
                    }
                ],
            },
        }
        path.write_text(json.dumps(report), encoding="utf8")
        entry = annotation(path)
        assert (
            entry["reviews"][0]["complete"] is None
            and entry["reviews"][0]["events"] is None
        )
        entry.update(subject=digit, split=split)
        for i, review in enumerate(entry["reviews"]):
            review.update(
                reviewer=f"coach-{i}",
                priority_phase=1,
                complete=False,
                events=[event],
                phase_scores={"1": (61 if split == "calibration" else 73) + 2 * i},
            )
        cases.append(entry)

    def save():
        manifest.write_text(json.dumps(cases), encoding="utf8")

    save()
    scores = evaluate(manifest)
    assert scores["candidate_form_weight"] == 1 and scores["candidate_phase_mae"] == 12
    assert scores["phase_mae"] == 0 and scores["reviewer_phase_spread"] == 2
    assert scores["false_whole_rate"] == 1 and scores["scored_phases"] == 1
    assert scores["priority_consensus_clips"] == scores["priority_hits"] == scores["priority_accuracy"] == 1
    assert (
        scores["event_tp"] == 2
        and scores["event_precision"] == scores["event_recall"] == 1
    )
    cases[1]["reviews"][0]["priority_phase"] = 0
    save()
    disagreement = evaluate(manifest)
    assert disagreement["priority_disagreements"] == 1 and disagreement["priority_accuracy"] is None
    cases[1]["subject"] = cases[0]["subject"]
    save()
    with pytest.raises(ValueError, match="跨组"):
        evaluate(manifest)
    cases[1]["subject"] = "b"
    cases.append(cases[1].copy())
    save()
    with pytest.raises(ValueError, match="重复"):
        evaluate(manifest)
