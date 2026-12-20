"""Select a practice excerpt using the two original video clocks."""


class UnmeasuredPhase(ValueError):
    pass


def phases(report):
    return report.get("taichi", {}).get("phases") or report.get("motion", {}).get(
        "taichi_phases", []
    )


def measured_events(report, phase):
    """Only events inside an independently scored practice interval can guide a replay."""
    config = report.get("config") or {}
    for event in report.get("events", []):
        if event.get("phase_id") != phase["index"] or event.get("body_part") == "flow":
            continue
        key, ref = event.get("key_ms"), event.get("reference_key_ms")
        if (
            key is None
            or ref is None
            or not phase["reference_start_ms"] <= ref <= phase["reference_end_ms"]
        ):
            continue
        start, end = event.get("start_ms"), event.get("end_ms")
        if start is None or end is None or not start <= key <= end:
            continue
        if end - start + 1000 / max(
            1, config.get("fps", 15)
        ) < config.get("event_ms", 0):
            continue
        confidence = event.get("confidence")
        if confidence is None or confidence < config.get("confidence_min", 0.5):
            continue
        if any(a <= start <= end <= b for a, b in phase.get("intervals_ms") or []):
            yield event


def event_support(event):
    return event["confidence"] * (event["end_ms"] - event["start_ms"])


def practice_demonstration(report, reference_name, phase_index=None):
    interval = report.get("reference_segment")
    target = report.get("repeat_target") or {}
    selected = phase_index if phase_index is not None else target.get("phase")
    candidates = []
    if interval and report["score_status"] in {"scored", "partial"}:
        for p in phases(report):
            if p.get("score") is None or (
                selected is not None and p["index"] != selected
            ):
                continue
            left, right = p.get("reference_start_ms"), p.get("reference_end_ms")
            if (
                left is None
                or right is None
                or max(interval[0], left) >= min(interval[1], right)
            ):
                continue
            events = list(measured_events(report, p))
            if selected == target.get("phase") and target.get("event"):
                prior = target["event"]
                # Prefer the same measured difference on a retake.
                events = [
                    e
                    for e in events
                    if same_difference(e, prior, target["reference_interval_ms"])
                ]
            event = max(events, key=event_support, default=None)
            coverage = p.get("reference_coverage", 1) or 0
            if not event and target.get("event") and selected == target["phase"]:
                continue
            if (
                not (event or p.get("complete", True))
                and not target
                and phase_index is None
            ):
                continue
            support = coverage * (event_support(event) if event else 1)
            priority = (
                event is not None,
                (100 - p["score"]) * support,
                coverage,
                -p["index"],
            )
            candidates.append((priority, p, event))
    if not candidates:
        if target and selected == target["phase"]:
            return dict(
                action=target["action"],
                phase=selected,
                reference_interval_ms=target["reference_interval_ms"],
                focus=None,
                reference_only=True,
                name_verified=target.get("name_verified", False),
            )
        if phase_index is not None:
            raise UnmeasuredPhase("本次报告没有这个可跟练的阶段")
        return dict(
            action=reference_name,
            phase=None,
            reference_interval_ms=interval,
            focus=None,
        )
    _, phase, event = max(candidates, key=lambda item: item[0])
    start = max(interval[0], phase["reference_start_ms"])
    end = min(interval[1], phase["reference_end_ms"])
    checks = [
        c
        for c in phase.get("checks", [])
        if c.get("score") is not None and c.get("label")
    ]
    check = min(checks, key=lambda c: c["score"], default={})
    demo = dict(
        action=phase.get("name") or reference_name,
        phase=phase["index"],
        reference_interval_ms=[start, end],
        focus=check.get("label"),
    )
    if "matched_frames" in phase:
        demo.update(
            name_verified=bool(phase.get("name")),
            phase_score=phase["score"],
            reference_coverage=phase.get("reference_coverage"),
            complete=phase.get("complete", False),
        )
    if not event:
        return demo
    key, ref = event["key_ms"], event["reference_key_ms"]
    practice_start, practice_end = report.get("practice_segment") or (
        0,
        report["duration_ms"],
    )
    # Both excerpts place the corresponding key frame at the same playback time.
    # Include a second of context around the difference, bounded by the reviewed videos.
    before = min(
        key - practice_start, ref - start, min(3000, key - event["start_ms"] + 1000)
    )
    after = min(practice_end - key, end - ref, min(3000, event["end_ms"] - key + 1000))
    if min(before, after) < 0 or before + after <= 0:
        return demo
    demo.update(
        focus=event.get("feedback", "").split(" · ")[-1] or demo["focus"],
        reference_interval_ms=[ref - before, ref + after],
        phase_interval_ms=[start, end],
        practice_interval_ms=[key - before, key + after],
        anchor_ms=before,
        event={
            k: event[k]
            for k in (
                "rule_id",
                "metric",
                "body_part",
                "key_ms",
                "reference_key_ms",
                "start_ms",
                "end_ms",
                "observed",
                "reference",
            )
            if k in event
        },
    )
    return demo


def same_difference(event, previous, interval):
    def direction(e):
        value, boundary = e.get("observed"), e.get("reference")
        return None if value is None or boundary is None else value > boundary

    previous_direction = direction(previous)
    return (
        bool(previous.get("rule_id"))
        and event.get("rule_id") == previous["rule_id"]
        and event.get("metric") == previous.get("metric")
        and event.get("body_part") == previous.get("body_part")
        and previous_direction is not None
        and direction(event) == previous_direction
        and interval[0] <= event["reference_key_ms"] <= interval[1]
    )


def practice_center_ms(report, demo):
    if event := demo.get("event"):
        return event["key_ms"]
    phase = next((p for p in phases(report) if p["index"] == demo["phase"]), {})
    intervals = phase.get("intervals_ms") or []
    if intervals:
        start, end = max(intervals, key=lambda pair: pair[1] - pair[0])
        return (start + end) // 2
    return None


def compare_repeat(report, demo):
    previous = report.get("repeat_target")
    if not previous:
        return None
    result = dict(
        phase=previous["phase"],
        previous_assessment_id=previous["assessment_id"],
        comparable=False,
    )
    if report.get("repeated_footage") or (
        previous.get("input_sha256") and previous["input_sha256"] == report.get("input_sha256")
    ):
        return result | {"reason": "same_recording"}
    if (
        previous["config_version"] != report["config_version"]
        or previous["scoring_version"] != report["provider_versions"].get("scoring")
        or demo.get("phase") != previous["phase"]
        or demo.get("reference_only")
    ):
        return result
    current, prior = demo.get("event"), previous.get("event")
    if (
        current
        and prior
        and same_difference(current, prior, previous["reference_interval_ms"])
    ):
        return result | dict(
            comparable=True,
            measure="event_ms",
            label=demo["focus"],
            previous=prior["end_ms"] - prior["start_ms"],
            current=current["end_ms"] - current["start_ms"],
        )
    if not prior and demo.get("complete") and previous.get("complete"):
        return result | dict(
            comparable=True,
            measure="phase_score",
            label="阶段匹配分",
            previous=previous["phase_score"],
            current=demo["phase_score"],
        )
    return result
