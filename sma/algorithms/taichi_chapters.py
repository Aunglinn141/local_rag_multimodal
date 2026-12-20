"""Chapter titles observed in the matching back-view demonstration, in original-video time."""

from bisect import bisect_right

VIDEO_SHA256 = "6ed5c582306efa113c0eed1cb68725728d183d74b44b1d0afc7d4c81bf077ad8"
# Onsets of the legible bilingual title cards. The opening includes the preparation.
CHAPTERS = (
    (10077, "起势"),
    (21855, "左右野马分鬃"),
    (47414, "白鹤亮翅"),
    (56757, "左右搂膝拗步"),
    (83350, "手挥琵琶"),
    (93093, "左右倒卷肱"),
    (120387, "左揽雀尾"),
    (143677, "右揽雀尾"),
    (169536, "单鞭"),
    (183717, "云手"),
    (202702, "单鞭"),
    (209242, "高探马"),
    (215615, "右蹬脚"),
    (227294, "双峰贯耳"),
    (233967, "转身左蹬脚"),
    (246446, "左下势独立"),
    (259993, "右下势独立"),
    (274608, "左右穿梭"),
    (292259, "海底针"),
    (299499, "闪通背"),
    (305372, "转身搬拦捶"),
    (318218, "如封似闭"),
    (327227, "十字手"),
    (336036, "收势"),
)


def apply_titles(sha, meta):
    if (
        sha != VIDEO_SHA256
        or meta["phase_ms"]
        or meta.get("phase_names")
        or not any(name in meta["action_id"] for name in ("24", "二十四"))
        or meta.get("exercise") in {"generic", "squat"}
    ):
        return
    start, end = meta["start_ms"], meta["end_ms"]
    if end <= CHAPTERS[0][0]:
        return
    boundaries = [ms for ms, _ in CHAPTERS[1:]]
    first = bisect_right(boundaries, start)
    markers = [ms for ms in boundaries if start < ms < end]
    meta.update(
        phase_ms=markers,
        phase_names=[name for _, name in CHAPTERS[first : first + len(markers) + 1]],
        chapter_source="video_titles",
    )
