"""Produce annotated original frames from the measured practice/reference alignment."""

import json
import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..algorithms import taichi
from ..algorithms.features import angle
from ..algorithms.limbs import directions, similarities
from ..algorithms.schema import Uncomparable
from ..media import frames
from ..practice import event_support, measured_events, phases
from ..settings import Settings
from ..storage import atomic, write_json


JOINT_ANGLES = {}
for joint, label, chain in (("elbow", "肘", (0, 2, 4)), ("knee", "膝", (6, 8, 10)),
                            ("shoulder", "肩", (6, 0, 2)), ("hip", "髋", (0, 6, 8))):
    for offset, (side, prefix) in enumerate((("left", "左"), ("right", "右"))):
        JOINT_ANGLES[f"{side}_{joint}"] = prefix + label, [k + offset for k in chain]


def pose_row(pose, frame):
    i = int(np.searchsorted(pose.frame_index, frame))
    if i < len(pose.flags) and pose.frame_index[i] == frame and pose.flags[i] == 0:
        return i


def joint_measurement(pose, i, chain):
    if not pose.valid[i, chain].all():
        return None
    points = pose.xy[i, chain]
    torso = np.linalg.norm(pose.xy[i, :2].mean(axis=0) - pose.xy[i, 6:8].mean(axis=0))
    if np.min(np.linalg.norm(np.diff(points, axis=0), axis=1)) < max(3, torso*.25):
        return None
    degrees = angle(*(p[None, :] for p in points))[0]
    # In this projection the two bones overlap. There is no clearly visible bend to label.
    if not np.isfinite(degrees) or degrees < 16:
        return None
    body = pose.xy[i, pose.valid[i]]
    return dict(frame=int(pose.frame_index[i]), time_ms=int(pose.pts_ms[i]), angle_deg=round(float(degrees), 1),
                points=points.tolist(), bounds=[*body.min(axis=0).tolist(), *body.max(axis=0).tolist()])


def frame_pairs(report, demo, practice, reference):
    headings = taichi.orientation(practice), taichi.orientation(reference)
    mine_limbs, ref_limbs = (directions(p.xy, p.valid) for p in (practice, reference))
    focus = demo.get("phase")
    candidates = []
    for phase in phases(report):
        if phase.get("score") is None or (report.get("repeat_target") and phase["index"] != focus):
            continue
        events = sorted(measured_events(report, phase), key=event_support, reverse=True)
        if focus == phase["index"] and demo.get("event"):
            events.sort(key=lambda e: e.get("key_ms") != demo["event"]["key_ms"])
        for anchor in [*events, *phase.get("aligned_frames", [])]:
            if not anchor or anchor.get("frame") is None or anchor.get("reference_frame") is None:
                continue
            i, j = pose_row(practice, anchor["frame"]), pose_row(reference, anchor["reference_frame"])
            if i is None or j is None or not taichi.compatible_facing(headings[0][i], headings[1][j]):
                continue
            if not phase["reference_start_ms"] - 1 <= reference.pts_ms[j] <= phase["reference_end_ms"] + 1:
                continue
            fit, common = similarities(mine_limbs[i], ref_limbs[j:j+1])
            visible_limbs = common[0]
            if (visible_limbs.sum() < 6 or min(visible_limbs[:4].sum(), visible_limbs[4:].sum()) < 2
                    or fit[0] < .75):
                continue
            dots = (mine_limbs[i] * ref_limbs[j]).sum(axis=1)
            arm_fit = dots[:4][visible_limbs[:4]].mean()
            leg_fit = dots[4:][visible_limbs[4:]].mean()
            wanted = anchor.get("metric")
            if wanted not in JOINT_ANGLES:
                wanted = anchor.get("body_part")
            visible = []
            for key, (label, chain) in JOINT_ANGLES.items():
                if key != wanted and not key.endswith(("knee", "elbow")):
                    continue
                mine, standard = joint_measurement(practice, i, chain), joint_measurement(reference, j, chain)
                if mine and standard:
                    diff = abs(mine["angle_deg"] - standard["angle_deg"])
                    visible.append(((key == wanted, diff), dict(
                        phase=phase["index"], action=phase.get("name") or "", joint=key, label=label,
                        practice=mine, reference=standard)))
            if visible:
                pair = max(visible, key=lambda item: item[0])[1]
                # Prefer the replay's focus when the rest of the body is similarly aligned.
                priority = .6 * fit[0] + .4 * min(arm_fit, leg_fit) + .03 * (phase["index"] == focus) + .02 * (wanted == pair["joint"])
                candidates.append((priority, pair))
    pairs = []
    for _, pair in sorted(candidates, key=lambda item: item[0], reverse=True):
        if any(p["phase"] == pair["phase"] or abs(p["practice"]["time_ms"] - pair["practice"]["time_ms"]) < 1000
               or abs(p["reference"]["time_ms"] - pair["reference"]["time_ms"]) < 1000 for p in pairs):
            continue
        pairs.append(pair)
        if len(pairs) == 2:
            break
    return pairs


def review_manifest(jobs, row, ref, report, demo):
    folder = jobs.store.output(row["owner"], row["id"]) / (taichi.FRAME_PAIR_VERSION + "-" + report["scoring_hash"])
    path = folder / "pairs.json"
    if path.is_file():
        return folder, json.loads(path.read_text(encoding="utf8"))
    if not ref or not demo or report["score_status"] not in {"scored", "partial"} or not phases(report):
        return folder, []
    cfg = Settings.model_validate(report["config"])
    try:
        practice, _ = jobs.pipeline.archived_pose(row["task"], report["pipeline_hash"], cfg)
        reference, _ = jobs.pipeline.archived_pose(ref["task"], ref["signature"], cfg)
    except (Uncomparable, FileNotFoundError):
        return folder, []
    pairs = frame_pairs(report, demo, practice, reference)
    write_json(path, pairs)
    return folder, pairs


@lru_cache(maxsize=24)
def label_font(size):
    for path in (Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/msyhbd.ttc",
                 "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", "/System/Library/Fonts/PingFang.ttc"):
        if Path(path).is_file():
            return ImageFont.truetype(str(path), size), True
    return ImageFont.load_default(size=size), False


def annotate(image, mark, key, label):
    # Keep the person's stance in the picture and make small, distant subjects legible.
    x1, y1, x2, y2 = mark["bounds"]
    pad = max(24, (y2 - y1) * .22, (x2 - x1) * .18)
    box = (max(0, math.floor(x1-1.65*pad)), max(0, math.floor(y1-pad)),
           min(image.width, math.ceil(x2+1.65*pad)), min(image.height, math.ceil(y2+pad)))
    crop = image.crop(box)
    scale = min(960 / crop.width, 680 / crop.height)
    image = crop.resize((max(1, round(crop.width*scale)), max(1, round(crop.height*scale))), Image.Resampling.LANCZOS)
    size = max(17, min(38, round(min(image.size)*.068)))
    width = max(3, size // 6)
    points = [(round((x-box[0])*scale), round((y-box[1])*scale)) for x, y in mark["points"]]
    draw = ImageDraw.Draw(image)
    accent, outline = "#ffe46b", "#17232b"
    draw.line(points, fill=outline, width=width+4, joint="curve")
    draw.line(points, fill=accent, width=width, joint="curve")
    (ax, ay), (x, y), (cx, cy) = points
    r = min(size, int(min(math.hypot(ax-x, ay-y), math.hypot(cx-x, cy-y)) * .42))
    start, end = sorted(math.degrees(math.atan2(py-y, px-x)) % 360 for px, py in (points[0], points[2]))
    if end-start > 180:
        start, end = end, start+360
    if r >= 4:
        draw.arc((x-r, y-r, x+r, y+r), start, end, fill=accent, width=width)
    draw.ellipse((x-width, y-width, x+width, y+width), fill=accent, outline=outline, width=2)
    font, chinese = label_font(size)
    text = f"{label if chinese else key.replace('_', ' ')} {math.floor(mark['angle_deg'] + .5)}°"
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    w, h = right-left+16, bottom-top+12
    # Put the callout in the margin on the joint's side, away from the measured limb.
    body_left, body_right = (x1-box[0])*scale, (x2-box[0])*scale
    tx = max(0, round(body_left-w-8)) if x < (body_left+body_right)/2 else min(image.width-w, round(body_right+8))
    ty = max(0, min(y-h//2, image.height-h))
    draw.line([(x, y), (int(max(tx, min(x, tx+w))), int(ty+h/2))], fill=accent, width=width)
    draw.rounded_rectangle((tx, ty, tx+w-1, ty+h-1), radius=6, fill=outline, outline=accent, width=2)
    draw.text((tx+8-left, ty+6-top), text, font=font, fill="white")
    return image


def render_stills(store, folder, pairs, record, side):
    media = store.one("SELECT * FROM media WHERE id=?", (record["media"],))
    wanted = {p[side]["frame"]: (i, p) for i, p in enumerate(pairs) if not (folder / f"{i}-{side}.jpg").is_file()}
    if not wanted:
        return
    with frames(store.media_path(media["owner"], media["id"]), json.loads(media["meta"]), preferred_indices=sorted(wanted)) as stream:
        for index, bgr in stream:
            if index in wanted:
                i, pair = wanted[index]
                image = annotate(Image.fromarray(bgr[:, :, ::-1]), pair[side], pair["joint"], pair["label"])
                with atomic(folder / f"{i}-{side}.jpg") as tmp:
                    image.save(tmp, "JPEG", quality=91)
