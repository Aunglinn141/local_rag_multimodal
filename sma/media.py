import io
import json
import math
import shutil
import subprocess
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

from .algorithms.schema import (
    HEAD_EDGES, JOINTS, LEFT_EAR, LEFT_EYE, LEFT_MOUTH, LIMB_EDGES, LIMB_INDICES,
    NOSE, RIGHT_EAR, RIGHT_EYE, RIGHT_MOUTH,
)
from .storage import staging_dir


class MediaError(ValueError):
    pass


class VideoTooLarge(MediaError):
    pass


MAX_BYTES = 100_000_000
MAX_PIXELS = 3840 * 2160
GUARD = ["-protocol_whitelist", "file,pipe", "-format_whitelist", "mov,matroska,webm,avi"]
FRAME_TIMES = ["-select_streams", "v:0", "-show_frames", "-show_entries",
               "frame=best_effort_timestamp_time:frame_side_data="]
TIME_FORMAT = "default=nw=1:nk=1"


def front_indexed_mp4(prefix):
    """Only speculate on MOV-family files with the index before media data."""
    if prefix[4:8] != b"ftyp":
        return False
    offset = 0
    while offset + 8 <= len(prefix):
        size = int.from_bytes(prefix[offset:offset + 4], "big")
        kind = prefix[offset + 4:offset + 8]
        if kind == b"moov":
            return size >= 8
        if size < 8 or kind not in (b"ftyp", b"wide", b"free", b"skip"):
            break
        offset += size
    return False


class UploadTimeline:
    """Feed ffprobe only committed bytes of the growing file. Receiving never waits on decoding."""

    def __init__(self, path, resources):
        self.path = path
        self.changed = threading.Condition()
        self.available = 0
        self.done = False
        self.output = resources.enter_context(tempfile.TemporaryFile(dir=path.parent))
        self.errors = resources.enter_context(tempfile.TemporaryFile(dir=path.parent))
        self.process = subprocess.Popen(
            ["ffprobe", "-v", "error", "-protocol_whitelist", "pipe", "-format_whitelist", "mov",
             "-probesize", "65536", "-analyzeduration", "250000", "-max_pixels", str(MAX_PIXELS),
             "-threads", "2", *FRAME_TIMES, "-of", TIME_FORMAT, "pipe:0"],
            stdin=subprocess.PIPE, stdout=self.output, stderr=self.errors,
        )
        self.feeder = threading.Thread(target=self.feed, name="sma-upload-timeline", daemon=True)
        resources.callback(self.close)
        self.feeder.start()

    def update(self, size, done=False):
        with self.changed:
            self.available, self.done = size, done
            self.changed.notify()

    def feed(self):
        try:
            with self.process.stdin as pipe, self.path.open("rb") as source:
                pos = 0
                while True:
                    with self.changed:
                        self.changed.wait_for(lambda: self.available > pos or self.done)
                        remaining = self.available - pos
                    if remaining <= 0:
                        return
                    data = source.read(min(remaining, 256 * 1024))
                    if not data:
                        return
                    pipe.write(data)
                    pos += len(data)
        except OSError:
            # An unsupported stream or a cancelled request can close the pipe first.
            pass

    def result(self, duration, frame_count):
        if not str(frame_count).isdecimal() or int(frame_count) <= 0:
            self.close()
            return None
        try:
            code = self.process.wait(timeout=max(40, duration * 12))
        except subprocess.TimeoutExpired:
            self.close()
            return None
        if code or self.errors.tell():
            return None
        self.output.seek(0)
        try:
            pts = frame_timestamps(self.output)
        except MediaError:
            return None
        return pts if len(pts) == int(frame_count) else None

    def close(self):
        self.update(0, done=True)
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        if self.feeder.ident is not None:
            self.feeder.join()
        self.process.stdin.close()


def check_video_header(header):
    supported = (
        header[4:8] == b"ftyp"
        or header.startswith(b"\x1aE\xdf\xa3")
        or (header.startswith(b"RIFF") and header[8:12] == b"AVI ")
    )
    if not supported:
        raise MediaError("请选择可解码的 MP4、MOV、WebM、MKV 或 AVI 视频")


def frame_timestamps(lines):
    try:
        pts = np.fromiter((round(float(line) * 1000) for line in lines), dtype=np.int64)
    except (ValueError, OverflowError) as e:
        raise MediaError("视频缺少可用的显示时间戳") from e
    if not len(pts) or np.any(np.diff(pts) <= 0):
        raise MediaError("缺少视频帧或帧时间戳不递增")
    return pts


def probe(path, timeline=None):
    with open(path, "rb") as f:
        check_video_header(f.read(16))

    def read(args, output_format="json", timeout=40):
        command = ["ffprobe", "-v", "error", *GUARD, *args, "-of", output_format, str(path)]
        try:
            p = subprocess.run(command, capture_output=True, timeout=timeout)
            if p.returncode or p.stderr.strip():
                raise MediaError("视频损坏或容器格式不受支持")
            return p.stdout
        except subprocess.TimeoutExpired as e:
            raise MediaError("无法读取视频流或时间戳") from e

    try:
        info = json.loads(read(["-select_streams", "v:0", "-show_streams", "-show_format"]))
    except json.JSONDecodeError as e:
        raise MediaError("无法读取视频流信息") from e
    if not info.get("streams"):
        raise MediaError("文件缺少视频流")
    stream = info["streams"][0]
    try:
        duration = float(info["format"]["duration"])
        w, h = int(stream["width"]), int(stream["height"])
    except (KeyError, ValueError) as e:
        raise MediaError("视频缺少尺寸或时长") from e
    if not math.isfinite(duration) or duration <= 0:
        raise MediaError("无法读取有效的视频时长")
    if not 0 < w * h <= MAX_PIXELS:
        raise MediaError("视频超出分辨率限制（最高 4K）")
    rotation = next(
        (int(s["rotation"]) for s in stream.get("side_data_list", []) if "rotation" in s), 0
    )
    if rotation % 90:
        raise MediaError("仅支持 90 度倍数的旋转标记")
    if rotation % 180:
        w, h = h, w
    pts = timeline.result(duration, stream.get("nb_frames")) if timeline else None
    if pts is None:
        pts = frame_timestamps(
            io.BytesIO(read(FRAME_TIMES, output_format=TIME_FORMAT, timeout=max(40, duration * 12)))
        )
    fps = 1000 * (len(pts) - 1) / (pts[-1] - pts[0]) if len(pts) > 1 else 1 / duration
    return dict(
        width=w,
        height=h,
        rotation=rotation,
        duration_ms=round(duration * 1000),
        first_pts_ms=int(pts[0]),
        pts_ms=(pts - pts[0]).tolist(),
        fps=round(fps, 4) or fps,
        container=info["format"]["format_name"],
        coordinate_system="display_px_x_right_y_down",
    )


def _sample_filter(indices):
    """Describe exact runs of equally spaced source frames in a bounded FFmpeg expression."""
    steps = np.diff(indices)
    if not len(steps):
        return f"select='eq(n,{int(indices[0])})'"
    edges = np.r_[0, np.flatnonzero(steps[1:] != steps[:-1]) + 1, len(steps)]
    if len(edges) > 65:
        return None
    terms = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        start, end, step = indices[lo], indices[hi], steps[lo]
        term = f"between(n,{start},{end})"
        if step != 1:
            term += f"*not(mod(n-{start},{step}))"
        terms.append(term)
    return "select='" + "+".join(terms) + "'"


@contextmanager
def frames(path, meta, *, preferred_indices=None):
    """Yield display-oriented BGR frames with their original source indices.

    A compact selection can be pushed into FFmpeg. For irregular selections the
    caller still filters the complete stream using the same indices.
    """
    frame_count = len(meta["pts_ms"])
    output_indices = range(frame_count)
    filters = []
    if (
        preferred_indices is not None
        and 0 < len(preferred_indices) < frame_count
        and (len(preferred_indices) <= 8 or (preferred_indices[0] == 0 and preferred_indices[-1] == frame_count - 1))
    ):
        selection = _sample_filter(preferred_indices)
        if selection:
            filters = ["-vf", selection]
            if preferred_indices[-1] != frame_count - 1:
                filters += ["-frames:v", str(len(preferred_indices))]
            output_indices = preferred_indices
    p = subprocess.Popen(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            *GUARD,
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-an",
            *filters,
            "-threads",
            "2",
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "pipe:1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    timer = threading.Timer(max(120, meta["duration_ms"] / 1000 * 12), p.kill)
    timer.start()

    def iterate():
        size = meta["width"] * meta["height"] * 3
        for index in output_indices:
            data = p.stdout.read(size)
            if len(data) != size:
                raise MediaError("视频帧解码失败或超时")
            yield index, np.frombuffer(data, np.uint8).reshape(meta["height"], meta["width"], 3)
        if p.stdout.read(1) or p.wait(timeout=10):
            raise MediaError("解码帧数与时间戳不一致")

    try:
        yield iterate()
    finally:
        timer.cancel()
        if p.poll() is None:
            p.kill()
        p.stdout.close()
        p.wait()


def encode(command, tick):
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    # Only time out a stalled export. Long videos can keep writing for hours.
    target = Path(command[-1])
    last_size = 0
    last_write = time.monotonic()
    try:
        while process.poll() is None:
            tick()
            size = target.stat().st_size if target.exists() else 0
            if size != last_size:
                last_size, last_write = size, time.monotonic()
            elif time.monotonic() - last_write > 240:
                raise MediaError("视频导出长时间没有进展")
            time.sleep(0.1)
        if process.returncode:
            raise MediaError("FFmpeg 视频导出失败")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def preview_path(folder, start_ms, end_ms):
    return folder / f"preview-{start_ms}-{end_ms}.mp4"


def encode_webm(source, target):
    encode(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            *GUARD,
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
            "-c:v",
            "libvpx-vp9",
            "-deadline",
            "realtime",
            "-cpu-used",
            "6",
            "-row-mt",
            "1",
            "-threads",
            "2",
            "-crf",
            "34",
            "-b:v",
            "0",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "libopus",
            "-fps_mode",
            "vfr",
            "-enc_time_base",
            "1/1000",
            str(target),
        ],
        lambda: None,
    )


def same_recorded_motion(previous, previous_ms, current, current_ms):
    """Check whether two scored moments contain the same moving footage after a trim or re-encode."""
    fps, width, height = 24, 80, 64

    def window(source, center):
        start = max(0, center - 5000)
        result = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", *GUARD, "-ss", f"{start/1000:.3f}",
             "-threads", "2", "-i", str(source), "-t", "10", "-map", "0:v:0", "-an",
             "-vf", f"fps={fps},scale={width}:{height}:flags=area,format=gray",
             "-threads", "1", "-f", "rawvideo", "pipe:1"],
            capture_output=True, check=True, timeout=8,
        )
        frames = np.frombuffer(result.stdout, np.uint8).reshape(-1, height, width)
        return frames, round((center - start) * fps / 1000)

    try:
        before, _ = window(previous, previous_ms)
        after, center = window(current, current_ms)
    except (OSError, subprocess.SubprocessError, ValueError):
        return False

    # Nine frames over two seconds must match both the scene and the moving pixels.
    # A stationary camera and the same background alone cannot establish a replay.
    offsets = np.arange(9) * (fps // 4)
    span = offsets[-1]
    if min(len(before), len(after)) <= span:
        return False
    start = np.clip(center - span // 2, 0, len(after) - span - 1)
    sample = after[start + offsets].astype(np.int16)
    moving = np.ptp(sample, axis=0) >= 16
    if moving.sum() < 24:
        return False
    middle = span // 2
    centers = before[middle:len(before) - middle, ::4, ::4].astype(np.int16)
    distances = np.abs(centers - sample[len(offsets) // 2, ::4, ::4]).mean(axis=(1, 2))
    for i in np.flatnonzero(distances <= 2.0):
        matches = np.zeros(len(sample), dtype=bool)
        # A cut can shift the frame chosen by the FPS filter by one sample.
        # Neighbouring candidates for consecutive probes never overlap.
        for shift in (0, -1, 1):
            positions = np.clip(i + offsets + shift, 0, len(before) - 1)
            difference = np.abs(before[positions] - sample)
            matches |= (difference.mean(axis=(1, 2)) <= 1.25) & (difference[:, moving].mean(axis=1) <= 4.0)
            if matches.all():
                return True
    return False


def reference_preview(source, target, meta, start, end, tick):
    pts = np.asarray(meta["pts_ms"])
    first = int(pts[np.searchsorted(pts, start)])
    # Express evidence in original-video milliseconds, while the public
    # player starts at zero and contains only the reviewed interval.
    following = np.searchsorted(pts, end, side="right")
    stop = int(pts[following]) if following < len(pts) else meta["duration_ms"]
    length = stop - first
    seek = ["-ss", f"{first / 1000:.6f}"]
    # Input seeking skips the minutes before a short excerpt. Preserve the original
    # decode/discard path for containers whose video clock starts at an offset.
    fast_seek = meta.get("first_pts_ms") == 0
    encode(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            *GUARD,
            *(seek if fast_seek else []),
            "-i",
            str(source),
            *([] if fast_seek else seek),
            "-t",
            f"{length / 1000:.6f}",
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-threads",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-fps_mode",
            "vfr",
            "-enc_time_base",
            "1/1000",
            "-movflags",
            "+faststart",
            str(target),
        ],
        tick,
    )


def draw_head(layer, xy, measured, width, observed, predicted):
    """Show the 2D ear line, head tilt and projected nose direction when visible."""
    if len(xy) <= RIGHT_EAR:
        return
    visible = np.isfinite(xy).all(axis=1)
    thickness = max(1, width - 1)
    outline = (35, 40, 32, 255)

    def pixel(p):
        return tuple(np.rint(p).astype(int))

    def line(start, end, color):
        a, b = pixel(start), pixel(end)
        cv2.line(layer, a, b, outline, thickness + 2, cv2.LINE_AA)
        cv2.line(layer, a, b, color, thickness, cv2.LINE_AA)

    # An ear midpoint follows head tilt even with the face turned away.
    # Prefer direct observations when only the near ear is visible in profile.
    ears = [k for k in (LEFT_EAR, RIGHT_EAR) if visible[k]]
    anchors = [k for k in ears if measured[k]] or ears
    # In a rear view anatomical left appears on screen left. Some pose
    # networks still return high-confidence eye/nose points inside the hair.
    # Use the shoulder midpoint for a roll-independent down axis. A short ear
    # baseline relative to the projected nose still permits a genuine profile.
    if len(ears) == 2 and visible[:2].all():
        baseline = xy[RIGHT_EAR] - xy[LEFT_EAR]
        midpoint = xy[ears].mean(axis=0)
        down = xy[:2].mean(axis=0) - midpoint
        span = np.linalg.norm(baseline)
        cross = baseline[0] * down[1] - baseline[1] * down[0]
        if span > max(4, 0.2 * np.linalg.norm(down)) and cross > 0.45 * span * np.linalg.norm(down):
            if not visible[NOSE] or abs((xy[NOSE] - midpoint) @ baseline) < 0.8 * span**2:
                visible[[NOSE, LEFT_EYE, RIGHT_EYE]] = False
                visible[LEFT_MOUTH:RIGHT_MOUTH + 1] = False
    if not anchors:
        anchors = [k for k in (LEFT_EYE, RIGHT_EYE) if visible[k]]
    if not anchors and visible[NOSE]:
        anchors = [NOSE]
    if anchors:
        center = xy[anchors].mean(axis=0)
    elif visible[[0, 1, 6, 7]].all():
        neck = xy[:2].mean(axis=0)
        center = neck + 0.35 * (neck - xy[6:8].mean(axis=0))
        if not ((center >= 0).all() and (center < (layer.shape[1], layer.shape[0])).all()):
            return
        cv2.circle(layer, pixel(center), thickness + 3, outline, 3, cv2.LINE_AA)
        cv2.circle(layer, pixel(center), thickness + 3, predicted, 1, cv2.LINE_AA)
    else:
        return
    if visible[:2].all():
        direct = bool(anchors) and measured[anchors].all() and measured[:2].all()
        line(xy[:2].mean(axis=0), center, observed if direct else predicted)
    for a, b in HEAD_EDGES:
        if max(a, b) < len(xy) and visible[a] and visible[b]:
            line(xy[a], xy[b], observed if measured[a] and measured[b] else predicted)
    # The screen-space ear-to-nose vector is meaningful in profile. Near a
    # frontal view a short downward projection is also possible at neutral pitch.
    if ears and visible[NOSE] and measured[NOSE] and measured[anchors].all():
        direction = xy[NOSE] - center
        length = np.linalg.norm(direction)
        profile = True
        if len(anchors) == 2:
            baseline = xy[anchors[1]] - xy[anchors[0]]
            profile = abs(direction @ baseline) > 0.2 * (baseline @ baseline)
        if profile and length > max(4, 2 * thickness):
            tip = xy[NOSE] + direction * min(0.4, 12 / length)
            for color, stroke in ((outline, thickness + 2), (observed, thickness)):
                cv2.arrowedLine(layer, pixel(center), pixel(tip), color, stroke, cv2.LINE_AA, tipLength=0.35)
    for k in (NOSE, LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR, LEFT_MOUTH, RIGHT_MOUTH):
        if k >= len(visible) or not visible[k]:
            continue
        radius = thickness + 1
        cv2.circle(layer, pixel(xy[k]), radius + 1, outline, -1, cv2.LINE_AA)
        cv2.circle(layer, pixel(xy[k]), radius, observed if measured[k] else predicted,
                   -1 if measured[k] else 1, cv2.LINE_AA)


def render(source, meta, pose, report, target, cfg, tick):
    # A sparse transparent VFR layer keeps the input video as the time master.
    # This avoids buffering full decoded frames or producing a CFR annotation.
    pts = np.asarray(meta["pts_ms"])
    # Use one common rectangle for all layers. Even offsets preserve chroma alignment.
    points = pose.xy[pose.valid]
    if pose.xy.shape[1] > RIGHT_EAR:
        torso = pose.xy[pose.valid[:, [0, 1, 6, 7]].all(axis=1)]
        neck = torso[:, :2].mean(axis=1)
        points = np.concatenate((points, neck + 0.35 * (neck - torso[:, 6:8].mean(axis=1))))
    overlay_x, overlay_y, width, height = 0, 0, 2, 2
    if points.size:
        margin = cfg.line_width + 5 + (12 if pose.xy.shape[1] > RIGHT_EAR else 0)
        left, top = np.floor(points.min(axis=0)).astype(int) - margin
        right, bottom = np.ceil(points.max(axis=0)).astype(int) + margin + 1
        if report["events"]:
            left, top = 0, 0
            right, bottom = max(120, right), max(32, bottom)
        overlay_x, overlay_y = max(0, left // 2 * 2), max(0, top // 2 * 2)
        width = max(1, min(meta["width"], (right + 1) // 2 * 2) - overlay_x)
        height = max(1, min(meta["height"], (bottom + 1) // 2 * 2) - overlay_y)
    with staging_dir(target.parent) as folder:
        entries = ["ffconcat version 1.0"]
        prev_key = None
        previous_time = None
        count = 0
        event_list = report["events"]
        segment = report.get("practice_segment", [pose.pts_ms[0], pose.pts_ms[-1]])
        for i, t in enumerate(pts):
            if i % 30 == 0:
                tick()
            j = np.searchsorted(pose.pts_ms, t)
            j = min(
                {max(int(j) - 1, 0), min(int(j), len(pose.pts_ms) - 1)},
                key=lambda k: abs(int(pose.pts_ms[k]) - t),
            )
            if (
                segment is None or not segment[0] <= t <= segment[1]
                or abs(pose.pts_ms[j] - t) > min(cfg.gap_ms / 2, 600 / cfg.fps)
            ):
                j = -1
            bad = frozenset(e["body_part"] for e in event_list if e["start_ms"] <= t <= e["end_ms"])
            key = (j, bad)
            if key == prev_key:
                continue
            prev_key = key
            if previous_time is not None:
                entries.append(f"duration {(t - previous_time) / 1000:.6f}")
            previous_time = t
            layer = np.zeros((height, width, 4), np.uint8)
            if j >= 0:
                visible = pose.valid[j]
                coordinates = np.nan_to_num(pose.xy[j]).round().astype(int) - (overlay_x, overlay_y)
                for a, b in LIMB_EDGES:
                    if max(a, b) < len(visible) and visible[a] and visible[b]:
                        hot = JOINTS[a] in bad or JOINTS[b] in bad
                        if "torso" in bad and {a, b} <= {0, 1, 6, 7}:
                            hot = True
                        color = (*cfg.highlight_bgr, 255) if hot else (208, 216, 218, 255)
                        cv2.line(
                            layer,
                            tuple(coordinates[a]),
                            tuple(coordinates[b]),
                            color,
                            cfg.line_width,
                            cv2.LINE_AA,
                        )
                for k in LIMB_INDICES:
                    if k >= len(visible) or not visible[k]:
                        continue
                    color = (*cfg.highlight_bgr, 255) if JOINTS[k] in bad else (243, 242, 233, 255)
                    cv2.circle(layer, tuple(coordinates[k]), 4, color, -1, cv2.LINE_AA)
                head_xy = np.where(visible[:, None], pose.xy[j], np.nan) - (overlay_x, overlay_y)
                draw_head(layer, head_xy, visible, cfg.line_width, (208, 216, 218, 255), (30, 151, 255, 255))
            if j >= 0 and bad:
                cv2.circle(layer, (14, 18), 4, (*cfg.highlight_bgr, 255), -1)
                cv2.putText(
                    layer, "DEVIATION", (24, 23), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 255, 255, 255), 1, cv2.LINE_AA,
                )
            name = f"{count:06}.png"
            if (
                not cv2.imwrite(str(folder / name), layer)
                or shutil.disk_usage(folder).free < 128 * 1024**2
            ):
                raise MediaError("标注临时目录空间不足")
            entries.extend([f"file '{name}'", "option framerate 1000"])
            count += 1
        (folder / "overlay.ffconcat").write_text("\n".join(entries) + "\n", encoding="ascii")
        encode_overlay(source, target, folder, overlay_x, overlay_y, len(pts), tick)


def encode_overlay(source, target, folder, overlay_x, overlay_y, frame_count, tick):
    # A millisecond-rounded layer can end just after the last original frame.
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        *GUARD,
        "-i",
        str(source),
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(folder / "overlay.ffconcat"),
        "-filter_complex",
        f"[0:v:0]setpts=PTS-STARTPTS[base];[base][1:v]overlay=x={overlay_x}:y={overlay_y}:eof_action=repeat,"
        f"trim=end_frame={frame_count},pad=ceil(iw/2)*2:ceil(ih/2)*2[v]",
        "-map",
        "[v]",
        "-map",
        "0:a:0?",
        "-c:a",
        "aac",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-fps_mode",
        "vfr",
        "-enc_time_base",
        "1/1000",
        "-movflags",
        "+faststart",
        "-metadata:s:v:0",
        "rotate=0",
        str(target),
    ]
    encode(command, tick)


def render_people(source, target, meta, pts, people, line_width, tick):
    """Draw all tracked people on the full original timeline, including audio."""
    observed = (205, 242, 40, 255)
    estimated = (30, 151, 255, 255)
    outline = (35, 40, 32, 255)
    with staging_dir(target.parent) as folder:
        entries = ["ffconcat version 1.0"]
        last_time, last_blank = None, False
        for i, (t, persons) in enumerate(zip(pts, people)):
            tick()
            if last_blank and not persons:
                continue
            layer = np.zeros((meta["height"], meta["width"], 4), np.uint8)
            for xy, measured in persons:
                visible = np.isfinite(xy).all(axis=1)
                coords = np.nan_to_num(xy).round().astype(int)
                for a, b in LIMB_EDGES:
                    if max(a, b) < len(visible) and visible[a] and visible[b]:
                        color = observed if measured[a] and measured[b] else estimated
                        cv2.line(layer, coords[a], coords[b], outline, line_width + 2, cv2.LINE_AA)
                        cv2.line(layer, coords[a], coords[b], color, line_width, cv2.LINE_AA)
                for k in LIMB_INDICES:
                    if k >= len(visible) or not visible[k]:
                        continue
                    color = observed if measured[k] else estimated
                    cv2.circle(layer, coords[k], line_width + 2, outline, -1, cv2.LINE_AA)
                    cv2.circle(layer, coords[k], line_width + 1, color,
                               -1 if measured[k] else 1, cv2.LINE_AA)
                draw_head(layer, xy, measured, line_width, observed, estimated)
            name = f"{i:08}.png"
            if not cv2.imwrite(str(folder / name), layer, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise MediaError("无法写入骨架图层，请检查可用磁盘空间")
            if last_time is not None:
                entries.append(f"duration {(t - last_time) / 1000:.6f}")
            entries.extend([f"file '{name}'", "option framerate 1000"])
            last_time, last_blank = t, not persons
        (folder / "overlay.ffconcat").write_text("\n".join(entries) + "\n", encoding="ascii")
        encode_overlay(source, target, folder, 0, 0, len(meta["pts_ms"]), tick)
