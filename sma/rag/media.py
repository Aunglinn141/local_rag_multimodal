"""Bounded image and video sampling for retrieval, independent of pose scoring."""

import io
import json
import math
from pathlib import Path
import subprocess
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from ..images import read_still


IMAGES = {".jpg", ".jpeg", ".png", ".webp"}
VIDEOS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".wmv"}
FORMATS = [
    "-protocol_whitelist",
    "file,pipe",
    "-format_whitelist",
    "mov,matroska,webm,avi,asf",
]


def jpeg(image):
    output = io.BytesIO()
    image.save(output, format="JPEG", quality=85)
    return output.getvalue()


def person_crop(picture, box):
    if not box or len(box) != 4:
        return None
    left, top, right, bottom = box
    if not (0 <= left < right <= 1000 and 0 <= top < bottom <= 1000):
        return None
    with Image.open(io.BytesIO(picture)) as image:
        pad_x, pad_y = .04 * (right - left), .04 * (bottom - top)
        bounds = (max(0, math.floor((left - pad_x) * image.width / 1000)),
                  max(0, math.floor((top - pad_y) * image.height / 1000)),
                  min(image.width, math.ceil((right + pad_x) * image.width / 1000)),
                  min(image.height, math.ceil((bottom + pad_y) * image.height / 1000)))
        if min(bounds[2] - bounds[0], bounds[3] - bounds[1]) < 20:
            return None
        return jpeg(image.crop(bounds).convert("RGB"))


def comparison_sheet(pictures):
    columns = math.ceil(math.sqrt(len(pictures)))
    width, height, label_height = 320, 274, 28
    sheet = Image.new("RGB", (columns * width, math.ceil(len(pictures) / columns) * height), "#242424")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=22)
    for index, data in enumerate(pictures):
        x, y = index % columns * width, index // columns * height
        with Image.open(io.BytesIO(data)) as image:
            image.thumbnail((width - 4, height - label_height - 4), Image.Resampling.LANCZOS)
            sheet.paste(image, (x + (width - image.width) // 2, y + (height + label_height - image.height) // 2))
        draw.text((x + 6, y), str(index + 1), fill="white", font=font)
    return jpeg(sheet)


def descriptor(image):
    """A normalized spatial descriptor for visual example retrieval."""
    thumb = image.resize((64, 64), Image.Resampling.BILINEAR)
    hsv = np.asarray(thumb.convert("HSV"))
    gray = np.asarray(ImageOps.grayscale(thumb), dtype=np.float32)
    dy, dx = np.gradient(gray)
    magnitude = np.hypot(dx, dy)
    direction = np.mod(np.arctan2(dy, dx), np.pi)
    regions = []
    for y in range(0, 64, 16):
        for x in range(0, 64, 16):
            box = np.s_[y : y + 16, x : x + 16]
            gradients = np.histogram(
                direction[box], 8, (0, np.pi), weights=magnitude[box]
            )[0]
            colors = [np.histogram(hsv[box][:, :, i], 8, (0, 256))[0] for i in range(3)]
            for hist in [gradients, *colors]:
                regions.append(hist / max(float(hist.sum()), 1.0))
    vector = np.sqrt(np.concatenate(regions)).astype(np.float32)
    return vector / max(float(np.linalg.norm(vector)), 1e-8)


def run_media(command):
    try:
        result = subprocess.run(command, capture_output=True, timeout=40)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError("无法读取视频，请检查 FFmpeg、FFprobe 和视频文件") from exc
    if result.returncode:
        raise ValueError("无法解码此视频")
    return result.stdout


def video_still(path, ms):
    raw = run_media([
        "ffmpeg", "-nostdin", "-v", "error", *FORMATS, "-ss", f"{ms / 1000:.3f}", "-i", str(path),
        "-map", "0:v:0", "-frames:v", "1", "-an", "-vf",
        "scale='min(960,iw)':'min(960,ih)':force_original_aspect_ratio=decrease", "-threads", "1",
        "-f", "image2pipe", "-c:v", "mjpeg", "pipe:1",
    ])
    return read_still(io.BytesIO(raw)) if raw else None


@lru_cache(maxsize=48)
def nearby_video_frames(path, signature, ms):
    frames = []
    for t in sorted({max(0, ms - 1000), ms + 1000} - {ms}):
        try:
            image = video_still(path, t)
        except ValueError:
            continue
        if image is not None:
            frames.append((t, jpeg(image)))
    return frames


SAMPLING_VERSION = 2


def sample(path: Path, suffix: str, *, extended=False):
    if suffix in IMAGES:
        return "image", [(None, read_still(path))]
    if suffix not in VIDEOS:
        raise ValueError("请选择 JPEG、PNG、WebP、MP4、MOV、WebM、MKV、AVI 或 WMV 文件")
    raw = run_media(
        [
            "ffprobe",
            "-v",
            "error",
            *FORMATS,
            "-select_streams",
            "v:0",
            "-show_entries",
            "format=duration:stream=width,height",
            "-of",
            "json",
            str(path),
        ]
    )
    try:
        metadata = json.loads(raw)
        stream = metadata["streams"][0]
        duration = float(metadata["format"]["duration"])
        if (
            not math.isfinite(duration)
            or duration <= 0
            or not 0 < stream["width"] * stream["height"] <= 3840 * 2160
        ):
            raise ValueError
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise ValueError("视频缺少有效画面、时长或超过 4K") from exc
    samples = []
    for ms in sorted(
        {0, *(int(duration * 1000 * fraction) for fraction in (0.25, 0.5, 0.75))}
    ):
        image = video_still(path, ms)
        if image is not None:
            samples.append((ms, image))
    if not samples:
        raise ValueError("未能从视频提取画面")
    if extended and duration > 8:
        # Keep the historical four frame IDs. New IDs cover the entire recording, including its last quarter.
        windows = min(60, math.ceil(duration / 10))
        width = duration * 1000 / windows
        def motion_view(image):
            # Suppress brightness shifts and downweight the outer background.
            view = np.asarray(image.convert("L").resize((48, 48)), dtype=np.float32)[4:46, 6:42]
            return view - np.mean(view)
        previous = motion_view(samples[0][1])
        for window in range(windows):
            best = None
            for fraction in (0.25, 0.75):
                ms = int((window + fraction) * width)
                image = video_still(path, ms)
                if image is None:
                    continue
                view = motion_view(image)
                difference = float(np.mean(np.abs(view - previous)))
                previous = view
                if best is None or difference > best[0]:
                    best = difference, ms, image
            if best is not None and all(t != best[1] for t, _ in samples):
                samples.append((best[1], best[2]))
    return "video", samples
