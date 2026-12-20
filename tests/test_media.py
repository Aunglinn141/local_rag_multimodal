import json
import subprocess

import numpy as np

from sma.media import MediaError, frames, probe, render, same_recorded_motion
from sma.services.jobs import Clip
from sma.settings import defaults
from sma.verification import fixture


def test_vfr_rotation_audio(work):
    # Unequal source-frame spacing, an audio track and a 90-degree display matrix.
    raw = work / "vfr.mp4"
    rotated = work / "rotated.mp4"
    args = [
        "ffmpeg",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=220x180:rate=20:duration=2",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=330:duration=2",
        "-vf",
        "select='not(eq(mod(n,5),1))'",
        "-fps_mode",
        "vfr",
        "-c:v",
        "libx264",
        "-c:a",
        "aac",
        str(raw),
    ]
    subprocess.run(args, check=True)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-display_rotation",
            "90",
            "-i",
            str(raw),
            "-c",
            "copy",
            str(rotated),
        ],
        check=True,
    )
    meta = probe(rotated)
    assert (meta["width"], meta["height"]) == (180, 220)
    assert len(set(np.diff(meta["pts_ms"]))) > 1
    selected = np.array([0, 1, 3, 5, 7, 10, 13, len(meta["pts_ms"]) - 1])
    expected = {}
    with frames(rotated, meta) as decoded:
        for i, frame in decoded:
            assert frame.shape == (220, 180, 3)
            if i in selected:
                expected[i] = frame
    with frames(rotated, meta, preferred_indices=selected) as decoded:
        sampled = dict(decoded)
    assert list(sampled) == selected.tolist()
    for i in selected:
        np.testing.assert_array_equal(sampled[i], expected[i])
    # A review image must use the exact rotated source frame, including on a VFR video.
    for subset in ([3], [3, 7]):
        with frames(rotated, meta, preferred_indices=subset) as decoded:
            pictures = dict(decoded)
        assert list(pictures) == subset
        for i in subset:
            np.testing.assert_array_equal(pictures[i], expected[i])
    trace = fixture(len(meta["pts_ms"]), meta["pts_ms"][-1])
    trace.pts_ms = np.array(meta["pts_ms"])
    output = work / "overlay.mp4"
    render(rotated, meta, trace, {"events": []}, output, defaults(), lambda: None)
    out = probe(output)
    assert out["pts_ms"] == meta["pts_ms"]
    assert (out["width"], out["height"]) == (180, 220)
    streams = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(output)]
        )
    )["streams"]
    assert any(s["codec_type"] == "audio" for s in streams)


def test_oversize_and_out_of_range(jobs, work, video):
    with video.open("rb") as f:
        try:
            jobs.store.upload(f, "practice", "fixture", 16)
        except MediaError:
            pass
        else:
            raise AssertionError("file limit ignored")
    from sma.services.jobs import Problem
    import pytest

    clip = Clip(
        action_id="test", view="front", side="neutral", source="fixture", consent=True, end_ms=20000
    )
    with video.open("rb") as f, pytest.raises(Problem):
        jobs.submit("reference", f, clip)
    assert not jobs.store.rows("select * from media")
    assert not [p for p in jobs.store.root.glob("owners/*/originals/*") if p.is_file()]


def test_retake_verifies_moving_pixels_after_trimming_and_reencoding(work):
    y, x = np.ogrid[:96, :160]
    background = (60 + (x // 16 + y // 16) % 2 * 20).astype(np.uint8)
    def recording(name, height):
        output = work / name
        images = np.broadcast_to(background, (120, 96, 160)).copy()
        for i, frame in enumerate(images):
            left = 16 + i // 2
            frame[height:height + 16, left:left + 12] = 205
        subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "160x96",
                        "-r", "24", "-i", "pipe:0", "-c:v", "libx264", str(output)],
                       input=images.tobytes(), check=True)
        return output
    prior = recording("prior.mp4", 38)
    other = recording("other.mp4", 43)
    clipped = work / "trimmed.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-ss", "1.25", "-i", str(prior), "-t", "3.25", "-an",
                    "-vf", "scale=240:144", "-c:v", "libx264", "-crf", "21", str(clipped)], check=True)
    assert same_recorded_motion(prior, 2600, clipped, 1500)
    assert not same_recorded_motion(prior, 2600, other, 2600)


def test_streamed_front_indexed_timeline_matches_seekable_decode(jobs, work, video, monkeypatch):
    import sma.media as media

    fast = work / "faststart.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-c", "copy", "-movflags",
                    "+faststart", str(fast)], check=True)
    expected = probe(fast)
    data = fast.read_bytes()
    assert media.front_indexed_mp4(data[:4096])
    assert not media.front_indexed_mp4(video.read_bytes()[:4096])
    scans = []
    real_result = media.UploadTimeline.result
    def result(self, duration, count):
        timestamps = real_result(self, duration, count)
        scans.append(timestamps)
        return timestamps
    monkeypatch.setattr(media.UploadTimeline, "result", result)
    _, actual = jobs.store.upload((data[i:i+11] for i in range(0, len(data), 11)),
                                  "local", "reference", media.MAX_BYTES)
    assert actual == expected
    assert len(scans) == 1 and scans[0] is not None

    def interrupted():
        yield data[:512]
        raise ConnectionError("closed during upload")
    import pytest
    with pytest.raises(ConnectionError):
        jobs.store.upload(interrupted(), "local", "practice", media.MAX_BYTES)
    assert len(jobs.store.rows("SELECT id FROM media")) == 1
    assert len(list(jobs.store.root.glob("owners/*/originals/*"))) == 1
