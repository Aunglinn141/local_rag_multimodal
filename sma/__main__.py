import argparse
from pathlib import Path
import json
import os
import shutil
import time
import urllib.error
import urllib.request
import zipfile

from .storage import atomic, staging_dir


def models():
    folder = Path(os.environ.get("SMA_MODELS", "models"))
    folder.mkdir(parents=True, exist_ok=True)
    base = "https://download.openmmlab.com/mmpose/v1/projects/"
    artifacts = {
        "yolox_tiny.onnx": "rtmposev1/onnx_sdk/yolox_tiny_8xb8-300e_humanart-6f3252f9.zip",
        "rtmw.onnx": "rtmw/onnx_sdk/rtmw-dw-l-m_simcc-cocktail14_270e-256x192_20231122.zip",
    }
    for filename, url in artifacts.items():
        if (folder / filename).exists():
            continue
        with staging_dir(folder) as temp:
            archive = Path(temp) / "model.zip"
            with (
                urllib.request.urlopen(base + url, timeout=60) as response,
                archive.open("wb") as out,
            ):
                shutil.copyfileobj(response, out)
            with zipfile.ZipFile(archive) as z:
                names = [
                    n for n in z.namelist() if n.endswith(".onnx") and not n.startswith("__MACOSX")
                ]
                if len(names) != 1:
                    raise ValueError("模型存档内容与预期不一致")
                with (
                    atomic(folder / filename) as tmp,
                    tmp.open("wb") as out,
                    z.open(names[0]) as model,
                ):
                    shutil.copyfileobj(model, out)
        print(folder / filename)


def argument_parser(extra_commands=()):
    p = argparse.ArgumentParser(description="Skeleton Motion Assessment")
    p.add_argument(
        "command",
        choices=["serve", "models", "lite-model", "doctor", "benchmark", *extra_commands],
        nargs="?",
        default="serve",
    )
    p.add_argument("--data", default=os.environ.get("SMA_DATA", "runtime"))
    p.add_argument("--provider", choices=["rtmw", "mediapipe", "mediapipe_lite"])
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--api-only", action="store_true")
    return p


def lite_model():
    folder = Path(os.environ.get("SMA_MODELS", "models"))
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "pose_landmarker_lite.task"
    if not target.exists():
        url = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
               "pose_landmarker_lite/float16/1/pose_landmarker_lite.task")
        with atomic(target) as tmp:
            try:
                with urllib.request.urlopen(url, timeout=45) as response, tmp.open("wb") as out:
                    shutil.copyfileobj(response, out)
            except (urllib.error.URLError, TimeoutError) as error:
                raise SystemExit(f"Pose Lite 权重下载失败。可将模型保存到 {target.resolve()}\n{url}") from error
            with zipfile.ZipFile(tmp) as bundle:
                if not {"pose_detector.tflite", "pose_landmarks_detector.tflite"} <= set(bundle.namelist()):
                    raise ValueError("Pose Lite 模型包内容不完整")
    print(target.resolve())


def main():
    args = argument_parser().parse_args()
    if args.command == "lite-model":
        lite_model()
        return
    if args.command == "models":
        models()
        return
    from .services.jobs import Jobs
    from .settings import defaults

    cfg = defaults()
    if args.provider:
        cfg.pose = args.provider
    jobs = Jobs(args.data, initial=cfg)
    if args.command == "benchmark":
        import numpy as np

        rows = jobs.store.rows("""SELECT p.*, t.kind, m.meta FROM performance p JOIN task t ON t.id=p.task
                                  JOIN media m ON m.id=json_extract(t.payload,'$.media_id')""")
        for kind, stage in sorted({(r["kind"], r["stage"]) for r in rows}):
            samples = [r for r in rows if r["stage"] == stage and r["kind"] == kind]
            clip_seconds = sum(json.loads(r["meta"])["duration_ms"] / 1000 for r in samples)
            print(
                json.dumps(
                    dict(
                        kind=kind,
                        stage=stage,
                        samples=len(samples),
                        p50_seconds=float(np.median([r["seconds"] for r in samples])),
                        p95_seconds=float(np.percentile([r["seconds"] for r in samples], 95)),
                        input_seconds_per_wall_second=clip_seconds
                        / max(0.001, sum(r["seconds"] for r in samples)),
                        peak_process_tree_rss_mb=max(r["rss_mb"] for r in samples),
                        peak_device_used_mb=max(r["gpu_mb"] for r in samples),
                    )
                )
            )
        if not rows:
            print("No completed measurements.")
        return
    _, active = jobs.snapshot()
    if args.provider and active.pose != args.provider:
        active.pose = args.provider
        jobs.activate(active)
    if args.command == "doctor":
        from .verification import golden
        from .services.resources import gpu_memory

        for name in ("ffmpeg", "ffprobe"):
            path = shutil.which(name)
            if not path:
                raise SystemExit(f"Missing {name}")
            print(name, path)
        golden(active, jobs.registry)
        started = time.perf_counter()
        try:
            model = jobs.pipeline.load_model(active)
            print(
                json.dumps(model.identity),
                "startup_s",
                round(time.perf_counter() - started, 3),
                "gpu_total_free_mb",
                gpu_memory(),
            )
        finally:
            jobs.pipeline.close()
        return
    from .api import create_app
    import uvicorn
    import logging
    from logging.handlers import RotatingFileHandler

    logger = logging.getLogger("sma")
    logger.setLevel(logging.INFO)
    handler = RotatingFileHandler(
        jobs.store.root / "service.log", maxBytes=2_000_000, backupCount=3, encoding="utf8"
    )
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    logger.info("starting service port=%s pose=%s", args.port, active.pose)
    entry = "docs" if args.api_only else "ui/"
    print(
        f"http://127.0.0.1:{args.port}/{entry}  |  REST /api/v1  |  provider {active.pose}",
        flush=True,
    )
    uvicorn.run(create_app(jobs=jobs, ui=not args.api_only), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
