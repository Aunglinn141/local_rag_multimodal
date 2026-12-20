"""OpenCV camera with one replaceable input slot and a single inference worker."""

import base64
import threading
import time
from collections import deque

import cv2
import numpy as np
import psutil

from ..algorithms.pose import MediaPipe, SingleSubject
from ..algorithms.schema import LIMB_EDGES, LIMB_INDICES
from ..algorithms.squat import PHASES, SquatTracker
from ..algorithms import taichi
from ..media import draw_head
from ..storage import uid
from .pipeline import keys


class CameraSession:
    def __init__(
        self,
        cfg,
        template,
        make_model,
        inference,
        camera_index=0,
        capture=None,
        expected_hash=None,
    ):
        self.id = uid()
        self.cfg, self.template = cfg, template
        self.make_model, self.inference = make_model, inference
        self.camera_index, self.capture = camera_index, capture or cv2.VideoCapture
        self.expected_hash = expected_hash
        self.changed = threading.Condition()
        self.stopped = threading.Event()
        self.latest = self.output = self.error = None
        self.touched = time.perf_counter()
        self.origin = self.touched
        self.seq = self.dropped = 0
        self.sent = {}
        self.display_ms = deque(maxlen=120)
        self.threads = [
            threading.Thread(target=fn, daemon=True) for fn in (self.read, self.process)
        ]

    def start(self):
        for thread in self.threads:
            thread.start()

    def stop(self, error=None):
        with self.changed:
            if not self.stopped.is_set():
                self.error = error
            self.stopped.set()
            self.changed.notify_all()

    def read(self):
        camera = None
        try:
            camera = self.capture(self.camera_index)
            if not camera.isOpened():
                raise RuntimeError("无法打开本机摄像头，请检查设备和摄像头权限")
            camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            while not self.stopped.is_set():
                ok, frame = camera.read()
                stamp = time.perf_counter()
                if not ok:
                    raise RuntimeError("摄像头没有返回画面")
                with self.changed:
                    if stamp - self.touched > 15:
                        break
                    if self.latest is not None:
                        self.dropped += 1
                    self.latest = (stamp, frame)
                    self.changed.notify_all()
        except Exception as exc:
            self.stop(str(exc))
        finally:
            if camera is not None:
                camera.release()
            self.stop()

    def process(self):
        model = None
        try:
            with self.changed:
                self.changed.wait_for(
                    lambda: self.latest is not None or self.stopped.is_set(), 10
                )
                if self.stopped.is_set():
                    return
                if self.latest is None:
                    raise RuntimeError("等待摄像头首帧超时")
            tai = self.template is not None and self.template.get("kind")=="taichi"
            if tai:
                tracker = taichi.Follower(self.template.get("profile"),self.cfg)
            else:
                tracker = SquatTracker(self.cfg.squat, self.template)
                tracker.rejected = deque(maxlen=20)
            subject = SingleSubject()
            recent, latency = deque(maxlen=120), deque(maxlen=120)
            while not self.inference.acquire(timeout=0.2):
                if self.stopped.is_set():
                    return
            try:
                if self.make_model is MediaPipe:
                    model = self.make_model(self.cfg, live=True)
                else:
                    model = self.make_model(self.cfg)
            finally:
                self.inference.release()
            if (
                self.expected_hash
                and model.identity["model_hash"] != self.expected_hash
            ):
                raise ValueError("姿态模型权重与参考版本不同，请重建参考版本")
            if tai and self.template.get("signature"):
                _,signature=keys(self.cfg,self.template["versions"],model.identity)
                if signature!=self.template["signature"]:
                    raise ValueError("当前姿态模型与太极参考版本不一致")
            while not self.stopped.is_set():
                with self.changed:
                    self.changed.wait_for(
                        lambda: self.latest is not None or self.stopped.is_set(), 0.5
                    )
                if self.stopped.is_set() or not self.inference.acquire(timeout=0.1):
                    continue
                try:
                    with self.changed:
                        sample, self.latest = self.latest, None
                    if sample is None:
                        continue
                    stamp, frame = sample
                    if time.perf_counter() - stamp > self.cfg.squat.gap_ms / 1000:
                        self.dropped += 1
                        continue
                    h, w = frame.shape[:2]
                    if max(h, w) > 640:
                        frame = cv2.resize(
                            frame,
                            (
                                max(1, round(w * 640 / max(h, w))),
                                max(1, round(h * 640 / max(h, w))),
                            ),
                            interpolation=cv2.INTER_AREA,
                        )
                    points, confidence = model.detect(frame)
                finally:
                    self.inference.release()
                xy, conf, valid, flag = subject.select(
                    points, confidence, frame.shape, self.cfg.confidence_min
                )
                if flag == 3:
                    subject = SingleSubject()
                t = round((stamp - self.origin) * 1000)
                if tracker.last_t is not None and t <= tracker.last_t:
                    continue
                if tai:
                    feedback=tracker.update(t,xy,valid,conf,flag)
                else:
                    before = tracker.rejected[-1] if tracker.rejected else None
                    rep, reason = tracker.update(t, xy, valid, conf, flag)
                    if rep and not self.template:
                        tracker.rejected.clear()
                    if not reason and tracker.rejected and tracker.rejected[-1] is not before:
                        reason = tracker.rejected[-1]["reason"]
                    phase = PHASES[tracker.phase] if tracker.armed else "等待站稳"
                    feedback=dict(phase=None if reason else phase,count=tracker.repetitions,cue=reason or tracker.cue,
                                  last=tracker.last_result,incomplete=tracker.rejected[-1] if tracker.rejected else None)
                for a, b in LIMB_EDGES:
                    if max(a, b) < len(valid) and valid[a] and valid[b]:
                        cv2.line(
                            frame,
                            tuple(xy[a].astype(int)),
                            tuple(xy[b].astype(int)),
                            (175, 210, 25),
                            2,
                        )
                for k in LIMB_INDICES:
                    if k < len(valid) and valid[k]:
                        cv2.circle(frame, tuple(xy[k].astype(int)), 2, (175, 210, 25), -1, cv2.LINE_AA)
                draw_head(
                    frame,
                    np.where(valid[:, None], xy, np.nan),
                    valid,
                    2,
                    (175, 210, 25),
                    (0, 150, 225),
                )
                ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if not ok:
                    raise RuntimeError("实时预览编码失败")
                encoded = base64.b64encode(jpeg).decode("ascii")
                now = time.perf_counter()
                recent.append(now)
                latency.append((now - stamp) * 1000)
                with self.changed:
                    self.seq += 1
                    self.sent[self.seq] = stamp
                    self.sent.pop(self.seq - 120, None)
                    self.output = dict(
                        seq=self.seq,
                        image=encoded,
                        **feedback,
                        fps=round(
                            (len(recent) - 1) / max(0.001, recent[-1] - recent[0]), 1
                        ),
                        feedback_p95_ms=round(float(np.percentile(latency, 95)), 1),
                        display_p95_ms=round(
                            float(np.percentile(self.display_ms, 95)), 1
                        )
                        if self.display_ms
                        else None,
                        cpu_percent=psutil.cpu_percent(),
                        dropped=self.dropped,
                        provider=model.identity["provider"],
                    )
                    self.changed.notify_all()
        except Exception as exc:
            self.stop(str(exc))
        finally:
            if model is not None:
                model.close()
            self.stop()

    def poll(self, after, shown):
        with self.changed:
            self.touched = time.perf_counter()
            stamp = self.sent.pop(shown, None)
            if stamp is not None:
                self.display_ms.append((self.touched - stamp) * 1000)
            self.changed.wait_for(lambda: self.seq > after or self.stopped.is_set(), 1)
            if self.stopped.is_set():
                return dict(stopped=True, error=self.error)
            return self.output if self.seq > after else dict(waiting=True)
