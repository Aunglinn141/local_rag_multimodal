import contextlib
import os
import shutil
import subprocess
import threading
import time

import psutil


def gpu_memory():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            timeout=2,
            text=True,
        )
        return tuple(float(v) for v in result.stdout.splitlines()[0].split(","))
    except (OSError, IndexError, ValueError, subprocess.TimeoutExpired):
        return 0.0, 0.0


class Adaptive:
    def __init__(self, store):
        self.store = store
        self.inference = threading.Lock()
        self.encoding = threading.Semaphore(max(1, (os.cpu_count() or 2) // 8))
        self.penalty_until = 0.0
        self.measured = 0.0
        self.gpu_headroom = 128.0

    def check_device(self, identity):
        if identity.get("device") == "cuda":
            total, free = gpu_memory()
            if total and free < self.gpu_headroom:
                raise MemoryError("GPU 显存低于推理余量，任务将退避重试")

    def capacity(self):
        free = psutil.virtual_memory().available / 1024**2
        if free < 600 or shutil.disk_usage(self.store.root).free < 256 * 1024**2:
            return 0
        if time.monotonic() < self.penalty_until:
            return 1
        # Until measured, admit a single job. Share one resident inference
        # model, and budget the remaining memory for decode/DTW/encoding.
        if not self.measured:
            return 1
        return max(
            1, min((os.cpu_count() or 2) // 2, int((free - 512) / max(384, self.measured * 1.4)))
        )

    @contextlib.contextmanager
    def measure(self, task, stage):
        start = time.monotonic()
        proc = psutil.Process()
        initial = proc.memory_info().rss / 1024**2
        total, free = gpu_memory()
        initial_gpu = total - free
        peak = [initial, initial_gpu]
        stop = threading.Event()

        def sample():
            while not stop.is_set():
                try:
                    rss = (
                        proc.memory_info().rss
                        + sum(
                            p.memory_info().rss
                            for p in proc.children(recursive=True)
                            if p.is_running()
                        )
                    ) / 1024**2
                    peak[0] = max(peak[0], rss)
                    total, free = gpu_memory()
                    peak[1] = max(peak[1], total - free)
                except psutil.Error:
                    pass
                stop.wait(0.8)

        monitor = threading.Thread(target=sample, daemon=True)
        monitor.start()
        try:
            yield
        finally:
            elapsed = time.monotonic() - start
            stop.set()
            monitor.join(3)
            self.measured = max(self.measured, peak[0] - initial, 1)
            if stage == "decode_inference":
                self.gpu_headroom = max(128.0, 1.25 * (peak[1] - initial_gpu))
            with self.store.transaction() as db:
                db.execute(
                    "INSERT INTO performance VALUES(?,?,?,?,?)", (task, stage, elapsed, *peak)
                )


@contextlib.contextmanager
def acquire(lock, tick):
    while not lock.acquire(timeout=0.2):
        tick()
    try:
        tick()
        yield
    finally:
        lock.release()
