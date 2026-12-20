"""Generate searchable Qwen captions off the interactive request path."""

import logging
import threading

from .qwen import ModelError


class CaptionWorker:
    def __init__(self, library, model):
        self.library, self.model = library, model
        self.wake, self.stopping = threading.Event(), threading.Event()
        self.running = False
        self.error = None
        self.thread = threading.Thread(
            target=self.run, name="rag-captions", daemon=True
        )

    def start(self):
        self.thread.start()
        self.wake.set()

    def run(self):
        while True:
            self.wake.wait()
            self.wake.clear()
            if self.stopping.is_set():
                return
            self.running, self.error = True, None
            try:
                if self.library.course_path and self.library.rows("SELECT 1 FROM course_visual LIMIT 1"):
                    self.library.index_poses(self.stopping)
                self.library.caption_index(self.model, self.stopping)
            except ModelError as exc:
                self.error = str(exc)
            except Exception:
                logging.getLogger(__name__).exception("资料画面描述索引失败")
                self.error = "索引中断，可重试剩余画面。"
            finally:
                self.running = False

    def status(self):
        return dict(
            running=self.running,
            error=self.error,
            **self.library.caption_counts(self.model.identity),
        )

    def close(self):
        self.stopping.set()
        self.wake.set()
        if self.thread.is_alive():
            self.thread.join()
