"""Per-run diagnostic heartbeats. No GPU synchronization or global hooks."""
from __future__ import annotations

from contextlib import contextmanager
import logging
import threading
import time

LOG = logging.getLogger(__name__)
PREFIX = "[闲兔 VSR 流式解码保存]"


def duration(seconds):
    seconds = max(0, int(seconds))
    return f"{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


class RunLog:
    def __init__(self, total, guard, interval=3.0):
        self.total, self.guard, self.interval = total, guard, interval
        self.started = time.perf_counter()
        self.lock, self.stop_event = threading.RLock(), threading.Event()
        self.stages, self.totals = {}, {}
        self.decoded = self.written = self.queued = 0
        self.first_frame = None
        self.last_report = 0.0
        self.thread = None

    def note(self, text):
        # The launcher parses percentages by byte offset; full-width brackets
        # before a number can terminate its pipe reader. Keep log punctuation ASCII.
        text = text.replace("（", "(").replace("）", ")")
        LOG.info("%s %s", PREFIX, text)

    def __enter__(self):
        self.thread = threading.Thread(target=self._heartbeat, name="XiantuVSR-log", daemon=True)
        self.thread.start()
        return self

    def __exit__(self, kind, value, _tb):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join()
        self.report("结束" if kind is None else f"停止：{value}")
        with self.lock:
            timings = " · ".join(f"{name} {seconds:.2f}s" for name, seconds in self.totals.items())
        self.note("各阶段累计调用耗时（并行阶段有重叠，不等于总耗时）：" + timings)

    def _heartbeat(self):
        while not self.stop_event.wait(self.interval):
            try:
                self.report("运行中")
            except Exception:
                # Diagnostic sampling must never interrupt model execution.
                LOG.debug("VSR diagnostic heartbeat unavailable", exc_info=True)

    @contextmanager
    def phase(self, lane, label, key=None, announce=True):
        started = time.perf_counter()
        with self.lock:
            previous = self.stages.get(lane)
            self.stages[lane] = (label, started)
        if announce:
            self.note(f"{lane}：{label}，开始")
        try:
            yield
        finally:
            elapsed = time.perf_counter() - started
            with self.lock:
                if previous is None:
                    self.stages.pop(lane, None)
                else:
                    self.stages[lane] = previous
                tag = key or label
                self.totals[tag] = self.totals.get(tag, 0) + elapsed
            if announce:
                self.note(f"{lane}：{label}，耗时 {elapsed:.2f}s")

    def mark_decoded(self, value):
        with self.lock:
            self.decoded = value
            if self.first_frame is None:
                self.first_frame = time.perf_counter()

    def mark_written(self, value):
        now = time.perf_counter()
        with self.lock:
            self.written = value
            report = value in (1, self.total) or now - self.last_report >= 3
            if report:
                self.last_report = now
        if report:
            self.report("进度")

    def queue_depth(self, value):
        with self.lock:
            self.queued = value

    def report(self, heading):
        now = time.perf_counter()
        with self.lock:
            written, decoded, queued = self.written, self.decoded, self.queued
            active = "；".join(f"{lane}：{label}（{now - started:.1f}s）"
                              for lane, (label, started) in self.stages.items()) or "收尾中"
            rate = written / max(.001, now - self.first_frame) if self.first_frame is not None and written else 0
        speed = f"{rate:.2f} 帧/s" if rate else "-- 帧/s"
        eta = duration((self.total - written) / rate) if rate else "--"
        try:
            memory = self.guard.reader()
            memory_text = f"ComfyUI 内存 {memory.used / 1024 ** 3:.2f} GiB（{memory.used / memory.total:.1%}）"
        except Exception:
            memory_text = "ComfyUI 内存读数不可用"
        self.note(f"{heading} · 解码 {decoded}/{self.total} · 已送入编码器 {written}/{self.total}"
                  f" · 帧缓存队列 {queued}/2 · {speed} · 已用 {duration(now - self.started)}"
                  f" · 预计剩余 {eta} · {memory_text} · {active}")
