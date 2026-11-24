"""Memory backpressure for this ComfyUI process only (no other process control)."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
from functools import lru_cache
import logging
import os
from pathlib import Path
import time

LOG = logging.getLogger(__name__)
GIB = 1024 ** 3


@dataclass(frozen=True)
class ProcessMemory:
    total: int
    used: int


@lru_cache(maxsize=1)
def _windows_memory_api():
    # Cache ctypes classes and DLL bindings. Rebuilding POINTER(struct) types
    # each frame would grow ctypes' global pointer-type cache indefinitely.
    if os.name == "nt":
        from ctypes import wintypes
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
                (name, ctypes.c_ulonglong) for name in
                ("total_phys", "avail_phys", "total_page", "avail_page", "total_virtual", "avail_virtual", "avail_extended")]
        class ProcessCounters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in
                ("peak_working", "working", "peak_paged", "paged", "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile", "private")]
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MemoryStatus)]
        kernel.GlobalMemoryStatusEx.restype = wintypes.BOOL
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessCounters), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        return kernel, psapi, MemoryStatus, ProcessCounters


def process_memory():
    if os.name == "nt":
        kernel, psapi, MemoryStatus, ProcessCounters = _windows_memory_api()
        status, counters = MemoryStatus(), ProcessCounters()
        status.length = ctypes.sizeof(status)
        counters.cb = ctypes.sizeof(counters)
        if not kernel.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise ctypes.WinError(ctypes.get_last_error())
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        # Count private committed pages too: paging out must not conceal growing
        # allocations and let this node drive ComfyUI into swap thrashing.
        return ProcessMemory(int(status.total_phys), int(max(counters.working, counters.private)))
    if Path("/proc/self/status").is_file():
        values = {}
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(("VmRSS:", "VmSwap:")):
                key, value = line.split(":", 1)
                values[key] = int(value.split()[0]) * 1024
        total = int(os.sysconf("SC_PHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
        return ProcessMemory(total, values.get("VmRSS", 0) + values.get("VmSwap", 0))
    import psutil  # Already provided by ComfyUI; no installer or environment mutation.
    info = psutil.Process(os.getpid()).memory_info()
    return ProcessMemory(int(psutil.virtual_memory().total), int(info.rss))


class MemoryGuard:
    def __init__(self, enabled=True, *, reader=process_memory, interrupt=lambda: None,
                 status=lambda _text: None, timeout=30.0, clock=time.monotonic, sleep=time.sleep):
        self.enabled = enabled
        self.reader, self.interrupt, self.status = reader, interrupt, status
        self.timeout, self.clock, self.sleep = timeout, clock, sleep

    def checkpoint(self, reserve_bytes=0, phase=""):
        self.interrupt()
        if not self.enabled:
            return
        started, waiting, last_notice = self.clock(), False, float("-inf")
        while True:
            self.interrupt()
            try:
                memory = self.reader()
            except Exception as exc:
                raise RuntimeError(f"无法读取 ComfyUI 进程内存，内存保护已阻止继续分配：{exc}") from exc
            if memory.total <= 0 or memory.used < 0:
                raise RuntimeError("ComfyUI 进程内存读数无效")
            cap = int(memory.total * .85)
            # Hysteresis prevents repeatedly starting/stopping at the 85% edge.
            resume = int(memory.total * .82) if waiting else cap
            if memory.used < resume and memory.used + max(0, int(reserve_bytes)) <= cap:
                if waiting:
                    self.status(f"内存保护：ComfyUI 占用已回落至 {memory.used / memory.total:.1%}，继续{phase}")
                return
            now = self.clock()
            if now - last_notice >= 2:
                text = (f"内存保护：ComfyUI {memory.used / GIB:.2f}/{memory.total / GIB:.2f} GiB"
                        f"（{memory.used / memory.total:.1%}），预留 {max(0, reserve_bytes) / GIB:.2f} GiB；"
                        f"暂停{phase}，等待低于 85% 上限")
                self.status(text)
                LOG.warning(text)
                last_notice = now
            if now - started >= self.timeout:
                raise RuntimeError("ComfyUI 进程内存持续接近或超过 85%，已停止本节点，避免继续分配。"
                                   "未强制关闭其他程序，未修改分辨率或画质参数。")
            waiting = True
            self.sleep(.2)
