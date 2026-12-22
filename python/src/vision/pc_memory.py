"""PC の空きメモリ。大きなモデルを先に読み込んでよいかを決めるのに使う"""

import ctypes
import sys
from typing import Optional


class _MemoryStatus(ctypes.Structure):
    """Windows の MEMORYSTATUSEX"""

    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
        (name, ctypes.c_ulonglong)
        for name in (
            "total_physical",
            "free_physical",
            "total_page",
            "free_page",
            "total_virtual",
            "free_virtual",
            "free_extended",
        )
    ]


def free_memory_gb() -> Optional[float]:
    """今すぐ使えるメモリ（GB）。分からなければ None"""
    try:
        if sys.platform == "win32":
            status = _MemoryStatus()
            status.length = ctypes.sizeof(status)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return None
            return status.free_physical / 2**30
        with open("/proc/meminfo", encoding="ascii") as info:
            for line in info:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 2**20
    except (OSError, ValueError, AttributeError):
        pass
    return None
