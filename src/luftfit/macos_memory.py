"""Read macOS process footprint and host memory counters without spawning tools."""

import ctypes as c
import os
import sys
from dataclasses import dataclass


class _RusageV4(c.Structure):
    # Darwin SDK sys/resource.h, struct rusage_info_v4.
    _fields_ = [
        ("uuid", c.c_uint8 * 16),
        ("before_footprint", c.c_uint64 * 7),
        ("footprint", c.c_uint64),
        ("before_high_water", c.c_uint64 * 20),
        ("high_water", c.c_uint64),
        ("after_high_water", c.c_uint64 * 6),
    ]


class _VMStats(c.Structure):
    # Darwin SDK mach/vm_statistics.h, HOST_VM_INFO64 revision 2 prefix.
    _fields_ = [
        ("initial_page_counts", c.c_uint32 * 4),
        ("before_page_io", c.c_uint64 * 2),
        ("pageins", c.c_uint64),
        ("pageouts", c.c_uint64),
        ("fault_counters", c.c_uint64 * 5),
        ("purgeable_speculative", c.c_uint32 * 2),
        ("decompressions", c.c_uint64),
        ("compressions", c.c_uint64),
        ("swapins", c.c_uint64),
        ("swapouts", c.c_uint64),
        ("page_counts", c.c_uint32 * 4),
        ("total_uncompressed", c.c_uint64),
        ("swapped", c.c_uint64),
    ]


@dataclass(frozen=True)
class HostPaging:
    pageins: int
    pageouts: int
    swapins: int
    swapouts: int
    compressions: int
    decompressions: int


class MacMemory:
    def __init__(self):
        if sys.platform != "darwin":
            raise RuntimeError("Process footprint sampling requires macOS")
        lib = c.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
        self._process = lib.proc_pid_rusage
        self._process.argtypes = [c.c_int, c.c_int, c.POINTER(_RusageV4)]
        self._process.restype = c.c_int
        self._pid = os.getpid()

        lib.mach_host_self.argtypes = []
        lib.mach_host_self.restype = c.c_uint32
        self._host = lib.mach_host_self()
        self._host_stats = lib.host_statistics64
        self._host_stats.argtypes = [c.c_uint32, c.c_int, c.POINTER(_VMStats), c.POINTER(c.c_uint32)]
        self._host_stats.restype = c.c_int

        self._sysctl = lib.sysctlbyname
        self._sysctl.argtypes = [c.c_char_p, c.c_void_p, c.POINTER(c.c_size_t), c.c_void_p, c.c_size_t]
        self._sysctl.restype = c.c_int

    def process(self) -> tuple[int, int]:
        usage = _RusageV4()
        if self._process(self._pid, 4, c.byref(usage)):
            error = c.get_errno()
            raise OSError(error, f"proc_pid_rusage: {os.strerror(error)}")
        return usage.footprint, usage.high_water

    def paging(self) -> HostPaging:
        stats = _VMStats()
        count = c.c_uint32(c.sizeof(stats) // c.sizeof(c.c_uint32))
        required = count.value
        result = self._host_stats(self._host, 4, c.byref(stats), c.byref(count))
        if result or count.value < required:
            raise RuntimeError(f"Unable to read host VM statistics (result {result}, words {count.value})")
        return HostPaging(stats.pageins, stats.pageouts, stats.swapins, stats.swapouts,
                          stats.compressions, stats.decompressions)

    def pressure(self) -> int | None:
        level = c.c_int()
        size = c.c_size_t(c.sizeof(level))
        result = self._sysctl(b"kern.memorystatus_vm_pressure_level",
                              c.byref(level), c.byref(size), None, 0)
        return level.value if result == 0 and level.value in (1, 2, 4) else None
