"""Hardware counters of the calling thread only (perf_event_open, pid=0, cpu=-1),
switched on around chosen calls. Groups are enabled one per window, round-robin, so a
window never multiplexes; totals and window counts are written as JSON at exit.

Only the calling thread is counted: in the model that is the main thread, OpenMP thread 0
(the Python wrapper plus its share of the native work), not the 63 workers."""

import atexit
import ctypes
import json
import os
import struct
import threading


def threading_native_id() -> int:
    return threading.get_native_id()


_NR = 298  # perf_event_open, x86_64
_ENABLE, _DISABLE, _GROUP = 0x2400, 0x2401, 1
_FMT = 1 | 2 | 8  # TOTAL_TIME_ENABLED | TOTAL_TIME_RUNNING | GROUP
HW, CACHE, RAW = 0, 3, 4
# (name, type, config); cycles and instructions lead every group (fixed counters).
GROUPS = [
    [
        ("L1i_miss", CACHE, 0x10001),
        ("l2_code_rd_miss", RAW, 0x2424),
        ("iTLB_miss", CACHE, 0x10004),
    ],
    [
        ("icache_data_stall_cyc", RAW, 0x0480),
        ("l2_demand_data_rd_miss", RAW, 0x2124),
        ("dTLB_load_miss", CACHE, 0x10003),
    ],
    [
        ("LLC_load_miss", CACHE, 0x10002),
        ("l1d_replacement", RAW, 0x0151),
        ("dTLB_load_miss_b", CACHE, 0x10003),
    ],
]
# HMD_VLLM_PERFSELF_G3=user: the third group counts user-mode instructions and cycles (GP
# counters, exclude_kernel), page faults and context switches (software events) instead.
SW, USER = 1, 1 << 5
if os.environ.get("HMD_VLLM_PERFSELF_G3") == "user":
    GROUPS[2] = [
        ("instructions_user", HW, 1, USER),
        ("cycles_user", HW, 0, USER),
        ("page_faults", SW, 2),
        ("context_switches", SW, 3),
    ]
_libc = ctypes.CDLL(None, use_errno=True)


def _open(typ: int, config: int, group_fd: int, extra: int = 0) -> int:
    attr = bytearray(128)
    flags = (
        (1 if group_fd == -1 else 0) | (1 << 6) | extra
    )  # disabled (leader only), exclude_hv
    struct.pack_into("IIQQQQQ", attr, 0, typ, 128, config, 0, 0, _FMT, flags)
    buf = (ctypes.c_char * 128).from_buffer(attr)
    fd = _libc.syscall(_NR, buf, 0, -1, group_fd, 0)
    if fd < 0:
        raise OSError(
            ctypes.get_errno(), f"perf_event_open type={typ} config={config:#x}"
        )
    return fd


def _open_task(typ: int, config: int, group_fd: int, tid: int) -> int:
    attr = bytearray(128)
    flags = (1 if group_fd == -1 else 0) | (1 << 6)
    struct.pack_into("IIQQQQQ", attr, 0, typ, 128, config, 0, 0, _FMT, flags)
    buf = (ctypes.c_char * 128).from_buffer(attr)
    fd = _libc.syscall(_NR, buf, tid, -1, group_fd, 0)
    if fd < 0:
        raise OSError(ctypes.get_errno(), f"perf_event_open tid={tid}")
    return fd


WORKER_GROUP = [
    ("L1i_miss", CACHE, 0x10001),
    ("l2_code_rd_miss", RAW, 0x2424),
    ("l2_demand_data_rd_miss", RAW, 0x2124),
]


class Counters:
    """workers=True: also one OpenMP worker per window, round-robin (threads of this process
    pinned to one CPU other than the caller's), counted in the same window."""

    def __init__(self, out: str, workers: bool = False):
        self.out, self.groups, self.windows, self.i = out, [], [0] * len(GROUPS), 0
        self.want_workers, self.workers, self.wwin = workers, None, []
        for g in GROUPS:
            lead = _open(HW, 0, -1)
            fds = [lead, _open(HW, 1, lead)] + [
                _open(e[1], e[2], lead, *e[3:]) for e in g
            ]
            self.groups.append((["cycles", "instructions"] + [e[0] for e in g], fds))
        atexit.register(self.dump)

    def _find_workers(self) -> None:
        me, mine = threading_native_id(), os.sched_getaffinity(0)
        self.workers = []
        for t in sorted(int(x) for x in os.listdir("/proc/self/task")):
            if t == me:
                continue
            try:
                aff = os.sched_getaffinity(t)
            except OSError:
                continue
            if len(aff) == 1 and aff != mine:
                lead = _open_task(HW, 0, -1, t)
                fds = [lead, _open_task(HW, 1, lead, t)] + [
                    _open_task(ty, c, lead, t) for _, ty, c in WORKER_GROUP
                ]
                self.workers.append((t, sorted(aff)[0], fds))
        self.wwin = [0] * len(self.workers)

    def on(self) -> None:
        self.cur = self.i % len(self.groups)
        if self.want_workers:
            if self.workers is None:
                self._find_workers()
            if self.workers:
                self.wcur = self.i % len(self.workers)
                _libc.ioctl(self.workers[self.wcur][2][0], _ENABLE, _GROUP)
        self.i += 1
        _libc.ioctl(self.groups[self.cur][1][0], _ENABLE, _GROUP)

    def off(self) -> None:
        _libc.ioctl(self.groups[self.cur][1][0], _DISABLE, _GROUP)
        self.windows[self.cur] += 1
        if self.want_workers and self.workers:
            _libc.ioctl(self.workers[self.wcur][2][0], _DISABLE, _GROUP)
            self.wwin[self.wcur] += 1

    def dump(self) -> None:
        res = []
        for (names, fds), w in zip(self.groups, self.windows):
            raw = os.read(fds[0], 8 * (3 + len(fds)))
            n, en, run, *vals = struct.unpack(f"{3 + len(fds)}Q", raw)
            res.append(
                {
                    "windows": w,
                    "enabled_ns": en,
                    "running_ns": run,
                    **dict(zip(names, vals)),
                }
            )
        workers = []
        names = ["cycles", "instructions"] + [n for n, _, _ in WORKER_GROUP]
        for (tid, cpu, fds), w in zip(self.workers or [], self.wwin):
            raw = os.read(fds[0], 8 * (3 + len(fds)))
            n, en, run, *vals = struct.unpack(f"{3 + len(fds)}Q", raw)
            workers.append(
                {
                    "tid": tid,
                    "cpu": cpu,
                    "windows": w,
                    "enabled_ns": en,
                    "running_ns": run,
                    **dict(zip(names, vals)),
                }
            )
        extra = getattr(self, "extra", None)
        if extra is not None:
            res.append(
                {"gc_in_windows": extra["n"], "gc_seconds_in_windows": extra["s"]}
            )
        with open(self.out, "w") as f:
            json.dump(
                res if not self.want_workers else {"main": res, "workers": workers},
                f,
                indent=1,
            )
