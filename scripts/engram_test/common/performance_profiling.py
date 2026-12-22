#!/usr/bin/env python3
"""Shared torch_npu profiling & MEMO helpers matching Mega_Moe/atk/NEW_Run_Mega_Moe.

- Hot-L2 continuous-queue profiling: 5 warmup + 20 active (Level1 + PipeUtilization),
  with queue saturation prefix and per-rank Saved_Profiling output.
- Cold-L2 profiling: 256 MiB L2 flush + Level0 pure kernel (5 warmup + 15 active).
- MEMO: real device HBM via aclrtGetMemInfo + PyTorch PTA max_memory_allocated.
"""

from __future__ import annotations

import csv
import ctypes
import math
import statistics
from pathlib import Path
from typing import Callable

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401


def get_acl_used_bytes() -> int:
    rt = ctypes.CDLL("libascendcl.so")
    free_b = ctypes.c_size_t(0)
    total_b = ctypes.c_size_t(0)
    rt.aclrtGetMemInfo.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    rt.aclrtGetMemInfo.restype = ctypes.c_int
    rc = rt.aclrtGetMemInfo(0, ctypes.byref(free_b), ctypes.byref(total_b))
    if rc != 0:
        raise RuntimeError(f"aclrtGetMemInfo rc={rc}")
    return int(total_b.value - free_b.value)


def parse_engram_kernel_csv(directory: Path) -> list[tuple[float, float, dict[str, float]]]:
    rows: list[tuple[float, float, dict[str, float]]] = []
    for path in sorted(directory.rglob("kernel_details*.csv")):
        with path.open(newline="", encoding="utf-8-sig") as f:
            for raw in csv.DictReader(f):
                row = {k.strip(): v for k, v in raw.items() if k is not None}
                label = " ".join(row.get(k, "") for k in ("Name", "Op Name", "Type", "Kernel Name", "Task Type"))
                if "engramfetch" not in label.replace("_", "").lower():
                    continue
                dur_str = row.get("Duration(us)") or row.get("Task Duration(us)") or row.get("duration(us)") or ""
                start_str = row.get("Start Time(us)") or "0"
                if not dur_str:
                    continue
                start = float(start_str)
                dur = float(dur_str)
                if not math.isfinite(start) or not math.isfinite(dur) or dur <= 0:
                    continue
                pipes: dict[str, float] = {}
                for pk in ("aiv_mte2_ratio", "aiv_mte3_ratio", "aiv_vec_ratio", "aiv_scalar_ratio"):
                    val = row.get(pk, "").strip()
                    if val and val.lower() not in ("n/a", "nan"):
                        try:
                            pipes[pk] = float(val)
                        except ValueError:
                            pass
                rows.append((start, dur, pipes))
    rows.sort(key=lambda x: x[0])
    return rows


def run_hot_profiled_5_20(
    operation: Callable[[int], None],
    profiling_dir: Path,
    group,
    prefix_iters: int = 12,
) -> tuple[list[float], dict[str, float]]:
    """Mega_Moe-style 5-warmup + 20-active Level1 PipeUtilization continuous-queue capture.

    Passes iteration index `i` (0..24) to `operation(i)` so callers can rotate distinct
    random `indices` each step (real Decode/Prefill behavior without artificial L2 hits
    from replaying identical indices). Uses a compact `prefix_iters` queue-saturation
    prefix after `dist.barrier(group)` to minimize inter-rank phase drift.
    """
    profiler = torch_npu.profiler
    profiling_dir.mkdir(parents=True, exist_ok=True)
    experimental_config = profiler._ExperimentalConfig(
        export_type=profiler.ExportType.Text,
        aic_metrics=profiler.AiCMetrics.PipeUtilization,
        profiler_level=profiler.ProfilerLevel.Level1,
        l2_cache=False,
        data_simplification=False,
    )

    prefix = torch.zeros((8192, 8192), dtype=torch.float32, device="npu")
    torch.exp(prefix, out=prefix)
    torch.npu.synchronize()
    dist.barrier(group)

    with profiler.profile(
        activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
        schedule=profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
        on_trace_ready=profiler.tensorboard_trace_handler(str(profiling_dir)),
        profile_memory=False,
        with_stack=False,
        with_flops=False,
        with_modules=False,
        experimental_config=experimental_config,
    ) as prof:
        torch.npu.synchronize()
        dist.barrier(group)
        for _ in range(prefix_iters):
            torch.exp(prefix, out=prefix)
        for i in range(25):  # 5 warmup + 20 active
            operation(i)
        torch.npu.synchronize()
        prof.step()

    rows = parse_engram_kernel_csv(profiling_dir)
    if len(rows) < 25:
        raise RuntimeError(f"{profiling_dir}: expected 25 engram_fetch launches, got {len(rows)}")
    active_rows = rows[-20:]
    durs = [r[1] for r in active_rows]
    pipe_avg: dict[str, float] = {}
    for pk in ("aiv_mte2_ratio", "aiv_mte3_ratio", "aiv_vec_ratio", "aiv_scalar_ratio"):
        vals = [r[2][pk] for r in active_rows if pk in r[2]]
        if vals:
            pipe_avg[pk] = round(statistics.mean(vals), 4)
    return durs, pipe_avg


def run_cold_profiled(
    operation: Callable[[int], None],
    l2_flush: torch.Tensor,
    profiling_dir: Path,
    group,
    rank: int,
    iters: int = 15,
) -> list[float]:
    """Symmetric all-rank 256 MiB L2-flush Level0 pure-kernel capture.

    ALL ranks enable `torch_npu.profiler` identically (eliminating single-rank host
    dispatch skew) and synchronize via `dist.barrier(group)` before every launch so
    all ranks contend concurrently on the Scale-Up UB interconnect.
    """
    del rank
    for i in range(5):
        l2_flush.zero_()
        torch.npu.synchronize()
        dist.barrier(group)
        operation(i)
    torch.npu.synchronize()
    dist.barrier(group)

    profiling_dir.mkdir(parents=True, exist_ok=True)
    exp_cfg = torch_npu.profiler._ExperimentalConfig(
        profiler_level=torch_npu.profiler.ProfilerLevel.Level0,
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
    )
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(profiling_dir)),
        experimental_config=exp_cfg,
    ):
        for i in range(iters):
            l2_flush.zero_()
            torch.npu.synchronize()
            dist.barrier(group)
            operation(5 + i)
            torch.npu.synchronize()

    rows = parse_engram_kernel_csv(profiling_dir)
    if len(rows) < iters:
        raise RuntimeError(f"{profiling_dir}: expected {iters} cold engram_fetch launches, got {len(rows)}")
    return [r[1] for r in rows[-iters:]]
