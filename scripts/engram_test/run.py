#!/usr/bin/env python3
"""Top-level pipeline orchestrator mirroring Mega_Moe/atk/NEW_Run_Mega_Moe/run.py.

Orchestrates 3-way multi-card dist Dual-Benchmark L2 acceptance:
  - g : CPU FP64 / 0-ULP Golden (`execution/gen_golden.py`)
  - n : NPU Benchmark = Official DeepEP-Ascend 1.1.0 (`execution/run_npu_worker.py -m n`)
  - o : NPU DUT = Ours DeepEP-lueelu 698431e (`execution/run_npu_worker.py -m o`)
  - compare: per-rank 0-ULP + ATK `CvFusedDoubleBenchmarkAccuracyCompare` -> `compare_result_<json>.csv`
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from comparison.compare import compare_case_all_ranks  # noqa: E402
from comparison.compare_results import summarize_and_write_csv  # noqa: E402
from execution.gen_golden import run_golden_suite  # noqa: E402


def _run_torchrun(
    script: Path,
    extra_args: list[str],
    *,
    world_size: int,
    pythonpath: str | None,
    master_port: int,
    extra_env: dict[str, str] | None = None,
) -> None:
    env = os.environ.copy()
    if pythonpath:
        env["PYTHONPATH"] = pythonpath
    else:
        env.pop("PYTHONPATH", None)
    if extra_env:
        env.update(extra_env)

    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={world_size}",
        f"--master_port={master_port}",
        str(script),
        *extra_args,
    ]
    print(f">>> RUN: {' '.join(cmd)} (PYTHONPATH={pythonpath or '<default>'})", flush=True)
    proc = subprocess.run(cmd, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}")


def run_suite(
    json_path: Path,
    *,
    modes: str,
    out_dir: Path,
    official_pypath: str,
    ours_pypath: str,
    ids: str | None = None,
    prof: bool = False,
    cold_prof: bool = False,
    memo: bool = False,
    keep_tensors: bool = False,
    base_port: int = 29700,
) -> dict:
    cases = json.loads(json_path.read_text(encoding="utf-8"))
    if ids:
        id_set = {int(x) for x in ids.split(",") if x.strip()}
        cases = [c for c in cases if int(c["id"]) in id_set]
    world_size = int(cases[0]["world_size"])
    json_name = json_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    # Phase 1: CPU Golden (g)
    if "g" in modes:
        run_golden_suite(json_path, out_dir, [int(c["id"]) for c in cases] if ids else None)

    worker = ROOT / "execution" / "run_npu_worker.py"
    common_flags = ["-f", str(json_path), "--out", str(out_dir)]
    if ids:
        common_flags.extend(["--ids", ids])
    if prof:
        common_flags.append("--prof")
    if cold_prof:
        common_flags.append("--cold_prof")
    if memo:
        common_flags.append("--memo")
    if (prof or cold_prof or memo) and "g" not in modes:
        common_flags.append("--skip_save_output")

    # Phase 2: NPU Benchmark (n = Official DeepEP-Ascend 1.1.0)
    if "n" in modes:
        off_env: dict[str, str] = {}
        off_ld = os.environ.get("OFFICIAL_LD_LIB", "").strip()
        if off_ld:
            cur_ld = os.environ.get("LD_LIBRARY_PATH", "")
            off_env["LD_LIBRARY_PATH"] = f"{off_ld}:{cur_ld}" if cur_ld else off_ld
        _run_torchrun(
            worker,
            ["-m", "n", *common_flags],
            world_size=world_size,
            pythonpath=official_pypath,
            master_port=base_port,
            extra_env=off_env or None,
        )

    # Phase 3: NPU DUT (o = Ours DeepEP-lueelu 698431e)
    if "o" in modes:
        _run_torchrun(
            worker,
            ["-m", "o", *common_flags],
            world_size=world_size,
            pythonpath=ours_pypath,
            master_port=base_port + 1,
            extra_env={"DEEPEP_ENGRAM_ASYNC_LAUNCH": "1"},
        )

    # Phase 4: Compare & CSV summary
    summary = {"json_name": json_name, "modes": modes}
    if len(modes) >= 2 and not (modes == "on" and (prof or cold_prof or memo)):
        all_results = {}
        for c in cases:
            cid = int(c["id"])
            all_results[cid] = compare_case_all_ranks(out_dir, json_name, c, modes=modes)
        summary = summarize_and_write_csv(out_dir, json_name, cases, all_results)
        print(
            f"\n=== PIPELINE SUMMARY [{json_name}] ({modes}) ===\n"
            f"  passed: {summary['passed_cases']}/{summary['total_cases']} | "
            f"overall: {'PASS' if summary['overall_pass'] else 'FAIL'} | "
            f"csv: {summary['csv_path']}\n",
            flush=True,
        )

    # Clean large intermediate tensor blobs to bound /tmp disk footprint
    if not keep_tensors:
        for sub in ("golden", "npu_benchmark", "engram_fetch", "input"):
            target = (
                out_dir
                / sub
                / ("cpu_benchmark" if sub == "golden" else "dist_npu_bm" if sub == "npu_benchmark" else "")
                / json_name
            )
            if target.exists():
                shutil.rmtree(target, ignore_errors=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-card dist EngramBuffer Dual-Benchmark L2 Pipeline")
    ap.add_argument("-f", "--json_path", type=Path, required=True)
    ap.add_argument("-m", "--mod", default="go", help="Modes: g, o, n, go, gon, gn, on")
    ap.add_argument("--out", type=Path, default=ROOT / "output")
    ap.add_argument("--official_pypath", type=str, default="")
    ap.add_argument("--ours_pypath", type=str, default=str(ROOT.parents[1]))
    ap.add_argument("--ids", type=str, default=None)
    ap.add_argument("--prof", action="store_true")
    ap.add_argument("--cold_prof", action="store_true")
    ap.add_argument("--memo", action="store_true")
    ap.add_argument("--keep_tensors", action="store_true")
    ap.add_argument("--base_port", type=int, default=29700)
    args = ap.parse_args()

    run_suite(
        args.json_path,
        modes=args.mod,
        out_dir=args.out,
        official_pypath=args.official_pypath,
        ours_pypath=args.ours_pypath,
        ids=args.ids,
        prof=args.prof,
        cold_prof=args.cold_prof,
        memo=args.memo,
        keep_tensors=args.keep_tensors,
        base_port=args.base_port,
    )


if __name__ == "__main__":
    main()
