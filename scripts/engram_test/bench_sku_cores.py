#!/usr/bin/env python3
"""Multi-card Ascend 950DT 28C/32C/36C & sliced AIV core-count verification.

Validates 0-ULP accuracy (including holes, padded decode graphs, and col-major
SF single-task vs multi-task ping-pong paths) and Cold/Hot-L2 pure-kernel
latency across DEEPEP_ENGRAM_NUM_VEC_CORES values (e.g. 28, 32, 36, 56, 64, 72).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.performance_profiling import run_cold_profiled, run_hot_profiled_5_20  # noqa: E402


def _make_buf(group, epl, hidden, max_t, ept, dtype, sf_packs):
    from deep_ep import EngramBuffer

    ng, nr = EngramBuffer.get_storage_size_hint(group, epl, hidden, max_t, ept, dtype=dtype, num_sf_packs=sf_packs)
    nq, qd, rr = EngramBuffer.get_theoretical_config(group, len(epl), max_t, ept)
    try:
        return EngramBuffer(
            group,
            num_gpu_bytes=ng,
            num_rdma_storage_bytes=nr,
            use_cpu_rdma_storage=False,
            num_allocated_qps=nq,
            qp_depth=qd,
            restrict_rd_atomic=rr,
            explicitly_destroy=True,
            use_huge1g_page=True,
        )
    except Exception:
        return EngramBuffer(
            group,
            num_gpu_bytes=ng,
            num_rdma_storage_bytes=nr,
            use_cpu_rdma_storage=False,
            num_allocated_qps=nq,
            qp_depth=qd,
            restrict_rd_atomic=rr,
            explicitly_destroy=True,
            use_huge1g_page=False,
        )


def _gen_indices(epl: list[int], t: int, ept: int, world: int, rank: int, mode: str, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed + rank * 7919)
    layers = []
    for li, n in enumerate(epl):
        total = world * n
        idx = torch.randint(0, total, (t, ept), generator=g, dtype=torch.int32)
        if mode == "pad50":
            active = max(1, t // 2)
            pad_row = torch.tensor(
                [((li * 31 + c * 17) % world) * n + ((li * 97 + c * 131) % 64) for c in range(ept)],
                dtype=torch.int32,
            )
            idx[active:, :] = pad_row.unsqueeze(0)
        elif mode == "holes":
            mask = torch.rand((t, ept), generator=g) < 0.25
            idx[mask] = -1
        layers.append(idx)
    return torch.stack(layers, dim=0).contiguous()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--vec-cores", type=int, required=True, help="Explicit DEEPEP_ENGRAM_NUM_VEC_CORES value (0=device)"
    )
    ap.add_argument("--skip-perf", action="store_true")
    args = ap.parse_args()

    os.environ["DEEPEP_ENGRAM_NUM_VEC_CORES"] = str(args.vec_cores)

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    group = dist.group.WORLD
    args.out.mkdir(parents=True, exist_ok=True)

    from deep_ep.buffers._ubmem import get_device_info

    hw_vec_cores = int(get_device_info(local_rank).vec_cores)
    eff_cores = hw_vec_cores if args.vec_cores == 0 else args.vec_cores
    if rank == 0:
        print(f"[SKU-CORES] world={world} hw_aiv={hw_vec_cores} testing vec_cores={eff_cores}", flush=True)

    epl = [65536, 65557]
    hidden = 256
    ept = 24
    max_t = 4096

    cfgs = [
        ("fp8_col", torch.float8_e4m3fn, 4, True),
        ("fp8_row", torch.float8_e4m3fn, 4, False),
        ("bf16", torch.bfloat16, 0, False),
    ]
    shapes = [
        ("B1_T6", 6, "uniform"),
        ("B22_T132_holes", 132, "holes"),
        ("B64_T384", 384, "uniform"),
        ("B64_T384_pad50", 384, "pad50"),
        ("Pre_4K", 4096, "uniform"),
    ]

    l2_flush = None if args.skip_perf else torch.empty((256 * 1024 * 1024 // 4,), dtype=torch.int32, device="npu")
    rows = []
    acc_failures = 0

    for cfg_name, dtype, sf_packs, col_sf in cfgs:
        use_fp8 = sf_packs > 0
        eb = torch.empty((), dtype=dtype).element_size()
        buf = _make_buf(group, epl, hidden, max_t, ept, dtype, sf_packs)
        try:
            buf.set_config(epl, hidden, max_t, ept, dtype=dtype, num_sf_packs=sf_packs)
            gst_cpu = []
            local_st_npu = []
            sfs_cpu = [] if use_fp8 else None
            sfs_npu = [] if use_fp8 else None
            for li, n in enumerate(epl):
                g = torch.Generator(device="cpu").manual_seed(202600 + li * 101 + sf_packs)
                g_u8 = torch.randint(1, 254, (world * n, hidden * eb), generator=g, dtype=torch.uint8)
                gst_cpu.append(g_u8)
                local_st_npu.append(g_u8[rank * n : (rank + 1) * n].contiguous().to("npu").view(dtype))
                if use_fp8 and sfs_cpu is not None and sfs_npu is not None:
                    sf_g = torch.randint(-30000, 30000, (world * n, sf_packs), generator=g, dtype=torch.int16)
                    sfs_cpu.append(sf_g)
                    sfs_npu.append(sf_g.to("npu"))

            buf.write(local_st_npu, sfs=sfs_npu)
            del local_st_npu, sfs_npu
            torch.npu.synchronize()
            dist.barrier(group)

            for stag, t, imode in shapes:
                idx_cpu = _gen_indices(epl, t, ept, world, rank, imode, seed=3100 + t)
                idx_npu = idx_cpu.to("npu")

                # 0-ULP bitwise accuracy check across all ranks
                hs = buf.fetch(idx_npu, 0, col_sf)
                outs = [h() for h in hs]
                torch.npu.synchronize()
                rank_ok = True
                for li, lo in enumerate(outs):
                    d_out = (lo[0] if use_fp8 else lo).contiguous().cpu().view(torch.uint8).reshape(t, ept, hidden * eb)
                    vm = idx_cpu[li] >= 0
                    sidx = idx_cpu[li].clamp_min(0).to(torch.long)
                    if not torch.equal(d_out[vm], gst_cpu[li][sidx][vm]):
                        rank_ok = False
                    if use_fp8 and sfs_cpu is not None:
                        sf_t = lo[1]
                        exp_stride = (1, t) if col_sf else (ept * sf_packs, 1)
                        if t > 1 and tuple(sf_t.stride()) != exp_stride:
                            rank_ok = False
                        sf_out = sf_t.contiguous().cpu().reshape(t, ept, sf_packs)
                        if not torch.equal(sf_out[vm], sfs_cpu[li][sidx][vm]):
                            rank_ok = False

                gathered_ok = [None] * world
                dist.all_gather_object(gathered_ok, rank_ok, group=group)
                all_ok = all(gathered_ok)
                if not all_ok:
                    acc_failures += 1

                rec = {
                    "world": world,
                    "hw_aiv": hw_vec_cores,
                    "vec_cores": eff_cores,
                    "cfg": cfg_name,
                    "shape": stag,
                    "T": t,
                    "mode": imode,
                    "acc_0ulp_pass": all_ok,
                }

                if not args.skip_perf and imode != "holes" and l2_flush is not None:
                    rot = [
                        _gen_indices(epl, t, ept, world, rank, imode, seed=4100 + t + ri * 1009).to("npu")
                        for ri in range(25)
                    ]

                    def _op(step_i: int = 0):
                        hs_ = buf.fetch(rot[step_i % 25], 0, col_sf)
                        for h_ in hs_:
                            h_()

                    for wi in range(5):
                        _op(wi)
                    torch.npu.synchronize()
                    dist.barrier(group)

                    pdir_h = args.out / f"_prof_sku_{eff_cores}" / f"{cfg_name}_{stag}_hot" / f"rank_{rank}"
                    shutil.rmtree(pdir_h, ignore_errors=True)
                    hdurs, _ = run_hot_profiled_5_20(_op, pdir_h, group)
                    shutil.rmtree(pdir_h, ignore_errors=True)

                    pdir_c = args.out / f"_prof_sku_{eff_cores}" / f"{cfg_name}_{stag}_cold" / f"rank_{rank}"
                    shutil.rmtree(pdir_c, ignore_errors=True)
                    cdurs = run_cold_profiled(_op, l2_flush, pdir_c, group, rank, iters=12)
                    shutil.rmtree(pdir_c, ignore_errors=True)
                    del rot

                    gh = [None] * world
                    gc_ = [None] * world
                    dist.all_gather_object(gh, hdurs, group=group)
                    dist.all_gather_object(gc_, cdurs, group=group)
                    if rank == 0:
                        h_rmax = sorted(max(v) for v in zip(*gh))
                        c_rmax = sorted(max(v) for v in zip(*gc_))
                        rec["hot_p50_us"] = round(h_rmax[len(h_rmax) // 2], 2)
                        rec["cold_p50_us"] = round(c_rmax[len(c_rmax) // 2], 2)
                        data_bytes = len(epl) * t * ept * hidden * eb
                        rec["cold_gbps"] = round((data_bytes / 1e9) / (rec["cold_p50_us"] / 1e6), 2)

                if rank == 0:
                    rows.append(rec)
                    perf_txt = (
                        f"hot_p50={rec['hot_p50_us']:7.2f}us cold_p50={rec['cold_p50_us']:7.2f}us ({rec['cold_gbps']:6.2f}GB/s)"
                        if "cold_p50_us" in rec
                        else "perf=skipped"
                    )
                    print(
                        f"[SKU aiv={eff_cores:2d}] {cfg_name:7s} {stag:15s} | 0-ULP={'PASS' if all_ok else 'FAIL'} | {perf_txt}",
                        flush=True,
                    )
                dist.barrier(group)
        finally:
            buf.destroy()
            torch.npu.synchronize()
            torch.npu.empty_cache()

    if rank == 0:
        out_json = args.out / f"sku_cores_{world}p_aiv{eff_cores}.json"
        out_json.write_text(
            json.dumps({"world": world, "hw_aiv": hw_vec_cores, "vec_cores": eff_cores, "rows": rows}, indent=2),
            encoding="utf-8",
        )
        out_csv = args.out / f"sku_cores_{world}p_aiv{eff_cores}.csv"
        fieldnames = sorted({k for r in rows for k in r})
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
        print(
            f"=== SKU-CORES (world={world}, aiv={eff_cores}) COMPLETE: "
            f"{len(rows) - acc_failures}/{len(rows)} 0-ULP PASS -> {out_csv} ===",
            flush=True,
        )

    dist.barrier(group)
    dist.destroy_process_group()
    if acc_failures > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
