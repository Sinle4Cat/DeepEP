#!/usr/bin/env python3
"""Multi-card distributed NPU worker for mode `n` (Official 1.1.0) and mode `o` (Ours 698431e).

Launched via `torchrun --standalone --nproc_per_node=<W>` so Official and Ours run in
strictly isolated processes / PYTHONPATHs, sharing bit-for-bit identical inputs and
saving per-rank outputs into:
  - mode n: <out>/npu_benchmark/dist_npu_bm/<json>/<case_id>/rank_<r>/output_0.pt
  - mode o: <out>/engram_fetch/<json>/<case_id>/rank_<r>/output_0.pt
Also supports optional `--prof` (5+20 Hot-L2), `--cold_prof` (256MiB Cold-L2), and `--memo`.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import os
import shutil
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.performance_profiling import get_acl_used_bytes, run_cold_profiled, run_hot_profiled_5_20  # noqa: E402
from generation.embedding_pool import (  # noqa: E402
    buffer_group_key,
    generate_rank_indices_cpu,
    generate_rank_shard_cpu,
    parse_case_params,
    pool_seed_for_key,
)


def _tensor_md5(t: torch.Tensor) -> str:
    u8 = t.contiguous().view(torch.uint8).reshape(-1)
    raw = ctypes.string_at(u8.data_ptr(), u8.numel()) if u8.numel() > 0 else b""
    return hashlib.md5(raw).hexdigest()


def _make_buffer(
    group, num_gpu_bytes: int, num_rdma_storage_bytes: int, num_layers: int, num_max_tokens: int, ept: int
):
    from deep_ep import EngramBuffer

    num_qps, qp_depth, restrict_rd_atomic = EngramBuffer.get_theoretical_config(group, num_layers, num_max_tokens, ept)
    try:
        return EngramBuffer(
            group,
            num_gpu_bytes=num_gpu_bytes,
            num_rdma_storage_bytes=num_rdma_storage_bytes,
            use_cpu_rdma_storage=False,
            num_allocated_qps=num_qps,
            qp_depth=qp_depth,
            restrict_rd_atomic=restrict_rd_atomic,
            explicitly_destroy=True,
            use_huge1g_page=True,
        )
    except Exception:
        return EngramBuffer(
            group,
            num_gpu_bytes=num_gpu_bytes,
            num_rdma_storage_bytes=num_rdma_storage_bytes,
            use_cpu_rdma_storage=False,
            num_allocated_qps=num_qps,
            qp_depth=qp_depth,
            restrict_rd_atomic=restrict_rd_atomic,
            explicitly_destroy=True,
            use_huge1g_page=False,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-f", "--json_path", type=Path, required=True)
    ap.add_argument("-m", "--mode", choices=["n", "o"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ids", type=str, default=None)
    ap.add_argument("--prof", action="store_true", help="Collect 5+20 Hot-L2 Level1 PipeUtilization")
    ap.add_argument("--cold_prof", action="store_true", help="Collect 256MiB Cold-L2 Level0 pure kernel")
    ap.add_argument("--memo", action="store_true", help="Collect aclrtGetMemInfo + PTA peak HBM")
    ap.add_argument("--skip_save_output", action="store_true", help="Skip saving output_0.pt (perf-only runs)")
    args = ap.parse_args()

    import deep_ep
    from deep_ep import EngramBuffer

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    group = dist.group.WORLD

    if rank == 0:
        print(
            f"[NPU:{args.mode}] deep_ep={deep_ep.__file__} world={world} json={args.json_path.name}",
            flush=True,
        )

    cases = json.loads(args.json_path.read_text(encoding="utf-8"))
    if args.ids:
        id_set = {int(x) for x in args.ids.split(",") if x.strip()}
        cases = [c for c in cases if int(c["id"]) in id_set]
    json_name = args.json_path.stem

    out_sub = Path("npu_benchmark") / "dist_npu_bm" if args.mode == "n" else Path("engram_fetch")
    prof_mode_name = "benchmark" if args.mode == "n" else "engram_fetch"

    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for c in cases:
        p = parse_case_params(c)
        if p["world_size"] != world:
            raise ValueError(f"Case {p['case_id']} world_size={p['world_size']} != active world={world}")
        grouped[buffer_group_key(p)].append(c)

    l2_flush = torch.empty((256 * 1024 * 1024 // 4,), dtype=torch.int32, device="npu") if args.cold_prof else None
    perf_records = []
    memo_records = []

    # Precompute per-group storage hints. For non-MEMO suites with multiple geometries,
    # allocate ONE shared EngramBuffer sized to the max hint and reconfigure via set_config(),
    # avoiding Official DeepEP 1.1.0's repeated HCommContext ctor/dtor exhaustion bug.
    group_hints: dict[tuple, tuple[int, int]] = {}
    for gkey, gcases in grouped.items():
        p0 = parse_case_params(gcases[0])
        group_hints[gkey] = EngramBuffer.get_storage_size_hint(
            group,
            p0["entries_per_layer"],
            p0["hidden"],
            p0["num_max_tokens"],
            p0["entries_per_token"],
            dtype=p0["dtype"],
            num_sf_packs=p0["num_sf_packs"],
        )

    shared_buf = None
    if not args.memo and len(grouped) > 1:
        max_gpu = max(v[0] for v in group_hints.values())
        max_rdma = max(v[1] for v in group_hints.values())
        max_layers = max(parse_case_params(gc[0])["num_layers"] for gc in grouped.values())
        max_toks = max(parse_case_params(gc[0])["num_max_tokens"] for gc in grouped.values())
        max_ept = max(parse_case_params(gc[0])["entries_per_token"] for gc in grouped.values())
        shared_buf = _make_buffer(group, max_gpu, max_rdma, max_layers, max_toks, max_ept)

    try:
        for gkey, gcases in grouped.items():
            p0 = parse_case_params(gcases[0])
            use_fp8 = p0["num_sf_packs"] > 0
            epl = p0["entries_per_layer"]
            hidden = p0["hidden"]
            max_t = p0["num_max_tokens"]
            ept = p0["entries_per_token"]
            dtype = p0["dtype"]
            pseed = pool_seed_for_key(gkey)
            num_gpu_bytes, num_rdma_storage_bytes = group_hints[gkey]

            if args.memo:
                gc.collect()
                torch.npu.synchronize()
                torch.npu.empty_cache()
                torch.npu.reset_peak_memory_stats()
                dist.barrier(group)
                acl_pre = get_acl_used_bytes()
                pta_pre = int(torch.npu.memory_allocated())

            buf = (
                shared_buf
                if shared_buf is not None
                else _make_buffer(group, num_gpu_bytes, num_rdma_storage_bytes, len(epl), max_t, ept)
            )
            try:
                buf.set_config(epl, hidden, max_t, ept, dtype=dtype, num_sf_packs=p0["num_sf_packs"])
                if args.memo:
                    torch.npu.synchronize()
                    acl_after = get_acl_used_bytes()
                    pta_after = int(torch.npu.memory_allocated())
                    if rank == 0:
                        rec = {
                            "mode": args.mode,
                            "tag": p0["tag"],
                            "dtype": p0["dtype_str"],
                            "hint_total_mib": round((num_gpu_bytes + num_rdma_storage_bytes) / 1048576.0, 2),
                            "acl_buf_delta_mib": round((acl_after - acl_pre) / 1048576.0, 2),
                            "torch_pta_delta_mib": round((pta_after - pta_pre) / 1048576.0, 2),
                        }
                        memo_records.append(rec)
                        print(
                            f"[MEMO:{args.mode}] {p0['tag']} hint={rec['hint_total_mib']:.1f}MiB "
                            f"acl_delta={rec['acl_buf_delta_mib']:.1f}MiB pta={rec['torch_pta_delta_mib']:.1f}MiB",
                            flush=True,
                        )

                local_st_cpu, local_sf_cpu = generate_rank_shard_cpu(p0, rank, pool_key_seed=pseed)
                local_st_npu = [x.to("npu", non_blocking=False) for x in local_st_cpu]
                sfs_npu = None
                if use_fp8 and local_sf_cpu is not None:
                    sfs_npu = []
                    for li, sf_local in enumerate(local_sf_cpu):
                        sf_l_npu = sf_local.to("npu", non_blocking=False)
                        sf_global = torch.empty((world * epl[li], p0["num_sf_packs"]), dtype=torch.int16, device="npu")
                        dist.all_gather_into_tensor(sf_global, sf_l_npu, group=group)
                        sfs_npu.append(sf_global)
                buf.write(local_st_npu, sfs=sfs_npu)
                del local_st_cpu, local_sf_cpu, local_st_npu, sfs_npu
                torch.npu.synchronize()
                dist.barrier(group)

                for c in gcases:
                    p = parse_case_params(c)
                    cid = p["case_id"]
                    t = p["num_tokens"]
                    col_sf = p["col_major_sf"]

                    in_path = args.out / "input" / json_name / str(cid) / f"rank_{rank}" / "input.bin"
                    if in_path.is_file():
                        indices_cpu = torch.load(in_path, map_location="cpu", weights_only=False)["indices"]
                    else:
                        indices_cpu = generate_rank_indices_cpu(p, rank)
                    indices_npu = indices_cpu.to("npu", non_blocking=False)

                    if not args.skip_save_output:
                        for _ in range(2):
                            hs = buf.fetch(indices_npu, 0, col_sf)
                            outs = [h() for h in hs]
                        torch.npu.synchronize()

                        data_cpu = []
                        sf_cpu = [] if use_fp8 else None
                        sf_strides = [] if use_fp8 else None
                        md5s = []
                        for layer_out in outs:
                            if use_fp8:
                                d_t, sf_t = layer_out
                                sf_strides.append(list(sf_t.stride()))
                                sf_cpu.append(sf_t.contiguous().cpu())
                            else:
                                d_t = layer_out
                            d_c = d_t.contiguous().cpu()
                            data_cpu.append(d_c)
                            md5s.append(_tensor_md5(d_c))

                        o_dir = args.out / out_sub / json_name / str(cid) / f"rank_{rank}"
                        o_dir.mkdir(parents=True, exist_ok=True)
                        torch.save(
                            {
                                "data": data_cpu,
                                "sf": sf_cpu,
                                "sf_strides": sf_strides,
                                "md5": md5s,
                            },
                            o_dir / "output_0.pt",
                        )
                        if rank == 0:
                            print(f"[NPU:{args.mode}] {json_name} case {cid:3d} ({p['tag']}) saved OK", flush=True)

                    if (args.prof or args.cold_prof) and t > 0:
                        data_bytes = len(epl) * t * ept * hidden * dtype.itemsize

                        # Pre-generate 25 distinct random indices tensors (real Decode/Prefill
                        # rotating tokens per step, preventing artificial L2 cache hits from
                        # replaying identical indices).
                        num_rot = 25
                        rot_indices: list[torch.Tensor] = []
                        for ri in range(num_rot):
                            p_rot = dict(p)
                            p_rot["seed"] = p["seed"] + ri * 10007
                            rot_indices.append(generate_rank_indices_cpu(p_rot, rank).to("npu", non_blocking=False))

                        def _op(step_i: int = 0):
                            hs_ = buf.fetch(rot_indices[step_i % num_rot], 0, col_sf)
                            for h_ in hs_:
                                h_()

                        for wi in range(5):
                            _op(wi)
                        torch.npu.synchronize()
                        dist.barrier(group)

                        rec = {
                            "mode": args.mode,
                            "case_id": cid,
                            "tag": p["tag"],
                            "dtype": p["dtype_str"],
                            "col_major_sf": col_sf,
                            "T": t,
                            "data_bytes": data_bytes,
                            "rotating_indices": num_rot,
                        }

                        if args.prof:
                            pdir = args.out / "Saved_Profiling" / prof_mode_name / json_name / str(cid) / f"rank_{rank}"
                            shutil.rmtree(pdir, ignore_errors=True)
                            durs, pipes = run_hot_profiled_5_20(_op, pdir, group)
                            shutil.rmtree(pdir, ignore_errors=True)
                            gathered = [None] * world
                            dist.all_gather_object(gathered, (durs, pipes), group=group)
                            if rank == 0:
                                per_rank_means = [statistics.mean(g[0]) for g in gathered]
                                per_rank_stds = [statistics.stdev(g[0]) if len(g[0]) > 1 else 0.0 for g in gathered]
                                round_max = [max(vals) for vals in zip(*[g[0] for g in gathered])]
                                round_max_s = sorted(round_max)
                                rm_mean = statistics.mean(round_max)
                                p50 = round_max_s[len(round_max_s) // 2]
                                mte2 = statistics.mean([g[1].get("aiv_mte2_ratio", 0.0) for g in gathered])
                                mte3 = statistics.mean([g[1].get("aiv_mte3_ratio", 0.0) for g in gathered])
                                scl = statistics.mean([g[1].get("aiv_scalar_ratio", 0.0) for g in gathered])
                                rec.update(
                                    {
                                        "hot_rank_max_mean_us": round(rm_mean, 2),
                                        "hot_p50_us": round(p50, 2),
                                        "hot_per_rank_mean_us": [round(x, 2) for x in per_rank_means],
                                        "hot_per_rank_std_us": [round(x, 2) for x in per_rank_stds],
                                        "hot_spread_us": round(max(per_rank_means) - min(per_rank_means), 2),
                                        "hot_gbps": round((data_bytes / 1e9) / (rm_mean / 1e6), 2),
                                        "hot_mte2": round(mte2, 4),
                                        "hot_mte3": round(mte3, 4),
                                        "hot_scalar": round(scl, 4),
                                    }
                                )

                        if args.cold_prof and l2_flush is not None:
                            cdir = (
                                args.out
                                / "Saved_Profiling"
                                / f"{prof_mode_name}_cold"
                                / json_name
                                / str(cid)
                                / f"rank_{rank}"
                            )
                            shutil.rmtree(cdir, ignore_errors=True)
                            cdurs = run_cold_profiled(_op, l2_flush, cdir, group, rank, iters=15)
                            shutil.rmtree(cdir, ignore_errors=True)
                            cgathered = [None] * world
                            dist.all_gather_object(cgathered, cdurs, group=group)
                            if rank == 0:
                                c_per_rank_means = [statistics.mean(g) for g in cgathered]
                                c_per_rank_stds = [statistics.stdev(g) if len(g) > 1 else 0.0 for g in cgathered]
                                c_round_max = [max(vals) for vals in zip(*cgathered)]
                                c_round_max_s = sorted(c_round_max)
                                trimmed = c_round_max_s[1:-1] if len(c_round_max_s) >= 5 else c_round_max_s
                                cmean = statistics.mean(trimmed)
                                cmed = c_round_max_s[len(c_round_max_s) // 2]
                                rec.update(
                                    {
                                        "cold_mean_us": round(cmean, 2),
                                        "cold_med_us": round(cmed, 2),
                                        "cold_per_rank_mean_us": [round(x, 2) for x in c_per_rank_means],
                                        "cold_per_rank_std_us": [round(x, 2) for x in c_per_rank_stds],
                                        "cold_spread_us": round(max(c_per_rank_means) - min(c_per_rank_means), 2),
                                        "cold_gbps": round((data_bytes / 1e9) / (cmean / 1e6), 2),
                                        "cold_n": len(c_round_max),
                                    }
                                )
                        del rot_indices

                        if rank == 0:
                            perf_records.append(rec)
                            print(
                                f"[PERF:{args.mode}] cid={cid:2d} {p['tag']:22s} | "
                                f"hot={rec.get('hot_rank_max_mean_us', 0):7.2f}us (p50={rec.get('hot_p50_us', 0):7.2f}us {rec.get('hot_gbps', 0):6.2f}GB/s mte2={rec.get('hot_mte2', 0):.2f}) | "
                                f"cold={rec.get('cold_mean_us', 0):7.2f}us (p50={rec.get('cold_med_us', 0):7.2f}us {rec.get('cold_gbps', 0):6.2f}GB/s)",
                                flush=True,
                            )
                        dist.barrier(group)
            finally:
                if shared_buf is None:
                    buf.destroy()
                    torch.npu.synchronize()
                    torch.npu.empty_cache()
    finally:
        if shared_buf is not None:
            shared_buf.destroy()
            torch.npu.synchronize()
            torch.npu.empty_cache()

    if rank == 0:
        if perf_records:
            (args.out / f"perf_{prof_mode_name}_{json_name}.json").write_text(
                json.dumps(perf_records, indent=2), encoding="utf-8"
            )
        if memo_records:
            (args.out / f"memo_{prof_mode_name}_{json_name}.json").write_text(
                json.dumps(memo_records, indent=2), encoding="utf-8"
            )
    dist.barrier(group)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
