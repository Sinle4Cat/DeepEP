#!/usr/bin/env python3
"""4P/multi-card streaming Dual-Benchmark worker for 2100-case ATK Precision Generalization (`ACCU_GEN`).

Runs in isolated `n` (Official 1.1.0) or `o` (Ours 698431e) mode under `torchrun`.
For EVERY case and EVERY rank (e.g. 2,100 x 4 = 8,400 rank-cases), executes:
  1) Deterministic `[-5.0, 5.0]` global storage & SF shards across 14 white-box geometries
     using ONE shared EngramBuffer reconfigured via `set_config()` (avoids Official's
     repeated HCommContext teardown bug while also stress-testing dynamic `set_config()`).
  2) Deterministic per-rank `indices` implementing all hole patterns (including odd-start
     runs triggering `ub_sf_out` scratch & negative sentinels) and 4P cross-rank routing
     patterns (`uniform`, `all_local`, `all_remote`, `hotspot_r0`, `boundary_edges`).
  3) Public `buf.fetch(indices, 0, col_major_sf)` on NPU + exact CPU FP64/0-ULP golden check
     + `CvFusedDoubleBenchmarkAccuracyCompare.compute_with_golden` stats + SHA-256 digests
     of all valid data and SF bytes for exact 3-way (`g` + `n` + `o`) comparison.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from comparison.compare_common import CvFusedDoubleBenchmarkAccuracyCompare  # noqa: E402


def _dtype_from_str(s: str) -> torch.dtype:
    return torch.float8_e4m3fn if s == "float8_e4m3fn" else torch.bfloat16


def _parse_case(c: dict[str, Any]) -> dict[str, Any]:
    imap = {it["name"]: it for it in c["inputs"]}
    idx_it = imap["indices"]
    st_it = imap["storages"]
    num_layers, t, ept = idx_it["shape"]
    epl = [int(x) for x in imap["num_entries_per_layer"]["range_values"]]
    return {
        "case_id": int(c["id"]),
        "tag": str(c["tag"]),
        "geom_tag": str(c["geom_tag"]),
        "config_key": str(c["config_key"]),
        "branches": list(c.get("branches", [])),
        "seed": int(c["default_seed"]),
        "world_size": int(c["world_size"]),
        "num_layers": int(num_layers),
        "num_tokens": int(t),
        "entries_per_token": int(ept),
        "entries_per_layer": epl,
        "hidden": int(imap["hidden"]["range_values"]),
        "num_max_tokens": int(imap["num_max_tokens"]["range_values"]),
        "num_sf_packs": int(imap["num_sf_packs"]["range_values"]),
        "col_major_sf": bool(imap["use_tma_aligned_col_major_sf"]["range_values"]),
        "dtype_str": str(st_it["dtype"]),
        "dtype": _dtype_from_str(str(st_it["dtype"])),
        "hole_mode": str(idx_it.get("hole_mode", "none")),
        "access_pattern": str(idx_it.get("access_pattern", "uniform")),
    }


def _geom_group_key(p: dict[str, Any]) -> tuple:
    return (
        p["dtype_str"],
        tuple(p["entries_per_layer"]),
        p["hidden"],
        p["num_max_tokens"],
        p["entries_per_token"],
        p["num_sf_packs"],
    )


def _gen_global_pool_cpu(
    epl: list[int],
    hidden: int,
    dtype: torch.dtype,
    num_sf_packs: int,
    world: int,
    pool_seed: int,
) -> tuple[list[torch.Tensor], list[torch.Tensor] | None]:
    """Deterministic `[-5.0, 5.0]` global storage [W*N_l, H] and SF [W*N_l, K_sf] on CPU."""
    use_fp8 = num_sf_packs > 0
    g_storages: list[torch.Tensor] = []
    g_sfs: list[torch.Tensor] | None = [] if use_fp8 else None
    for li, n in enumerate(epl):
        g = torch.Generator(device="cpu").manual_seed(pool_seed + li * 1009)
        vals = torch.empty((world * n, hidden), dtype=torch.float32).uniform_(-5.0, 5.0, generator=g)
        st = vals.to(dtype).contiguous()
        g_storages.append(st)
        if use_fp8 and g_sfs is not None:
            sf = torch.randint(-30000, 30000, (world * n, num_sf_packs), generator=g, dtype=torch.int16).contiguous()
            g_sfs.append(sf)
    return g_storages, g_sfs


def _gen_indices_cpu(p: dict[str, Any], rank: int) -> torch.Tensor:
    """Deterministic [L, T, E] int32 indices with explicit hole & cross-rank routing patterns."""
    num_layers = p["num_layers"]
    t = p["num_tokens"]
    ept = p["entries_per_token"]
    world = p["world_size"]
    epl = p["entries_per_layer"]
    hole_mode = p["hole_mode"]
    access_pat = p["access_pattern"]

    if t == 0:
        return torch.empty((num_layers, 0, ept), dtype=torch.int32)

    g = torch.Generator(device="cpu").manual_seed(p["seed"] * 37 + rank * 7919)
    layers: list[torch.Tensor] = []
    for li, n in enumerate(epl):
        total = world * n
        if access_pat == "all_local":
            base = rank * n
            idx = torch.randint(base, base + n, (t, ept), generator=g, dtype=torch.int32)
        elif access_pat == "all_remote" and world > 1:
            peer_offset = torch.randint(1, world, (t, ept), generator=g, dtype=torch.int32)
            dst_rank = (rank + peer_offset) % world
            entry = torch.randint(0, n, (t, ept), generator=g, dtype=torch.int32)
            idx = dst_rank * n + entry
        elif access_pat == "hotspot_r0":
            hot_k = min(8, n)
            idx = torch.randint(0, hot_k, (t, ept), generator=g, dtype=torch.int32)
        elif access_pat == "boundary_edges":
            edges = []
            for r_i in range(world):
                edges.extend([r_i * n, r_i * n + 1 if n > 1 else r_i * n, (r_i + 1) * n - 1])
            edge_tbl = torch.tensor(edges, dtype=torch.int32)
            pick = torch.randint(0, len(edges), (t, ept), generator=g, dtype=torch.int64)
            idx = edge_tbl[pick]
        else:  # uniform across all ranks
            idx = torch.randint(0, total, (t, ept), generator=g, dtype=torch.int32)

        # Apply hole pattern
        if hole_mode == "all_holes":
            idx.fill_(-1)
        elif hole_mode == "alt_holes":
            # Checkerboard alternating holes across token & ept axes
            tt = torch.arange(t, dtype=torch.int32).unsqueeze(1)
            ee = torch.arange(ept, dtype=torch.int32).unsqueeze(0)
            idx[(tt + ee) % 2 == 0] = -1
        elif hole_mode == "h50_odd_run":
            # Force disjoint valid runs starting at odd token indices (run_start & 15 != 0 -> ub_sf_out scratch!)
            tt = torch.arange(t, dtype=torch.int32)
            hole_rows = (tt % 4 == 0) | (tt % 4 == 3)
            idx[hole_rows, :] = -1
            if t >= 3:
                idx[0, :] = -1  # guarantees first valid token starts at t=1 (odd!)
        elif hole_mode == "h35_neg_sentinels":
            mask = torch.rand((t, ept), generator=g) < 0.35
            sentinels = torch.tensor([-1, -2, -7, -999, -2147483648], dtype=torch.int32)
            s_pick = sentinels[torch.randint(0, len(sentinels), (t, ept), generator=g)]
            idx = torch.where(mask, s_pick, idx)
        elif hole_mode == "h05":
            idx[torch.rand((t, ept), generator=g) < 0.05] = -1
        elif hole_mode == "h15":
            idx[torch.rand((t, ept), generator=g) < 0.15] = -1
        elif hole_mode == "h90_sparse":
            idx[torch.rand((t, ept), generator=g) < 0.90] = -1

        layers.append(idx)
    return torch.stack(layers, dim=0).contiguous()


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


def _eval_tensor_vs_golden(
    actual_valid: torch.Tensor,
    golden_valid: torch.Tensor,
) -> tuple[bool, str, list[float], float]:
    """Compute exact 0-ULP match, SHA-256 of valid bytes, CvFusedDouble stats, and cosine."""
    act_u8 = actual_valid.contiguous().view(torch.uint8)
    gld_u8 = golden_valid.contiguous().view(torch.uint8)
    exact = bool(torch.equal(act_u8, gld_u8))
    u8 = act_u8.contiguous().reshape(-1)
    raw = ctypes.string_at(u8.data_ptr(), u8.numel()) if u8.numel() > 0 else b""
    digest = hashlib.sha256(raw).hexdigest()

    if actual_valid.numel() == 0:
        return exact, digest, [0.0, 0.0, 0.0, 0.0, 0], 1.0

    # Fast exact-match shortcut mathematically identical to CvFusedDouble when actual == golden:
    # Still run real CvFusedDouble on BF16/FP32 casting to verify FP64 golden comparison faithfully.
    if actual_valid.dtype in (torch.float16, torch.bfloat16, torch.float32):
        act_num = actual_valid.reshape(-1)
    else:
        act_num = actual_valid.to(torch.float32).reshape(-1)
    gld_f64 = golden_valid.to(torch.float64).reshape(-1)

    if exact:
        # Mathematically exact: actual == golden bit-for-bit -> actual.to(f64) - golden.to(f64) == 0.0
        cv_stats = [0.0, 0.0, 0.0, 0.0, 0]
        cos_val = 1.0
    else:
        cmp = CvFusedDoubleBenchmarkAccuracyCompare()
        cv_stats = cmp.compute_with_golden(act_num, gld_f64)
        fa = act_num.to(torch.float32)
        fb = gld_f64.to(torch.float32)
        if fa.norm().item() == 0.0 and fb.norm().item() == 0.0:
            cos_val = 1.0
        else:
            cos_val = float(F.cosine_similarity(fa.unsqueeze(0), fb.unsqueeze(0)).item())
    return exact, digest, cv_stats, cos_val


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-f", "--json_path", type=Path, required=True)
    ap.add_argument("-m", "--mode", choices=["n", "o"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import deep_ep
    from deep_ep import EngramBuffer

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    group = dist.group.WORLD
    t0 = time.time()

    cases_raw = json.loads(args.json_path.read_text(encoding="utf-8"))
    if rank == 0:
        print(
            f"[ACCU_GEN:{args.mode}] deep_ep={deep_ep.__file__} world={world} cases={len(cases_raw)}",
            flush=True,
        )

    grouped: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for c in cases_raw:
        p = _parse_case(c)
        if p["world_size"] != world:
            raise ValueError(f"Case {p['case_id']} world_size={p['world_size']} != active world={world}")
        grouped[_geom_group_key(p)].append(p)

    # Compute max buffer hint across all 28 (dtype, geometry) groups and allocate ONE shared EngramBuffer
    max_gpu, max_rdma, max_l, max_t_all, max_e = 0, 0, 0, 0, 0
    for gkey, gcases in grouped.items():
        p0 = gcases[0]
        gb, rb = EngramBuffer.get_storage_size_hint(
            group,
            p0["entries_per_layer"],
            p0["hidden"],
            p0["num_max_tokens"],
            p0["entries_per_token"],
            dtype=p0["dtype"],
            num_sf_packs=p0["num_sf_packs"],
        )
        max_gpu = max(max_gpu, gb)
        max_rdma = max(max_rdma, rb)
        max_l = max(max_l, p0["num_layers"])
        max_t_all = max(max_t_all, p0["num_max_tokens"])
        max_e = max(max_e, p0["entries_per_token"])

    args.out.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.out / f"accu_gen_{args.mode}_rank_{rank}.jsonl"

    buf = _make_buffer(group, max_gpu, max_rdma, max_l, max_t_all, max_e)
    done_cases = 0
    failed_cases = 0
    try:
        with out_jsonl.open("w", encoding="utf-8") as fout:
            for g_idx, (gkey, gcases) in enumerate(grouped.items()):
                p0 = gcases[0]
                epl = p0["entries_per_layer"]
                hidden = p0["hidden"]
                max_t = p0["num_max_tokens"]
                ept = p0["entries_per_token"]
                dtype = p0["dtype"]
                sf_packs = p0["num_sf_packs"]
                use_fp8 = sf_packs > 0
                eb = torch.empty((), dtype=dtype).element_size()

                pool_seed = int(hashlib.sha256(repr(gkey).encode("utf-8")).hexdigest()[:8], 16)
                g_storages_cpu, g_sfs_cpu = _gen_global_pool_cpu(epl, hidden, dtype, sf_packs, world, pool_seed)

                local_st_npu = [
                    st[rank * n : (rank + 1) * n].contiguous().to("npu", non_blocking=False)
                    for st, n in zip(g_storages_cpu, epl)
                ]
                sfs_npu = [sf.to("npu", non_blocking=False) for sf in g_sfs_cpu] if (use_fp8 and g_sfs_cpu) else None

                buf.set_config(epl, hidden, max_t, ept, dtype=dtype, num_sf_packs=sf_packs)
                buf.write(local_st_npu, sfs=sfs_npu)
                del local_st_npu, sfs_npu
                torch.npu.synchronize()
                dist.barrier(group)

                # Pre-view global storage as uint8 for fast CPU golden indexing
                g_st_u8 = [st.view(torch.uint8) for st in g_storages_cpu]

                for p in gcases:
                    t = p["num_tokens"]
                    col_sf = p["col_major_sf"]
                    idx_cpu = _gen_indices_cpu(p, rank)
                    idx_npu = idx_cpu.to("npu", non_blocking=False)

                    hs = buf.fetch(idx_npu, 0, col_sf)
                    outs = [h() for h in hs]
                    torch.npu.synchronize()

                    exact_all = True
                    sf_stride_ok = True
                    data_digests: list[str] = []
                    sf_digests: list[str] = []
                    max_re_l, avg_re_l, rmse_l, cnt_l, cos_l = 0.0, 0.0, 0.0, 0, 1.0
                    errs: list[str] = []

                    for li in range(p["num_layers"]):
                        layer_out = outs[li]
                        if use_fp8:
                            d_t, sf_t = layer_out
                            sf_stride = tuple(sf_t.stride())
                            if t > 1:
                                exp_stride = (1, t) if col_sf else (ept * sf_packs, 1)
                                if sf_stride != exp_stride:
                                    sf_stride_ok = False
                                    errs.append(f"L{li} sf_stride {sf_stride}!={exp_stride}")
                            sf_cpu = sf_t.contiguous().cpu()
                        else:
                            d_t = layer_out
                            sf_cpu = None
                        d_cpu = d_t.contiguous().cpu()

                        if t == 0:
                            data_digests.append("empty")
                            if use_fp8:
                                sf_digests.append("empty")
                            continue

                        idx_l = idx_cpu[li].to(torch.int64)
                        vmask = idx_l >= 0
                        if bool(vmask.any().item()):
                            valid_idx = idx_l[vmask]
                            act_d_u8 = d_cpu.view(torch.uint8).reshape(t, ept, hidden * eb)[vmask].contiguous()
                            gld_d_u8 = g_st_u8[li][valid_idx].contiguous()
                            act_d_v = act_d_u8.view(dtype)
                            gld_d_v = gld_d_u8.view(dtype)
                            ex_d, dig_d, cv_d, cos_d = _eval_tensor_vs_golden(act_d_v, gld_d_v)
                            data_digests.append(dig_d)
                            if not ex_d:
                                exact_all = False
                                errs.append(f"L{li} data!=golden 0-ULP")
                            max_re_l = max(max_re_l, cv_d[0])
                            avg_re_l = max(avg_re_l, cv_d[1])
                            rmse_l = max(rmse_l, cv_d[2])
                            cnt_l += int(cv_d[4])
                            cos_l = min(cos_l, cos_d)

                            if use_fp8 and sf_cpu is not None and g_sfs_cpu is not None:
                                act_sf_v = sf_cpu.reshape(t, ept, sf_packs)[vmask].contiguous()
                                gld_sf_v = g_sfs_cpu[li][valid_idx].contiguous()
                                ex_sf, dig_sf, cv_sf, _ = _eval_tensor_vs_golden(act_sf_v, gld_sf_v)
                                sf_digests.append(dig_sf)
                                if not ex_sf:
                                    exact_all = False
                                    errs.append(f"L{li} sf!=golden 0-ULP")
                                max_re_l = max(max_re_l, cv_sf[0])
                                avg_re_l = max(avg_re_l, cv_sf[1])
                                rmse_l = max(rmse_l, cv_sf[2])
                                cnt_l += int(cv_sf[4])
                        else:
                            data_digests.append("all_holes")
                            if use_fp8:
                                sf_digests.append("all_holes")

                    rec = {
                        "case_id": p["case_id"],
                        "rank": rank,
                        "mode": args.mode,
                        "exact_vs_golden": exact_all,
                        "sf_stride_ok": sf_stride_ok,
                        "data_sha256": data_digests,
                        "sf_sha256": sf_digests,
                        "max_re": max_re_l,
                        "avg_re": avg_re_l,
                        "rmse": rmse_l,
                        "small_cnt": cnt_l,
                        "cos_vs_golden": round(cos_l, 6),
                        "errors": errs,
                    }
                    fout.write(json.dumps(rec) + "\n")
                    done_cases += 1
                    if not (exact_all and sf_stride_ok):
                        failed_cases += 1

                if rank == 0:
                    print(
                        f"[ACCU_GEN:{args.mode}] group {g_idx + 1:2d}/{len(grouped)} "
                        f"({p0['dtype_str']:13s} {p0['geom_tag']:23s}) | "
                        f"done={done_cases}/{len(cases_raw)} fail={failed_cases} elapsed={time.time() - t0:.1f}s",
                        flush=True,
                    )
                dist.barrier(group)
    finally:
        buf.destroy()
        torch.npu.synchronize()
        torch.npu.empty_cache()

    dist.barrier(group)
    if rank == 0:
        print(
            f"[ACCU_GEN:{args.mode}] ALL COMPLETE: done={done_cases}/{len(cases_raw)} "
            f"rank0_fail={failed_cases} total_time={time.time() - t0:.1f}s",
            flush=True,
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
