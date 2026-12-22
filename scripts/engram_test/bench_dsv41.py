#!/usr/bin/env python3
"""4P DeepSeek-V4.1 High-Priority Shape Verification & Performance Benchmark.

Tests newly committed Ours (59ba26d, LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV)
vs Official DeepEP-Ascend 1.1.0 across exact production shapes extracted from
linfeng-yuan/vllm-ascend (branch perf/1202_performance-dsv41-stack):
  - L = 2 (engram_layer_ids = [1, 14])
  - H = 256 (engram_head_dim = 256)
  - E = 24 (n_hash_cols = 24 = (max_ngram=4 - 1) * n_heads=8)
  - P0 Primary Mode: fp8_row (float8_e4m3fn, num_sf_packs=4, use_tma_aligned_col_major_sf=False)
                     matching vllm_ascend/models/deepseek_v41/engram/edp_buffer.py:166,177
  - P1 Secondary Mode: bf16 (bfloat16, num_sf_packs=0)
  - P2 Compat Mode: fp8_col (float8_e4m3fn, num_sf_packs=4, use_tma_aligned_col_major_sf=True)
  - Includes:
      1) 0-ULP bitwise accuracy check (valid, pad_id hotspot, 50% negative -1 holes, all -1 holes,
         and exact edp_buffer.py zero-copy SF view [T, (E*H)//64, 2])
      2) Cold-L2 4-rank symmetric Level0 profiler (256 MiB flush + barrier before every iter)
      3) Hot-L2 rotating-indices 4-rank symmetric Level0 profiler (5 warmup + 20 fresh rotating iters)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import statistics
import zlib
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401


def parse_engram_kernel_csv(directory: Path) -> list[tuple[float, float]]:
    rows: list[tuple[float, float]] = []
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
                s, d = float(start_str), float(dur_str)
                if math.isfinite(s) and math.isfinite(d) and d > 0:
                    rows.append((s, d))
    rows.sort(key=lambda x: x[0])
    return rows


def gen_indices(
    num_layers: int,
    t: int,
    ept: int,
    epl: list[int],
    world: int,
    rank: int,
    dmode: str,
    seed: int,
) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed + rank * 7919)
    layers = []
    for l_idx, n in enumerate(epl):
        total = world * n
        if dmode == "dup_0":
            idx = torch.randint(0, total, (t, ept), generator=g, dtype=torch.int32)
        elif dmode == "pad_50":
            # Models vllm-ascend direct_packed=True FULL_DECODE_ONLY graph bucket:
            # first 50% active tokens use uniform hashes; trailing 50% padded dead tokens
            # all hash pad_id=2 to a deterministic per-(layer, col) row (edp_buffer.py:162).
            idx = torch.randint(0, total, (t, ept), generator=g, dtype=torch.int32)
            active = max(1, t // 2)
            pad_row = torch.tensor(
                [((l_idx * 31 + c * 17) % world) * n + ((l_idx * 97 + c * 131) % 64) for c in range(ept)],
                dtype=torch.int32,
            )
            idx[active:, :] = pad_row.unsqueeze(0)
        elif dmode == "zipf_1.1":
            u = torch.rand((t, ept), generator=g, dtype=torch.float64).clamp(1e-9, 1.0 - 1e-9)
            alpha_m1 = 0.1
            denom = 1.0 - (total ** (-alpha_m1))
            k = torch.floor((1.0 - u * denom) ** (-1.0 / alpha_m1)).to(torch.int64).clamp(1, total) - 1
            dst_r = k % world
            dst_l = (k // world).clamp(0, n - 1)
            idx = (dst_r * n + dst_l).to(torch.int32)
        elif dmode == "hole_50":
            idx = torch.randint(0, total, (t, ept), generator=g, dtype=torch.int32)
            mask = torch.rand((t, ept), generator=g) < 0.5
            idx = torch.where(mask, torch.full_like(idx, -1), idx)
        elif dmode == "hole_all":
            idx = torch.full((t, ept), -1, dtype=torch.int32)
        else:
            raise ValueError(dmode)
        layers.append(idx)
    return torch.stack(layers, dim=0).contiguous()


def make_buffer(group, num_gpu_bytes: int, num_rdma_bytes: int, num_layers: int, max_t: int, ept: int):
    from deep_ep import EngramBuffer

    nq, qd, rra = EngramBuffer.get_theoretical_config(group, num_layers, max_t, ept)
    try:
        return EngramBuffer(
            group, num_gpu_bytes, num_rdma_bytes, False, nq, qd, rra, explicitly_destroy=True, use_huge1g_page=True
        )
    except Exception:
        return EngramBuffer(
            group, num_gpu_bytes, num_rdma_bytes, False, nq, qd, rra, explicitly_destroy=True, use_huge1g_page=False
        )


def verify_accuracy(
    buf,
    group,
    world: int,
    rank: int,
    epl: list[int],
    hidden: int,
    ept: int,
    dtype: torch.dtype,
    sf_packs: int,
    col_sf: bool,
    local_st_npu: list[torch.Tensor],
    global_sf_npu: list[torch.Tensor] | None,
) -> list[dict]:
    """0-ULP bitwise accuracy check on NPU across DSv4.1 Decode/Prefill + pad_50 + hole_50 + hole_all."""
    eb = torch.empty((), dtype=dtype).element_size()
    global_u8_npu: list[torch.Tensor] = []
    for l_idx, n in enumerate(epl):
        local_u8 = local_st_npu[l_idx].view(torch.uint8).reshape(n, hidden * eb).contiguous()
        all_u8 = torch.empty((world * n, hidden * eb), dtype=torch.uint8, device="npu")
        dist.all_gather_into_tensor(all_u8, local_u8, group=group)
        global_u8_npu.append(all_u8)

    acc_cases = [
        ("acc_B1_T6_dup0", 6, "dup_0"),
        ("acc_B22_T132_dup0", 132, "dup_0"),
        ("acc_B64_T384_pad50", 384, "pad_50"),
        ("acc_B64_T384_hole50", 384, "hole_50"),
        ("acc_B64_T384_holeall", 384, "hole_all"),
        ("acc_Pre_T5120_zipf", 5120, "zipf_1.1"),
        ("acc_Pre_T16384_dup0", 16384, "dup_0"),
    ]
    results = []

    try:
        for tag, t, dmode in acc_cases:
            idx_cpu = gen_indices(len(epl), t, ept, epl, world, rank, dmode, seed=42000 + t * 13)
            idx_npu = idx_cpu.to("npu")

            if dmode in ("hole_50", "hole_all"):
                seed_idx_cpu = gen_indices(len(epl), t, ept, epl, world, rank, "dup_0", seed=99000 + t)
                hs0 = buf.fetch(seed_idx_cpu.to("npu"), 0, col_sf)
                outs0 = [h() for h in hs0]
                torch.npu.synchronize()
                if sf_packs > 0:
                    prev_out_u8 = [o[0].view(torch.uint8).clone() for o in outs0]
                    prev_sf_i16 = [o[1].clone() for o in outs0]
                    prev_sf_ptrs = [o[1].data_ptr() for o in outs0]
                else:
                    prev_out_u8 = [o.view(torch.uint8).clone() for o in outs0]
                    prev_sf_i16 = None
                    prev_sf_ptrs = None
                # Release hooks & views before next fetch so sf_pool_ can reuse slot 0
                del hs0, outs0
            else:
                prev_out_u8 = None
                prev_sf_i16 = None
                prev_sf_ptrs = None

            hs = buf.fetch(idx_npu, 0, col_sf)
            outs = [h() for h in hs]
            torch.npu.synchronize()

            ok = True
            err_msg = ""
            for l_idx in range(len(epl)):
                li = idx_npu[l_idx]  # [T, E]
                valid_mask = li >= 0
                safe_li = li.clamp_min(0).long()

                if sf_packs > 0:
                    val_t, sf_t = outs[l_idx]
                    got_u8 = val_t.view(torch.uint8)
                    got_sf = sf_t
                    if not col_sf:
                        scale_cols = (ept * hidden) // 64
                        v_view = sf_t.view(torch.uint8).view(t, scale_cols, 2)
                        if v_view.shape != (t, scale_cols, 2) or sf_t.stride() != (ept * sf_packs, 1):
                            ok = False
                            err_msg = (
                                f"L{l_idx} row_sf stride/shape mismatch: shape={sf_t.shape} stride={sf_t.stride()}"
                            )
                            break
                    else:
                        if sf_t.stride() != (1, t):
                            ok = False
                            err_msg = f"L{l_idx} col_sf stride mismatch: shape={sf_t.shape} stride={sf_t.stride()}"
                            break
                else:
                    got_u8 = outs[l_idx].view(torch.uint8)
                    got_sf = None

                exp_u8 = global_u8_npu[l_idx].index_select(0, safe_li.reshape(-1)).view(t, ept * hidden * eb)
                if prev_out_u8 is not None:
                    m_u8 = valid_mask.unsqueeze(-1).expand(t, ept, hidden * eb).reshape(t, ept * hidden * eb)
                    exp_u8 = torch.where(m_u8, exp_u8, prev_out_u8[l_idx])

                diff_cnt = int((got_u8 != exp_u8).sum().item())
                if diff_cnt != 0:
                    ok = False
                    err_msg = f"L{l_idx} data 0-ULP mismatch: {diff_cnt} bytes differ"
                    break

                if sf_packs > 0:
                    assert global_sf_npu is not None
                    exp_sf = global_sf_npu[l_idx].index_select(0, safe_li.reshape(-1)).view(t, ept * sf_packs)
                    got_sf_c = got_sf.contiguous()
                    if prev_sf_i16 is not None:
                        m_sf = valid_mask.unsqueeze(-1).expand(t, ept, sf_packs).reshape(t, ept * sf_packs)
                        if prev_sf_ptrs is not None and got_sf.data_ptr() == prev_sf_ptrs[l_idx]:
                            exp_sf = torch.where(m_sf, exp_sf, prev_sf_i16[l_idx].contiguous())
                            sf_diff = int((got_sf_c != exp_sf).sum().item())
                        else:
                            # Freshly allocated sf backing: hole slots are uninitialized by design; verify all valid slots 0-ULP
                            sf_diff = int(((got_sf_c != exp_sf) & m_sf).sum().item())
                    else:
                        sf_diff = int((got_sf_c != exp_sf).sum().item())
                    if sf_diff != 0:
                        ok = False
                        err_msg = f"L{l_idx} sf 0-ULP mismatch: {sf_diff} int16s differ"
                        break

            all_ok = [None] * world
            dist.all_gather_object(all_ok, (ok, err_msg), group=group)
            passed = all(x[0] for x in all_ok)
            if not passed and rank == 0:
                raise RuntimeError(f"ACCURACY FAILED on {tag}: {all_ok}")
            results.append({"case": tag, "T": t, "dist": dmode, "pass": passed})
            dist.barrier(group)
    finally:
        del global_u8_npu
        torch.npu.empty_cache()
    return results


def profile_suite_batched(
    buf,
    col_sf: bool,
    cases: list[tuple[str, int, str]],
    epl: list[int],
    ept: int,
    world: int,
    rank: int,
    group,
    l2_flush: torch.Tensor,
    pdir: Path,
    mode: str,
    cold_iters: int = 10,
    hot_warmup: int = 5,
    hot_iters: int = 20,
) -> dict[str, list[float]]:
    """Run all cases of one config in a single Level0 profiler capture per mode (cold or hot).

    Every iteration uses fresh pre-generated rotating indices so neither Hot nor Cold
    artificially replays identical indices across consecutive launches.
    """
    iters = cold_iters if mode == "cold" else hot_iters
    n_rot = (4 + cold_iters) if mode == "cold" else (hot_warmup + hot_iters)

    # Pre-generate rotating index tensors on CPU and move per case inside the loop?
    # Better: keep per-case rotating indices on NPU during its own warmup + capture?
    # Wait: total indices memory across 20 cases is tiny! Even 16384*24*2*4B = 3.1 MiB per step,
    # 25 steps = 78 MiB. Across all 20 cases total ~350 MiB on a 96 GiB HBM card!
    case_indices: dict[str, list[torch.Tensor]] = {}
    for ctag, t, dmode in cases:
        tag_hash = zlib.crc32(ctag.encode("utf-8")) & 0xFFFF
        base_seed = (71000 if mode == "cold" else 91000) + t * 17 + tag_hash
        case_indices[ctag] = [
            gen_indices(len(epl), t, ept, epl, world, rank, dmode, seed=base_seed + step * 991).to("npu")
            for step in range(n_rot)
        ]

    # Warmup ALL cases outside profiler (also triggers JIT / cache warm for each T)
    w_cnt = 4 if mode == "cold" else hot_warmup
    for ctag, _t, _dmode in cases:
        rots = case_indices[ctag]
        for i in range(w_cnt):
            if mode == "cold":
                l2_flush.zero_()
                torch.npu.synchronize()
                dist.barrier(group)
            hs = buf.fetch(rots[i], 0, col_sf)
            for h_ in hs:
                h_()
        torch.npu.synchronize()
    dist.barrier(group)

    # Single Level0 profiler capture across all cases in strict deterministic order
    shutil.rmtree(pdir, ignore_errors=True)
    pdir.mkdir(parents=True, exist_ok=True)
    exp_cfg = torch_npu.profiler._ExperimentalConfig(
        profiler_level=torch_npu.profiler.ProfilerLevel.Level0,
    )
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(pdir)),
        experimental_config=exp_cfg,
    ):
        for ctag, _t, _dmode in cases:
            rots = case_indices[ctag]
            if mode == "hot":
                # Keep all 4 ranks aligned at case start, then launch 20 back-to-back rotating fetches
                torch.npu.synchronize()
                dist.barrier(group)
                for i in range(iters):
                    hs = buf.fetch(rots[w_cnt + i], 0, col_sf)
                    for h_ in hs:
                        h_()
                torch.npu.synchronize()
            else:
                for i in range(iters):
                    l2_flush.zero_()
                    torch.npu.synchronize()
                    dist.barrier(group)
                    hs = buf.fetch(rots[w_cnt + i], 0, col_sf)
                    for h_ in hs:
                        h_()
                    torch.npu.synchronize()

    rows = parse_engram_kernel_csv(pdir)
    shutil.rmtree(pdir, ignore_errors=True)
    del case_indices
    torch.npu.empty_cache()

    expected = len(cases) * iters
    if len(rows) != expected:
        raise RuntimeError(f"[{mode}] Expected {expected} engram_fetch kernel rows, got {len(rows)}")

    out_map: dict[str, list[float]] = {}
    for idx_c, (ctag, _t, _dmode) in enumerate(cases):
        out_map[ctag] = [r[1] for r in rows[idx_c * iters : (idx_c + 1) * iters]]
    return out_map


def summarize_rank_max(gathered: list[list[float]]) -> tuple[float, float, list[float]]:
    rm = [max(vals) for vals in zip(*gathered)]
    rm_s = sorted(rm)
    trimmed = rm_s[1:-1] if len(rm_s) >= 5 else rm_s
    cmean = statistics.mean(trimmed)
    cmed = rm_s[len(rm_s) // 2]
    per_r = [round(statistics.mean(g), 2) for g in gathered]
    return round(cmean, 2), round(cmed, 2), per_r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", type=str, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--verify-acc", action="store_true")
    args = ap.parse_args()

    import deep_ep
    from deep_ep import EngramBuffer

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    group = dist.group.WORLD
    args.out.mkdir(parents=True, exist_ok=True)
    # Warm up HCCL AICPU thread before UBMEM hugepage mapping in EngramBuffer
    _warm = torch.zeros((1,), dtype=torch.int32, device="npu")
    dist.all_reduce(_warm, group=group)
    torch.npu.synchronize()
    dist.barrier(group)
    del _warm

    if rank == 0:
        print(f"[DSV41:{args.label}] deep_ep={deep_ep.__file__} world={world}", flush=True)

    # Exact DSv4.1 geometry from linfeng-yuan/vllm-ascend (perf/1202_performance-dsv41-stack):
    # engram_layer_ids=[1, 14] -> L=2, engram_head_dim=256 -> H=256, n_hash_cols=24 -> E=24.
    # entries_per_layer aligned to lcm(256, world)=256 (embedding.py:200);
    # 524,288 rows/layer/rank -> 2,097,152 global rows/layer (~528 MiB FP8 / 1.00 GiB BF16 per rank >> L2).
    epl = [524288, 524288]
    hidden = 256
    ept = 24
    max_t = 16384
    l2_flush = torch.empty((256 * 1024 * 1024 // 4,), dtype=torch.int32, device="npu")

    suite_spec = [
        (
            "fp8_row",
            torch.float8_e4m3fn,
            4,
            False,
            [
                ("B1_T6", 6, "dup_0"),
                ("B4_T24", 24, "dup_0"),
                ("B8_T48", 48, "dup_0"),
                ("B16_T96", 96, "dup_0"),
                ("B22_T132", 132, "dup_0"),
                ("B32_T192", 192, "dup_0"),
                ("B48_T288", 288, "dup_0"),
                ("B64_T384", 384, "dup_0"),
                ("B72_T432", 432, "dup_0"),
                ("Dec_T512", 512, "dup_0"),
                ("Dec_T1024", 1024, "dup_0"),
                ("Pre_T4096", 4096, "dup_0"),
                ("Pre_T5120", 5120, "dup_0"),
                ("Pre_T8192", 8192, "dup_0"),
                ("Pre_T10240", 10240, "dup_0"),
                ("Pre_T16384", 16384, "dup_0"),
                ("B64_T384_pad50", 384, "pad_50"),
                ("B64_T384_zipf1.1", 384, "zipf_1.1"),
                ("Pre_T5120_zipf1.1", 5120, "zipf_1.1"),
                ("Pre_T16384_zipf1.1", 16384, "zipf_1.1"),
            ],
        ),
        (
            "bf16",
            torch.bfloat16,
            0,
            False,
            [
                ("B1_T6", 6, "dup_0"),
                ("B16_T96", 96, "dup_0"),
                ("B22_T132", 132, "dup_0"),
                ("B32_T192", 192, "dup_0"),
                ("B64_T384", 384, "dup_0"),
                ("B64_T384_pad50", 384, "pad_50"),
                ("Dec_T512", 512, "dup_0"),
                ("Dec_T1024", 1024, "dup_0"),
                ("Pre_T4096", 4096, "dup_0"),
                ("Pre_T5120", 5120, "dup_0"),
                ("Pre_T8192", 8192, "dup_0"),
                ("Pre_T16384", 16384, "dup_0"),
                ("Pre_T16384_zipf1.1", 16384, "zipf_1.1"),
            ],
        ),
        (
            "fp8_col",
            torch.float8_e4m3fn,
            4,
            True,
            [
                ("B1_T6", 6, "dup_0"),
                ("B16_T96", 96, "dup_0"),
                ("B22_T132", 132, "dup_0"),
                ("B64_T384", 384, "dup_0"),
                ("Dec_T1024", 1024, "dup_0"),
                ("Pre_T4096", 4096, "dup_0"),
                ("Pre_T5120", 5120, "dup_0"),
                ("Pre_T8192", 8192, "dup_0"),
                ("Pre_T16384", 16384, "dup_0"),
                ("Pre_T16384_zipf1.1", 16384, "zipf_1.1"),
            ],
        ),
    ]

    gb_bf, rb_bf = EngramBuffer.get_storage_size_hint(
        group, epl, hidden, max_t, ept, dtype=torch.bfloat16, num_sf_packs=0
    )
    gb_fp, rb_fp = EngramBuffer.get_storage_size_hint(
        group, epl, hidden, max_t, ept, dtype=torch.float8_e4m3fn, num_sf_packs=4
    )
    buf = make_buffer(group, max(gb_bf, gb_fp), max(rb_bf, rb_fp), len(epl), max_t, ept)

    records = []
    acc_summary = {}
    try:
        for cfg_name, dtype, sf_packs, col_sf, cases in suite_spec:
            use_fp8 = sf_packs > 0
            buf.set_config(epl, hidden, max_t, ept, dtype=dtype, num_sf_packs=sf_packs)
            eb = torch.empty((), dtype=dtype).element_size()

            g_tbl = torch.Generator(device="cpu").manual_seed(12345 + rank * 97 + sf_packs * 7)
            local_st = [
                torch.randint(1, 254, (n, hidden * eb), generator=g_tbl, dtype=torch.uint8).to("npu").view(dtype)
                for n in epl
            ]
            if use_fp8:
                g_sf = torch.Generator(device="cpu").manual_seed(54321)
                sfs = [
                    torch.randint(-30000, 30000, (world * n, sf_packs), generator=g_sf, dtype=torch.int16).to("npu")
                    for n in epl
                ]
            else:
                sfs = None

            buf.write(local_st, sfs=sfs)
            torch.npu.synchronize()
            dist.barrier(group)

            if args.verify_acc:
                acc_res = verify_accuracy(
                    buf, group, world, rank, epl, hidden, ept, dtype, sf_packs, col_sf, local_st, sfs
                )
                acc_summary[cfg_name] = acc_res
                if rank == 0:
                    print(
                        f"[{args.label}] ACC {cfg_name}: {sum(r['pass'] for r in acc_res)}/{len(acc_res)} PASS (0-ULP + holes + SF view)",
                        flush=True,
                    )
            del local_st, sfs
            torch.npu.empty_cache()

            pdir_cold = args.out / "Saved_Prof" / args.label / f"{cfg_name}_cold" / f"rank_{rank}"
            cold_map = profile_suite_batched(
                buf, col_sf, cases, epl, ept, world, rank, group, l2_flush, pdir_cold, mode="cold"
            )
            pdir_hot = args.out / "Saved_Prof" / args.label / f"{cfg_name}_hot" / f"rank_{rank}"
            hot_map = profile_suite_batched(
                buf, col_sf, cases, epl, ept, world, rank, group, l2_flush, pdir_hot, mode="hot"
            )

            for ctag, t, dmode in cases:
                data_bytes = len(epl) * t * ept * (hidden * eb + sf_packs * 2)
                g_cold = [None] * world
                g_hot = [None] * world
                dist.all_gather_object(g_cold, cold_map[ctag], group=group)
                dist.all_gather_object(g_hot, hot_map[ctag], group=group)
                if rank == 0:
                    c_mean, c_p50, c_per = summarize_rank_max(g_cold)
                    h_mean, h_p50, h_per = summarize_rank_max(g_hot)
                    rec = {
                        "label": args.label,
                        "cfg": cfg_name,
                        "case": ctag,
                        "T": t,
                        "dist": dmode,
                        "cold_mean_us": c_mean,
                        "cold_p50_us": c_p50,
                        "cold_gbps": round((data_bytes / 1e9) / (c_p50 / 1e6), 2),
                        "hot_mean_us": h_mean,
                        "hot_p50_us": h_p50,
                        "hot_gbps": round((data_bytes / 1e9) / (h_p50 / 1e6), 2),
                        "cold_per_rank": c_per,
                        "hot_per_rank": h_per,
                    }
                    records.append(rec)
                    print(
                        f"[{args.label:14s}] {cfg_name:7s} {ctag:18s} | Cold p50={c_p50:8.2f}us ({rec['cold_gbps']:6.2f}GB/s) | Hot p50={h_p50:8.2f}us ({rec['hot_gbps']:6.2f}GB/s)",
                        flush=True,
                    )
            dist.barrier(group)
    finally:
        buf.destroy()
        torch.npu.synchronize()
        torch.npu.empty_cache()

    if rank == 0:
        (args.out / f"dsv41_{args.label}.json").write_text(
            json.dumps({"records": records, "accuracy": acc_summary}, indent=2), encoding="utf-8"
        )
    dist.barrier(group)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
