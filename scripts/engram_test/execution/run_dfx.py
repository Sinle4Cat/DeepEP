#!/usr/bin/env python3
"""Multi-card 4P DFX L2 acceptance worker: OUTL, CONT, DETE, LIFECYCLE, and SANI target."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.performance_profiling import get_acl_used_bytes  # noqa: E402
from generation.embedding_pool import (  # noqa: E402
    generate_rank_indices_cpu,
    parse_case_params,
)


def _make_buf(group, epl, hidden, max_t, ept, dtype, sf_packs):
    from deep_ep import EngramBuffer

    ng, nr = EngramBuffer.get_storage_size_hint(group, epl, hidden, max_t, ept, dtype=dtype, num_sf_packs=sf_packs)
    nq, qd, rr = EngramBuffer.get_theoretical_config(group, len(epl), max_t, ept)
    try:
        buf = EngramBuffer(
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
        buf = EngramBuffer(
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
    return buf


def _fill_and_ref(buf, group, rank, world, epl, hidden, dtype, sf_packs, seed):
    use_fp8 = sf_packs > 0
    local_st, global_st = [], []
    sfs = [] if use_fp8 else None
    for li, n in enumerate(epl):
        torch.manual_seed(seed + li * 100 + rank)
        if use_fp8:
            st = torch.randint(0, 255, (n, hidden), dtype=torch.uint8, device="npu").view(dtype)
            sf_l = torch.randint(-30000, 30000, (n, sf_packs), dtype=torch.int16, device="npu")
            sf_g = torch.empty((world * n, sf_packs), dtype=torch.int16, device="npu")
            dist.all_gather_into_tensor(sf_g, sf_l, group=group)
            sfs.append(sf_g)
        else:
            st = torch.randn((n, hidden), dtype=torch.bfloat16, device="npu")
        local_st.append(st)
        g_u8 = torch.empty((world * n, hidden * dtype.itemsize), dtype=torch.uint8, device="npu")
        dist.all_gather_into_tensor(g_u8, st.view(torch.uint8), group=group)
        global_st.append(g_u8)
    buf.write(local_st, sfs=sfs)
    return local_st, global_st, sfs


def _check_legal_fetch(buf, indices, global_st_u8, sfs, use_fp8, col_sf, ept, hidden, sf_packs):
    hs = buf.fetch(indices, 0, col_sf)
    outs = [h() for h in hs]
    torch.npu.synchronize()
    t = indices.shape[1]
    for li, layer_out in enumerate(outs):
        d_out = layer_out[0] if use_fp8 else layer_out
        idx_l = indices[li].to(torch.long)
        ref_u8 = global_st_u8[li][idx_l].reshape(t, ept * hidden * d_out.element_size())
        if not torch.equal(d_out.view(torch.uint8), ref_u8):
            return False
        if use_fp8:
            ref_sf = sfs[li][idx_l].reshape(t, ept * sf_packs)
            if not torch.equal(layer_out[1], ref_sf):
                return False
    return True


def run_outl(json_path: Path, out_dir: Path, group, rank: int, world: int) -> dict:
    cases = json.loads(json_path.read_text(encoding="utf-8"))
    results = []
    for c in cases:
        p = parse_case_params(c)
        mut = p["outl_mutation"]
        epl = p["entries_per_layer"]
        h = p["hidden"]
        max_t = p["num_max_tokens"]
        ept = p["entries_per_token"]
        dtype = p["dtype"]
        sf_packs = p["num_sf_packs"]
        use_fp8 = sf_packs > 0
        col_sf = p["col_major_sf"]

        buf = _make_buf(group, epl, h, max_t, ept, dtype, sf_packs)
        pre_ok = True
        caught_exc = None
        post_ok = True
        try:
            if mut == "fetch_before_set_config":
                idx = torch.zeros((len(epl), 4, ept), dtype=torch.int32, device="npu")
                try:
                    buf.fetch(idx, 0, col_sf)
                except Exception as exc:
                    caught_exc = f"{type(exc).__name__}: {exc}"
                # Recovery: configure, write, legal fetch
                buf.set_config(epl, h, max_t, ept, dtype=dtype, num_sf_packs=sf_packs)
                _, gst, sfs = _fill_and_ref(buf, group, rank, world, epl, h, dtype, sf_packs, 6100 + p["case_id"])
                post_ok = _check_legal_fetch(buf, idx, gst, sfs, use_fp8, col_sf, ept, h, sf_packs)
            elif mut == "set_config_unsupported_dtype_fp32":
                try:
                    buf.set_config(epl, h, max_t, ept, dtype=torch.float32, num_sf_packs=0)
                except Exception as exc:
                    caught_exc = f"{type(exc).__name__}: {exc}"
                buf.set_config(epl, h, max_t, ept, dtype=dtype, num_sf_packs=sf_packs)
                _, gst, sfs = _fill_and_ref(buf, group, rank, world, epl, h, dtype, sf_packs, 6200 + p["case_id"])
                idx = torch.zeros((len(epl), 4, ept), dtype=torch.int32, device="npu")
                post_ok = _check_legal_fetch(buf, idx, gst, sfs, use_fp8, col_sf, ept, h, sf_packs)
            elif mut == "set_config_fp8_zero_sf":
                try:
                    buf.set_config(epl, h, max_t, ept, dtype=torch.float8_e4m3fn, num_sf_packs=0)
                except Exception as exc:
                    caught_exc = f"{type(exc).__name__}: {exc}"
                buf.set_config(epl, h, max_t, ept, dtype=dtype, num_sf_packs=sf_packs)
                _, gst, sfs = _fill_and_ref(buf, group, rank, world, epl, h, dtype, sf_packs, 6300 + p["case_id"])
                idx = torch.zeros((len(epl), 4, ept), dtype=torch.int32, device="npu")
                post_ok = _check_legal_fetch(buf, idx, gst, sfs, use_fp8, col_sf, ept, h, sf_packs)
            elif mut == "write_missing_sfs_for_fp8":
                buf.set_config(epl, h, max_t, ept, dtype=dtype, num_sf_packs=sf_packs)
                local_st = [torch.randint(0, 255, (n, h), dtype=torch.uint8, device="npu").view(dtype) for n in epl]
                try:
                    buf.write(local_st, sfs=None)
                except Exception as exc:
                    caught_exc = f"{type(exc).__name__}: {exc}"
                _, gst, sfs = _fill_and_ref(buf, group, rank, world, epl, h, dtype, sf_packs, 6400 + p["case_id"])
                idx = torch.zeros((len(epl), 4, ept), dtype=torch.int32, device="npu")
                post_ok = _check_legal_fetch(buf, idx, gst, sfs, use_fp8, col_sf, ept, h, sf_packs)
            elif mut == "fetch_after_destroy":
                buf.set_config(epl, h, max_t, ept, dtype=dtype, num_sf_packs=sf_packs)
                _, gst, sfs = _fill_and_ref(buf, group, rank, world, epl, h, dtype, sf_packs, 6500 + p["case_id"])
                idx = torch.zeros((len(epl), 4, ept), dtype=torch.int32, device="npu")
                pre_ok = _check_legal_fetch(buf, idx, gst, sfs, use_fp8, col_sf, ept, h, sf_packs)
                buf.destroy()
                try:
                    buf.fetch(idx, 0, col_sf)
                except Exception as exc:
                    caught_exc = f"{type(exc).__name__}: {exc}"
                post_ok = True
            else:
                buf.set_config(epl, h, max_t, ept, dtype=dtype, num_sf_packs=sf_packs)
                _, gst, sfs = _fill_and_ref(buf, group, rank, world, epl, h, dtype, sf_packs, 6600 + p["case_id"])
                legal_idx = torch.randint(0, world * epl[0], (len(epl), 8, ept), dtype=torch.int32, device="npu")
                legal_idx_backup = legal_idx.clone()
                pre_ok = _check_legal_fetch(buf, legal_idx, gst, sfs, use_fp8, col_sf, ept, h, sf_packs)

                try:
                    if mut == "indices_wrong_dtype_int64":
                        buf.fetch(legal_idx.to(torch.int64), 0, col_sf)
                    elif mut == "indices_wrong_rank_2d":
                        buf.fetch(legal_idx[0], 0, col_sf)
                    elif mut == "indices_wrong_layers":
                        buf.fetch(legal_idx[:1], 0, col_sf)
                    elif mut == "indices_exceed_max_tokens":
                        bad = torch.zeros((len(epl), max_t + 1, ept), dtype=torch.int32, device="npu")
                        buf.fetch(bad, 0, col_sf)
                    elif mut == "indices_wrong_ept":
                        bad = torch.zeros((len(epl), 8, ept + 1), dtype=torch.int32, device="npu")
                        buf.fetch(bad, 0, col_sf)
                    elif mut == "indices_cpu_device":
                        buf.fetch(legal_idx.cpu(), 0, col_sf)
                    elif mut == "fetch_nonzero_num_qps":
                        buf.fetch(legal_idx, 4, col_sf)
                    else:
                        raise RuntimeError(f"Unknown mutation: {mut}")
                except Exception as exc:
                    caught_exc = f"{type(exc).__name__}: {exc}"

                unchanged = bool(torch.equal(legal_idx, legal_idx_backup))
                post_ok = unchanged and _check_legal_fetch(buf, legal_idx, gst, sfs, use_fp8, col_sf, ept, h, sf_packs)
        finally:
            buf.destroy()
            torch.npu.synchronize()
            dist.barrier(group)

        exp = (p["expected_error_msg"] or "").lower()
        matched = caught_exc is not None and (exp in caught_exc.lower())
        ok = pre_ok and matched and post_ok
        rec = {
            "case_id": p["case_id"],
            "mutation": mut,
            "pre_control_ok": pre_ok,
            "error_matched": matched,
            "post_recovery_ok": post_ok,
            "actual_error": caught_exc,
            "status": "PASS" if ok else "FAIL",
        }
        results.append(rec)
        if rank == 0:
            print(f"[OUTL] cid={p['case_id']:2d} {mut:34s} | {rec['status']} | {caught_exc}", flush=True)

    summary = {
        "scene": "OUTL",
        "world": world,
        "total": len(results),
        "passed": sum(r["status"] == "PASS" for r in results),
        "rows": results,
    }
    if rank == 0:
        (out_dir / "dfx_OUTL.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def run_cont(json_path: Path, out_dir: Path, group, rank: int, world: int) -> dict:
    cases = json.loads(json_path.read_text(encoding="utf-8"))
    results = []
    for c in cases:
        p = parse_case_params(c)
        cmode = p["cont_mode"]
        epl = p["entries_per_layer"]
        h = p["hidden"]
        max_t = p["num_max_tokens"]
        ept = p["entries_per_token"]
        dtype = p["dtype"]
        sf_packs = p["num_sf_packs"]
        use_fp8 = sf_packs > 0
        col_sf = p["col_major_sf"]

        buf = _make_buf(group, epl, h, max_t, ept, dtype, sf_packs)
        caught_exc = None
        view_meta = {}
        backing_untouched = True
        try:
            buf.set_config(epl, h, max_t, ept, dtype=dtype, num_sf_packs=sf_packs)
            if cmode.startswith("indices_"):
                _, gst, sfs = _fill_and_ref(buf, group, rank, world, epl, h, dtype, sf_packs, 7100 + p["case_id"])
                if cmode == "indices_slice_step2":
                    backing = torch.randint(0, world * epl[0], (len(epl), 16, ept * 2), dtype=torch.int32, device="npu")
                    snap = backing.clone()
                    view = backing[:, :, ::2]
                else:
                    backing = torch.randint(0, world * epl[0], (len(epl), ept, 16), dtype=torch.int32, device="npu")
                    snap = backing.clone()
                    view = backing.transpose(1, 2)
                view_meta = {
                    "shape": list(view.shape),
                    "stride": list(view.stride()),
                    "storage_offset": int(view.storage_offset()),
                    "is_contiguous": bool(view.is_contiguous()),
                }
                assert not view.is_contiguous()
                try:
                    buf.fetch(view, 0, col_sf)
                except Exception as exc:
                    caught_exc = f"{type(exc).__name__}: {exc}"
                backing_untouched = bool(torch.equal(backing, snap))
            elif cmode.startswith("storage_"):
                elem_size = torch.empty((), dtype=dtype).element_size()
                if cmode == "storage_slice_step2":
                    backing = torch.randint(0, 255, (epl[0], h * 2 * elem_size), dtype=torch.uint8, device="npu").view(
                        dtype
                    )
                    snap = backing.view(torch.uint8).clone()
                    view = backing[:, ::2]
                else:
                    backing = torch.randint(0, 255, (h, epl[0] * elem_size), dtype=torch.uint8, device="npu").view(
                        dtype
                    )
                    snap = backing.view(torch.uint8).clone()
                    view = backing.transpose(0, 1)
                view_meta = {
                    "shape": list(view.shape),
                    "stride": list(view.stride()),
                    "storage_offset": int(view.storage_offset()),
                    "is_contiguous": bool(view.is_contiguous()),
                }
                assert list(view.shape) == [epl[0], h], f"expected {[epl[0], h]}, got {list(view.shape)}"
                assert not view.is_contiguous()
                other = torch.randint(0, 255, (epl[1], h * elem_size), dtype=torch.uint8, device="npu").view(dtype)
                sfs = (
                    [torch.zeros((world * n, sf_packs), dtype=torch.int16, device="npu") for n in epl]
                    if use_fp8
                    else None
                )
                try:
                    buf.write([view, other], sfs=sfs)
                except Exception as exc:
                    caught_exc = f"{type(exc).__name__}: {exc}"
                backing_untouched = bool(torch.equal(backing.view(torch.uint8), snap))
            elif cmode == "sf_slice_step2":
                elem_size = torch.empty((), dtype=dtype).element_size()
                sts = [
                    torch.randint(0, 255, (n, h * elem_size), dtype=torch.uint8, device="npu").view(dtype) for n in epl
                ]
                backing = torch.randint(-30000, 30000, (world * epl[0], sf_packs * 2), dtype=torch.int16, device="npu")
                snap = backing.clone()
                view = backing[:, ::2]
                view_meta = {
                    "shape": list(view.shape),
                    "stride": list(view.stride()),
                    "storage_offset": int(view.storage_offset()),
                    "is_contiguous": bool(view.is_contiguous()),
                }
                assert not view.is_contiguous()
                other_sf = torch.zeros((world * epl[1], sf_packs), dtype=torch.int16, device="npu")
                try:
                    buf.write(sts, sfs=[view, other_sf])
                except Exception as exc:
                    caught_exc = f"{type(exc).__name__}: {exc}"
                backing_untouched = bool(torch.equal(backing, snap))
        finally:
            buf.destroy()
            torch.npu.synchronize()
            dist.barrier(group)

        matched = caught_exc is not None and ("contiguous" in caught_exc.lower())
        ok = matched and backing_untouched and (view_meta.get("is_contiguous") is False)
        rec = {
            "case_id": p["case_id"],
            "tag": p["tag"],
            "view_meta": view_meta,
            "backing_untouched": backing_untouched,
            "actual_error": caught_exc,
            "status": "PASS" if ok else "FAIL",
        }
        results.append(rec)
        if rank == 0:
            print(
                f"[CONT] cid={p['case_id']:2d} {p['tag']:30s} | {rec['status']} | stride={view_meta.get('stride')} | {caught_exc}",
                flush=True,
            )

    summary = {
        "scene": "CONT",
        "world": world,
        "total": len(results),
        "passed": sum(r["status"] == "PASS" for r in results),
        "rows": results,
    }
    if rank == 0:
        (out_dir / "dfx_CONT.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def run_dete(json_path: Path, out_dir: Path, group, rank: int, world: int, loops: int = 3) -> dict:
    cases = json.loads(json_path.read_text(encoding="utf-8"))
    results = []
    # Group by dtype
    by_dtype: dict[str, list[dict]] = {}
    for c in cases:
        p = parse_case_params(c)
        by_dtype.setdefault(p["dtype_str"], []).append(c)

    for dtype_str, dcases in by_dtype.items():
        p0 = parse_case_params(dcases[0])
        use_fp8 = p0["num_sf_packs"] > 0
        epl = p0["entries_per_layer"]
        h = p0["hidden"]
        max_t = p0["num_max_tokens"]
        ept = p0["entries_per_token"]
        dtype = p0["dtype"]

        buf = _make_buf(group, epl, h, max_t, ept, dtype, p0["num_sf_packs"])
        try:
            buf.set_config(epl, h, max_t, ept, dtype=dtype, num_sf_packs=p0["num_sf_packs"])
            _fill_and_ref(buf, group, rank, world, epl, h, dtype, p0["num_sf_packs"], 9100)
            for c in dcases:
                p = parse_case_params(c)
                idx = generate_rank_indices_cpu(p, rank).to("npu")
                ref_data = None
                ref_sf = None
                all_eq = True
                for lp in range(loops):
                    hs = buf.fetch(idx, 0, p["col_major_sf"])
                    outs = [h_() for h_ in hs]
                    torch.npu.synchronize()
                    cur_d = [(o[0] if use_fp8 else o).clone().view(torch.uint8) for o in outs]
                    cur_sf = [o[1].clone() for o in outs] if use_fp8 else None
                    if lp == 0:
                        ref_data, ref_sf = cur_d, cur_sf
                    else:
                        for li in range(len(epl)):
                            vmask = idx[li] >= 0
                            t = p["num_tokens"]
                            eb = torch.empty((), dtype=dtype).element_size()
                            if not torch.equal(
                                cur_d[li].reshape(t, ept, h * eb)[vmask],
                                ref_data[li].reshape(t, ept, h * eb)[vmask],
                            ):
                                all_eq = False
                            if use_fp8 and cur_sf is not None and ref_sf is not None:
                                if not torch.equal(
                                    cur_sf[li].contiguous().reshape(t, ept, p["num_sf_packs"])[vmask],
                                    ref_sf[li].contiguous().reshape(t, ept, p["num_sf_packs"])[vmask],
                                ):
                                    all_eq = False
                gathered = [None] * world
                dist.all_gather_object(gathered, all_eq, group=group)
                ok = all(gathered)
                rec = {
                    "case_id": p["case_id"],
                    "tag": p["tag"],
                    "loops": loops,
                    "all_ranks_eq": ok,
                    "status": "PASS" if ok else "FAIL",
                }
                results.append(rec)
                if rank == 0:
                    print(f"[DETE] cid={p['case_id']:2d} {p['tag']:18s} loops={loops} | {rec['status']}", flush=True)
        finally:
            buf.destroy()
            torch.npu.synchronize()
            dist.barrier(group)

    summary = {
        "scene": "DETE",
        "world": world,
        "loops": loops,
        "total": len(results),
        "passed": sum(r["status"] == "PASS" for r in results),
        "rows": results,
    }
    if rank == 0:
        (out_dir / "dfx_DETE.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def run_lifecycle(out_dir: Path, group, rank: int, world: int, rounds: int = 20) -> dict:
    """20-round init -> set_config -> write -> fetch(0-ULP) -> destroy leak & stability check."""
    epl = [16384, 16411]
    h = 256
    max_t = 512
    ept = 24

    gc.collect()
    torch.npu.synchronize()
    torch.npu.empty_cache()
    dist.barrier(group)
    hbm_series_mib = []
    passed = 0
    for rd in range(rounds):
        use_fp8 = rd % 2 == 0
        dtype = torch.float8_e4m3fn if use_fp8 else torch.bfloat16
        sf_packs = 4 if use_fp8 else 0
        col_sf = rd % 4 == 0
        buf = _make_buf(group, epl, h, max_t, ept, dtype, sf_packs)
        try:
            buf.set_config(epl, h, max_t, ept, dtype=dtype, num_sf_packs=sf_packs)
            _, gst, sfs = _fill_and_ref(buf, group, rank, world, epl, h, dtype, sf_packs, 12000 + rd * 17)
            idx = torch.randint(0, world * epl[0], (len(epl), 64, ept), dtype=torch.int32, device="npu")
            ok = _check_legal_fetch(buf, idx, gst, sfs, use_fp8, col_sf, ept, h, sf_packs)
            if ok:
                passed += 1
        finally:
            buf.destroy()
            del gst, sfs
            gc.collect()
            torch.npu.synchronize()
            torch.npu.empty_cache()
            dist.barrier(group)
        used_mib = round(get_acl_used_bytes() / 1048576.0, 2)
        hbm_series_mib.append(used_mib)

    # Compare HBM after round 2 (post-JIT warmup) vs last round to verify zero leak
    drift_mib = round(hbm_series_mib[-1] - hbm_series_mib[min(2, len(hbm_series_mib) - 1)], 2)
    zero_leak = abs(drift_mib) <= 8.0  # allow <= 8 MiB allocator jitter over 20 cycles
    summary = {
        "scene": "LIFECYCLE",
        "world": world,
        "rounds": rounds,
        "passed_rounds": passed,
        "hbm_after_r0_mib": hbm_series_mib[0],
        "hbm_after_r2_mib": hbm_series_mib[min(2, len(hbm_series_mib) - 1)],
        "hbm_after_last_mib": hbm_series_mib[-1],
        "hbm_drift_r2_to_last_mib": drift_mib,
        "zero_leak_pass": zero_leak,
        "status": "PASS" if (passed == rounds and zero_leak) else "FAIL",
    }
    if rank == 0:
        print(
            f"[LIFECYCLE] {passed}/{rounds} rounds 0-ULP PASS | HBM r2={summary['hbm_after_r2_mib']:.1f}MiB -> "
            f"r{rounds - 1}={summary['hbm_after_last_mib']:.1f}MiB (drift={drift_mib:+.2f}MiB) | {summary['status']}",
            flush=True,
        )
        (out_dir / "dfx_LIFECYCLE.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def run_sani_workload(out_dir: Path, group, rank: int, world: int) -> dict:
    """Representative multi-card workload executed under `mssanitizer --tool memcheck`.

    Reference generation and 0-ULP checks run on CPU so `mssanitizer` DBI only instruments
    our `engram_fetch_impl` device kernel (covering fp8_col, fp8_row, and bf16 with holes)
    instead of spending minutes instrumenting auxiliary PyTorch NPU ops.
    """
    epl = [4096, 4111]
    h = 256
    max_t = 256
    ept = 24
    dtype_groups = [
        (
            "fp8",
            torch.float8_e4m3fn,
            4,
            [
                ("fp8_col_T6", True, 6, False),
                ("fp8_col_T132_holes", True, 132, True),
                ("fp8_row_T96", False, 96, False),
                ("fp8_row_T192_holes", False, 192, True),
            ],
        ),
        (
            "bf16",
            torch.bfloat16,
            0,
            [
                ("bf16_T96", False, 96, False),
                ("bf16_T192_holes", False, 192, True),
            ],
        ),
    ]
    passed = 0
    total = sum(len(cases) for _, _, _, cases in dtype_groups)
    for _, dtype, sf_packs, cases in dtype_groups:
        use_fp8 = sf_packs > 0
        eb = torch.empty((), dtype=dtype).element_size()
        # Deterministic CPU global shards (identical across ranks without NPU RNG kernels)
        gst_cpu = []
        local_st_npu = []
        sfs_cpu = [] if use_fp8 else None
        sfs_npu = [] if use_fp8 else None
        for li, n in enumerate(epl):
            g = torch.Generator(device="cpu").manual_seed(15000 + li * 101 + sf_packs)
            g_bytes = torch.randint(0, 255, (world * n, h * eb), generator=g, dtype=torch.uint8)
            gst_cpu.append(g_bytes)
            local_st_npu.append(g_bytes[rank * n : (rank + 1) * n].contiguous().to("npu").view(dtype))
            if use_fp8 and sfs_cpu is not None and sfs_npu is not None:
                sf_g = torch.randint(-30000, 30000, (world * n, sf_packs), generator=g, dtype=torch.int16)
                sfs_cpu.append(sf_g)
                sfs_npu.append(sf_g.to("npu"))

        buf = _make_buf(group, epl, h, max_t, ept, dtype, sf_packs)
        try:
            buf.set_config(epl, h, max_t, ept, dtype=dtype, num_sf_packs=sf_packs)
            buf.write(local_st_npu, sfs=sfs_npu)
            torch.npu.synchronize()
            dist.barrier(group)
            for tag, col_sf, t, with_holes in cases:
                g = torch.Generator(device="cpu").manual_seed(16000 + rank * 97 + t + (1 if col_sf else 0))
                idx_cpu = torch.randint(0, world * epl[0], (len(epl), t, ept), generator=g, dtype=torch.int32)
                if with_holes:
                    idx_cpu[:, 0::3, 0] = -1
                    idx_cpu[:, -1, -1] = -5
                idx_npu = idx_cpu.to("npu")
                hs = buf.fetch(idx_npu, 0, col_sf)
                outs = [h_() for h_ in hs]
                torch.npu.synchronize()
                ok = True
                for li, lo in enumerate(outs):
                    d_out_cpu = (lo[0] if use_fp8 else lo).contiguous().cpu().view(torch.uint8).reshape(t, ept, h * eb)
                    vm = idx_cpu[li] >= 0
                    sidx = idx_cpu[li].clamp_min(0).to(torch.long)
                    ref_d = gst_cpu[li][sidx]
                    if not torch.equal(d_out_cpu[vm], ref_d[vm]):
                        ok = False
                    if use_fp8 and sfs_cpu is not None:
                        sf_out_cpu = lo[1].contiguous().cpu().reshape(t, ept, sf_packs)
                        ref_sf = sfs_cpu[li][sidx]
                        if not torch.equal(sf_out_cpu[vm], ref_sf[vm]):
                            ok = False
                gathered = [None] * world
                dist.all_gather_object(gathered, ok, group=group)
                all_ok = all(gathered)
                if all_ok:
                    passed += 1
                if rank == 0:
                    print(f"[SANI] {tag:22s} 0-ULP={'PASS' if all_ok else 'FAIL'}", flush=True)
        finally:
            buf.destroy()
            torch.npu.synchronize()
            dist.barrier(group)

    summary = {"scene": "SANI", "world": world, "total": total, "passed_0ulp": passed}
    if rank == 0:
        (out_dir / "dfx_SANI_workload.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["OUTL", "CONT", "DETE", "LIFECYCLE", "SANI"], required=True)
    ap.add_argument("-f", "--json_path", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rounds", type=int, default=20)
    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    group = dist.group.WORLD
    args.out.mkdir(parents=True, exist_ok=True)

    try:
        if args.task == "OUTL":
            run_outl(args.json_path, args.out, group, rank, world)
        elif args.task == "CONT":
            run_cont(args.json_path, args.out, group, rank, world)
        elif args.task == "DETE":
            run_dete(args.json_path, args.out, group, rank, world)
        elif args.task == "LIFECYCLE":
            run_lifecycle(args.out, group, rank, world, rounds=args.rounds)
        elif args.task == "SANI":
            run_sani_workload(args.out, group, rank, world)
    finally:
        dist.barrier(group)
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
