#!/usr/bin/env python3
"""Streaming multi-node cross-host Ascend 950DT EngramBuffer verification & benchmark.

Requires ZERO shared filesystem across nodes:
  - Every rank computes deterministic in-memory CPU Golden references for its own
    Scale-Up domain and verifies exact 0-ULP bitwise equality + SF stride + hole
    preservation locally.
  - All ranks aggregate topology, accuracy digests (SHA-256), DFX, HBM MEMO, and
    Cold/Hot-L2 profiler timings via `dist.all_gather_object()` to rank 0.
  - Explicitly verifies 100% cross-host remote fetches (ranks on Node A fetching
    only from ranks on Node B within the same UB Scale-Up domain) as well as
    uniform, cross-host hotspot, half-full padded graph (pad50), Zipf 1.1, holes,
    special NaN/Inf/-0/extrema, OUTL, CONT, DETE, and 10-round LIFECYCLE leak checks.

Launch across N nodes with torchrun (no --standalone):
  # Node 0:
  torchrun --nnodes=2 --node_rank=0 --nproc_per_node=8 \
      --master_addr=<NODE0_IP> --master_port=29500 \
      scripts/engram_test/test_multinode.py --label Ours --out ./out_mn
  # Node 1:
  torchrun --nnodes=2 --node_rank=1 --nproc_per_node=8 \
      --master_addr=<NODE0_IP> --master_port=29500 \
      scripts/engram_test/test_multinode.py --label Ours --out ./out_mn
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import gc
import hashlib
import json
import os
import shutil
import socket
import statistics
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.performance_profiling import get_acl_used_bytes, run_cold_profiled, run_hot_profiled_5_20  # noqa: E402


def _tensor_sha256(t: torch.Tensor) -> str:
    u8 = t.contiguous().view(torch.uint8).reshape(-1)
    raw = ctypes.string_at(u8.data_ptr(), u8.numel()) if u8.numel() > 0 else b""
    return hashlib.sha256(raw).hexdigest()


def _make_buf(group, epl: list[int], hidden: int, max_t: int, ept: int, dtype: torch.dtype, sf_packs: int):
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
    return buf, ng, nr


def _gen_domain_tables_cpu(
    epl: list[int],
    hidden: int,
    dtype: torch.dtype,
    sf_packs: int,
    domain_start: int,
    num_su: int,
    rank: int,
    world: int,
    seed: int,
    *,
    inject_special: bool = False,
) -> tuple[list[torch.Tensor], list[torch.Tensor] | None, list[torch.Tensor], list[torch.Tensor] | None]:
    """Build deterministic domain tables on CPU + local rank shard + global SF (if FP8).

    Returns (domain_st_u8 [num_su*N, H*eb], domain_sf [num_su*N, sf], local_st_npu, global_sf_npu).
    """
    use_fp8 = sf_packs > 0
    eb = torch.empty((), dtype=dtype).element_size()
    domain_st_u8: list[torch.Tensor] = []
    domain_sf: list[torch.Tensor] | None = [] if use_fp8 else None
    local_st_npu: list[torch.Tensor] = []
    global_sf_npu: list[torch.Tensor] | None = [] if use_fp8 else None

    for li, n in enumerate(epl):
        shards_u8 = []
        for r in range(domain_start, domain_start + num_su):
            g = torch.Generator(device="cpu").manual_seed(seed * 1009 + li * 97 + r * 31 + 7)
            if dtype == torch.float8_e4m3fn:
                raw = torch.randint(1, 254, (n, hidden), generator=g, dtype=torch.uint8)
                if inject_special:
                    raw[0, :8] = torch.tensor([0x00, 0x80, 0x7F, 0xFF, 0x7E, 0xFE, 0x01, 0x81], dtype=torch.uint8)
                st_u8 = raw
            else:
                bf = (torch.rand((n, hidden), generator=g, dtype=torch.float32) * 10.0 - 5.0).to(torch.bfloat16)
                if inject_special:
                    bf[0, 0] = float("nan")
                    bf[0, 1] = float("inf")
                    bf[0, 2] = float("-inf")
                    bf[0, 3] = 0.0
                    bf[0, 4] = -0.0
                    bf[0, 5] = torch.finfo(torch.bfloat16).max
                    bf[0, 6] = torch.finfo(torch.bfloat16).min
                    bf[0, 7] = torch.finfo(torch.bfloat16).tiny
                st_u8 = bf.view(torch.uint8).reshape(n, hidden * eb)
            shards_u8.append(st_u8)
            if r == rank:
                local_st_npu.append(st_u8.contiguous().view(dtype).to("npu", non_blocking=False))
        domain_st_u8.append(torch.cat(shards_u8, dim=0).contiguous())

        if use_fp8 and domain_sf is not None and global_sf_npu is not None:
            all_sf_shards = []
            for r in range(world):
                g_sf = torch.Generator(device="cpu").manual_seed(seed * 2027 + li * 131 + r * 43 + 11)
                sf_r = torch.randint(-30000, 30000, (n, sf_packs), generator=g_sf, dtype=torch.int16)
                if inject_special:
                    sf_r[0, :] = torch.tensor([-32768, 32767, 0, -1][:sf_packs], dtype=torch.int16)
                all_sf_shards.append(sf_r)
            sf_global = torch.cat(all_sf_shards, dim=0).contiguous()
            domain_sf.append(sf_global[domain_start * n : (domain_start + num_su) * n].contiguous())
            global_sf_npu.append(sf_global.to("npu", non_blocking=False))

    return domain_st_u8, domain_sf, local_st_npu, global_sf_npu


def _gen_multinode_indices_cpu(
    epl: list[int],
    t: int,
    ept: int,
    domain_start: int,
    num_su: int,
    rank: int,
    cross_host_ranks: list[int],
    pattern: str,
    seed: int,
) -> torch.Tensor:
    """Generate deterministic [L, T, E] int32 indices strictly within this rank's Scale-Up domain."""
    if t == 0:
        return torch.empty((len(epl), 0, ept), dtype=torch.int32)

    remote_pool = (
        cross_host_ranks if cross_host_ranks else [r for r in range(domain_start, domain_start + num_su) if r != rank]
    )
    if not remote_pool:
        remote_pool = [rank]
    remote_pool_t = torch.tensor(remote_pool, dtype=torch.int64)

    layers = []
    for li, n in enumerate(epl):
        g = torch.Generator(device="cpu").manual_seed(seed * 7919 + li * 131 + rank * 37 + 19)
        lo = domain_start * n
        hi = (domain_start + num_su) * n
        if pattern == "cross_host_only":
            sel = torch.randint(0, len(remote_pool), (t, ept), generator=g)
            dst_r = remote_pool_t[sel]
            row = torch.randint(0, n, (t, ept), generator=g, dtype=torch.int64)
            idx = (dst_r * n + row).to(torch.int32)
        elif pattern == "hotspot_remote_host":
            hot_r = int(remote_pool[0])
            row = torch.randint(0, min(16, n), (t, ept), generator=g, dtype=torch.int32)
            idx = hot_r * n + row
        elif pattern == "pad50_cross_host":
            idx = torch.randint(lo, hi, (t, ept), generator=g, dtype=torch.int32)
            active = max(1, t // 2)
            pad_row = torch.tensor(
                [
                    int(remote_pool[(li * 7 + c) % len(remote_pool)]) * n + ((li * 97 + c * 131) % min(64, n))
                    for c in range(ept)
                ],
                dtype=torch.int32,
            )
            idx[active:, :] = pad_row.unsqueeze(0)
        elif pattern == "zipf_1.1":
            total = num_su * n
            u = torch.rand((t, ept), generator=g, dtype=torch.float64).clamp(1e-9, 1.0 - 1e-9)
            alpha_m1 = 0.1
            denom = 1.0 - (total ** (-alpha_m1))
            k = torch.floor((1.0 - u * denom) ** (-1.0 / alpha_m1)).to(torch.int64).clamp(1, total) - 1
            dst_r = domain_start + (k % num_su)
            dst_l = (k // num_su).clamp(0, n - 1)
            idx = (dst_r * n + dst_l).to(torch.int32)
        elif pattern == "holes_50pct":
            idx = torch.randint(lo, hi, (t, ept), generator=g, dtype=torch.int32)
            mask = torch.rand((t, ept), generator=g) < 0.5
            idx[mask] = -1
        elif pattern == "all_holes":
            idx = torch.full((t, ept), -1, dtype=torch.int32)
        elif pattern == "special_all_ranks":
            idx = torch.randint(lo, hi, (t, ept), generator=g, dtype=torch.int32)
            # Hit row 0 of every rank in the Scale-Up domain (across all participating hosts)
            for s in range(min(num_su, t * ept)):
                idx[s // ept, s % ept] = (domain_start + s) * n
            if t >= 2:
                idx[-1, 0::2] = -1
        else:
            idx = torch.randint(lo, hi, (t, ept), generator=g, dtype=torch.int32)
        layers.append(idx)
    return torch.stack(layers, dim=0).contiguous()


def _verify_fetch_0ulp(
    buf,
    indices_cpu: torch.Tensor,
    domain_st_u8: list[torch.Tensor],
    domain_sf: list[torch.Tensor] | None,
    domain_start: int,
    epl: list[int],
    hidden: int,
    ept: int,
    dtype: torch.dtype,
    sf_packs: int,
    col_sf: bool,
) -> tuple[bool, str, str, list[str]]:
    use_fp8 = sf_packs > 0
    eb = torch.empty((), dtype=dtype).element_size()
    t = int(indices_cpu.shape[1])
    indices_npu = indices_cpu.to("npu", non_blocking=False)

    hs = buf.fetch(indices_npu, 0, col_sf)
    outs = [h() for h in hs]
    torch.npu.synchronize()

    ok = True
    errs: list[str] = []
    data_digests: list[str] = []
    sf_digests: list[str] = []

    for li, lo in enumerate(outs):
        d_t = lo[0] if use_fp8 else lo
        d_cpu = d_t.contiguous().cpu().view(torch.uint8)
        if t == 0:
            if d_cpu.numel() != 0:
                ok = False
                errs.append(f"L{li}:expected_empty")
            data_digests.append("empty")
            if use_fp8:
                sf_digests.append("empty")
            continue

        d_view = d_cpu.reshape(t, ept, hidden * eb)
        vm = indices_cpu[li] >= 0
        rel_idx = (indices_cpu[li].clamp_min(domain_start * epl[li]) - domain_start * epl[li]).to(torch.long)
        ref_d = domain_st_u8[li][rel_idx]
        if bool(vm.any().item()):
            if not torch.equal(d_view[vm], ref_d[vm]):
                ok = False
                errs.append(f"L{li}:data_0ulp_mismatch")
            data_digests.append(_tensor_sha256(d_view[vm]))
        else:
            data_digests.append("all_holes")

        if use_fp8 and domain_sf is not None:
            sf_t = lo[1]
            exp_stride = (1, t) if col_sf else (ept * sf_packs, 1)
            if t > 1 and tuple(sf_t.stride()) != exp_stride:
                ok = False
                errs.append(f"L{li}:sf_stride_{tuple(sf_t.stride())}!={exp_stride}")
            sf_view = sf_t.contiguous().cpu().reshape(t, ept, sf_packs)
            ref_sf = domain_sf[li][rel_idx]
            if bool(vm.any().item()):
                if not torch.equal(sf_view[vm], ref_sf[vm]):
                    ok = False
                    errs.append(f"L{li}:sf_0ulp_mismatch")
                sf_digests.append(_tensor_sha256(sf_view[vm]))
            else:
                sf_digests.append("all_holes")

    return (
        ok,
        hashlib.sha256("|".join(data_digests).encode()).hexdigest()[:16],
        hashlib.sha256("|".join(sf_digests).encode()).hexdigest()[:16],
        errs,
    )


def _run_multinode_dfx(
    group, rank: int, world: int, domain_start: int, num_su: int, cross_host_ranks: list[int], rounds: int = 10
) -> dict[str, Any]:
    epl = [4096, 4111]
    hidden = 256
    ept = 24
    max_t = 256

    # 1) OUTL + CONT check
    buf, _, _ = _make_buf(group, epl, hidden, max_t, ept, torch.float8_e4m3fn, 4)
    outl_ok = True
    cont_ok = True
    dete_ok = True
    try:
        # fetch before set_config
        try:
            buf.fetch(torch.zeros((2, 4, ept), dtype=torch.int32, device="npu"), 0, True)
            outl_ok = False
        except RuntimeError:
            pass

        buf.set_config(epl, hidden, max_t, ept, dtype=torch.float8_e4m3fn, num_sf_packs=4)
        dst_u8, dsf, loc_st, glob_sf = _gen_domain_tables_cpu(
            epl, hidden, torch.float8_e4m3fn, 4, domain_start, num_su, rank, world, seed=7100
        )
        buf.write(loc_st, sfs=glob_sf)
        del loc_st, glob_sf
        torch.npu.synchronize()
        dist.barrier(group)

        # illegal dtype + wrong layers + exceed max_tokens + nonzero qps
        legal_idx = _gen_multinode_indices_cpu(
            epl, 16, ept, domain_start, num_su, rank, cross_host_ranks, "cross_host_only", seed=7101
        )
        for bad_call in (
            lambda: buf.fetch(legal_idx.to(torch.int64).to("npu"), 0, True),
            lambda: buf.fetch(legal_idx[:1].to("npu"), 0, True),
            lambda: buf.fetch(torch.zeros((2, max_t + 1, ept), dtype=torch.int32, device="npu"), 0, True),
            lambda: buf.fetch(legal_idx.to("npu"), 4, True),
        ):
            try:
                bad_call()
                outl_ok = False
            except (ValueError, NotImplementedError, RuntimeError):
                pass

        # CONT: real non-contiguous sliced & transposed views
        backing = torch.zeros((2, 16, ept * 2), dtype=torch.int32, device="npu")
        try:
            buf.fetch(backing[:, :, ::2], 0, True)
            cont_ok = False
        except ValueError:
            pass
        try:
            buf.fetch(torch.zeros((2, ept, 16), dtype=torch.int32, device="npu").transpose(1, 2), 0, True)
            cont_ok = False
        except ValueError:
            pass

        # Recovery + DETE (3 rounds bitwise identical across all cross-node ranks)
        ok_rec, d0, s0, _ = _verify_fetch_0ulp(
            buf, legal_idx, dst_u8, dsf, domain_start, epl, hidden, ept, torch.float8_e4m3fn, 4, True
        )
        outl_ok = outl_ok and ok_rec
        for _ in range(2):
            ok_r, dr, sr, _ = _verify_fetch_0ulp(
                buf, legal_idx, dst_u8, dsf, domain_start, epl, hidden, ept, torch.float8_e4m3fn, 4, True
            )
            if not (ok_r and dr == d0 and sr == s0):
                dete_ok = False
    finally:
        buf.destroy()
        torch.npu.synchronize()
        dist.barrier(group)

    # 2) LIFECYCLE (N rounds init -> write -> cross-host 0-ULP fetch -> destroy + HBM leak check)
    gc.collect()
    torch.npu.synchronize()
    torch.npu.empty_cache()
    dist.barrier(group)
    lc_pass = 0
    hbm_series = []
    for rd in range(rounds):
        use_fp8 = rd % 2 == 0
        dtype = torch.float8_e4m3fn if use_fp8 else torch.bfloat16
        sf_packs = 4 if use_fp8 else 0
        col_sf = rd % 4 == 0
        b_lc, _, _ = _make_buf(group, epl, hidden, max_t, ept, dtype, sf_packs)
        try:
            b_lc.set_config(epl, hidden, max_t, ept, dtype=dtype, num_sf_packs=sf_packs)
            dst_u8, dsf, loc_st, glob_sf = _gen_domain_tables_cpu(
                epl, hidden, dtype, sf_packs, domain_start, num_su, rank, world, seed=8200 + rd
            )
            b_lc.write(loc_st, sfs=glob_sf)
            del loc_st, glob_sf
            torch.npu.synchronize()
            dist.barrier(group)
            idx_lc = _gen_multinode_indices_cpu(
                epl, 32, ept, domain_start, num_su, rank, cross_host_ranks, "cross_host_only", seed=8300 + rd
            )
            ok_lc, _, _, _ = _verify_fetch_0ulp(
                b_lc, idx_lc, dst_u8, dsf, domain_start, epl, hidden, ept, dtype, sf_packs, col_sf
            )
            if ok_lc:
                lc_pass += 1
        finally:
            b_lc.destroy()
            gc.collect()
            torch.npu.synchronize()
            torch.npu.empty_cache()
            dist.barrier(group)
        hbm_series.append(round(get_acl_used_bytes() / 1048576.0, 2))

    drift_mib = round(hbm_series[-1] - hbm_series[min(2, len(hbm_series) - 1)], 2)
    lc_ok = lc_pass == rounds and abs(drift_mib) <= 8.0

    local_dfx = {
        "rank": rank,
        "outl_ok": outl_ok,
        "cont_ok": cont_ok,
        "dete_ok": dete_ok,
        "lifecycle_passed": lc_pass,
        "lifecycle_rounds": rounds,
        "lifecycle_drift_mib": drift_mib,
        "lifecycle_ok": lc_ok,
    }
    gathered: list[Any] = [None] * world
    dist.all_gather_object(gathered, local_dfx, group=group)
    return {
        "outl_pass": all(x["outl_ok"] for x in gathered),
        "cont_pass": all(x["cont_ok"] for x in gathered),
        "dete_pass": all(x["dete_ok"] for x in gathered),
        "lifecycle_pass": all(x["lifecycle_ok"] for x in gathered),
        "lifecycle_rounds": rounds,
        "lifecycle_max_abs_drift_mib": max(abs(x["lifecycle_drift_mib"]) for x in gathered),
        "overall_pass": all(x["outl_ok"] and x["cont_ok"] and x["dete_ok"] and x["lifecycle_ok"] for x in gathered),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-node cross-host EngramBuffer verification & benchmark")
    ap.add_argument("--label", type=str, default="Ours")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--skip-perf", action="store_true")
    ap.add_argument("--skip-dfx", action="store_true")
    ap.add_argument("--require-cross-node-scaleup", action="store_true")
    ap.add_argument("--lifecycle-rounds", type=int, default=10)
    args = ap.parse_args()

    import deep_ep

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    group = dist.group.WORLD
    hostname = socket.gethostname()
    args.out.mkdir(parents=True, exist_ok=True)

    # Warm up HCCL communicator before UBMEM mapping
    _w = torch.zeros((1,), dtype=torch.int32, device="npu")
    dist.all_reduce(_w, group=group)
    torch.npu.synchronize()
    dist.barrier(group)
    del _w

    # =========================================================================
    # Stage 0: Topology discovery & cross-host UB Scale-Up domain audit
    # =========================================================================
    probe_epl = [4096, 4111]
    probe_buf, _, _ = _make_buf(group, probe_epl, 256, 64, 24, torch.bfloat16, 0)
    try:
        if hasattr(probe_buf, "get_logical_domain_size"):
            num_so, num_su = (int(x) for x in probe_buf.get_logical_domain_size())
        else:
            num_su = int(getattr(probe_buf, "num_scaleup_ranks", world))
            num_so = int(getattr(probe_buf, "num_scaleout_ranks", max(1, world // max(1, num_su))))
        su_idx = rank % num_su
        domain_start = rank - su_idx
        dom = getattr(probe_buf, "_domain", None)
        comm_backend = getattr(dom, "comm_backend", "unknown")
        used_1g = getattr(dom, "used_huge1g_page", None)
        dev_info = getattr(dom, "device_info", None)
        hw_aiv = int(dev_info.vec_cores) if dev_info is not None else -1
        topo = getattr(dom, "topology", None)
        linfo = getattr(topo, "local_info", None) if topo is not None else None
        rank_meta = {
            "rank": rank,
            "local_rank": local_rank,
            "hostname": hostname,
            "world_size": world,
            "num_scaleout_ranks": num_so,
            "num_scaleup_ranks": num_su,
            "scaleup_rank_idx": su_idx,
            "domain_start": domain_start,
            "comm_backend": comm_backend,
            "used_huge1g_page": used_1g,
            "hw_aiv": hw_aiv,
            "instance_id": getattr(linfo, "instance_id", ""),
            "plane_id": getattr(linfo, "plane_id", ""),
            "is_mesh": getattr(linfo, "is_mesh", False),
        }
    finally:
        probe_buf.destroy()
        torch.npu.synchronize()
        dist.barrier(group)

    all_meta: list[Any] = [None] * world
    dist.all_gather_object(all_meta, rank_meta, group=group)
    unique_hosts = sorted({m["hostname"] for m in all_meta})
    cross_host_ranks = [
        m["rank"] for m in all_meta if domain_start <= m["rank"] < domain_start + num_su and m["hostname"] != hostname
    ]
    # Compute global cross-node Scale-Up status identically on all ranks so --require-cross-node-scaleup
    # never triggers an asymmetric exit/hang across ranks.
    has_cross_node_su = all(
        any(
            m["domain_start"] <= o["rank"] < m["domain_start"] + m["num_scaleup_ranks"]
            and o["hostname"] != m["hostname"]
            for o in all_meta
        )
        for m in all_meta
    )

    if rank == 0:
        print("========================================================================", flush=True)
        print(
            f"[MULTINODE:{args.label}] deep_ep={deep_ep.__file__} | world={world} | hosts={len(unique_hosts)} {unique_hosts}",
            flush=True,
        )
        print(
            f"  topology: scaleout={num_so} x scaleup={num_su} | backend={comm_backend} | "
            f"huge1g={used_1g} | hw_aiv={hw_aiv} | cross_node_scaleup={has_cross_node_su}",
            flush=True,
        )
        for h in unique_hosts:
            h_ranks = [m["rank"] for m in all_meta if m["hostname"] == h]
            h_doms = sorted({m["domain_start"] for m in all_meta if m["hostname"] == h})
            print(
                f"  host={h}: ranks={h_ranks[0]}..{h_ranks[-1]} ({len(h_ranks)} cards), domain_starts={h_doms}",
                flush=True,
            )
        print("========================================================================", flush=True)

    if args.require_cross_node_scaleup and not has_cross_node_su:
        if rank == 0:
            print(
                f"ERROR: --require-cross-node-scaleup failed! hosts={unique_hosts}, "
                f"num_scaleup_ranks={num_su}, num_scaleout_ranks={num_so}",
                flush=True,
            )
        dist.barrier(group)
        dist.destroy_process_group()
        raise SystemExit(2)

    # =========================================================================
    # Stage 1: Multi-node 0-ULP Accuracy (cross-host remote + diverse shapes)
    # =========================================================================
    acc_results: list[dict[str, Any]] = []
    acc_failures = 0

    max_num_su = max(int(m["num_scaleup_ranks"]) for m in all_meta)
    prod_n = 65536 if max_num_su <= 32 else max(4096, 2097152 // max_num_su)
    acc_geoms = [
        ("prod_L2_H256_E24", [prod_n, prod_n + 21], 256, 24, 16384),
        ("gen_L1_H128_E8", [4096], 128, 8, 512),
        ("gen_L4_H512_E16", [2048, 2053, 2063, 2069], 512, 16, 512),
    ]
    acc_cfgs = [
        ("fp8_col", torch.float8_e4m3fn, True),
        ("fp8_row", torch.float8_e4m3fn, False),
        ("bf16", torch.bfloat16, False),
    ]

    for gtag, epl, hidden, ept, max_t in acc_geoms:
        for cfg_name, dtype, col_sf in acc_cfgs:
            sf_packs = (hidden // 64) if dtype == torch.float8_e4m3fn else 0
            buf, _, _ = _make_buf(group, epl, hidden, max_t, ept, dtype, sf_packs)
            try:
                buf.set_config(epl, hidden, max_t, ept, dtype=dtype, num_sf_packs=sf_packs)
                inject_sp = gtag == "prod_L2_H256_E24"
                dst_u8, dsf, loc_st, glob_sf = _gen_domain_tables_cpu(
                    epl,
                    hidden,
                    dtype,
                    sf_packs,
                    domain_start,
                    num_su,
                    rank,
                    world,
                    seed=1000 + hidden,
                    inject_special=inject_sp,
                )
                buf.write(loc_st, sfs=glob_sf)
                del loc_st, glob_sf
                torch.npu.synchronize()
                dist.barrier(group)

                if gtag == "prod_L2_H256_E24":
                    case_list = [
                        ("T0_empty", 0, "uniform"),
                        ("T1_cross_host", 1, "cross_host_only"),
                        ("B1_T6_cross_host", 6, "cross_host_only"),
                        ("B16_T96_cross_host", 96, "cross_host_only"),
                        ("B22_T132_special_all_ranks", 132, "special_all_ranks"),
                        ("B64_T384_cross_host", 384, "cross_host_only"),
                        ("B64_T384_pad50_cross_host", 384, "pad50_cross_host"),
                        ("B64_T384_hotspot_remote", 384, "hotspot_remote_host"),
                        ("B64_T384_holes_50pct", 384, "holes_50pct"),
                        ("T64_all_holes", 64, "all_holes"),
                        ("Pre_1K_zipf1.1", 1024, "zipf_1.1"),
                        ("Pre_4K_cross_host", 4096, "cross_host_only"),
                        ("Pre_16K_uniform", 16384, "uniform"),
                    ]
                else:
                    case_list = [
                        ("T13_cross_host", 13, "cross_host_only"),
                        ("T133_holes_50pct", 133, "holes_50pct"),
                        ("T385_uniform", 385, "uniform"),
                    ]

                for ctag, t, pat in case_list:
                    idx_cpu = _gen_multinode_indices_cpu(
                        epl, t, ept, domain_start, num_su, rank, cross_host_ranks, pat, seed=5000 + t
                    )
                    r_ok, d_sha, sf_sha, r_errs = _verify_fetch_0ulp(
                        buf, idx_cpu, dst_u8, dsf, domain_start, epl, hidden, ept, dtype, sf_packs, col_sf
                    )
                    gathered: list[Any] = [None] * world
                    dist.all_gather_object(gathered, (rank, r_ok, d_sha, sf_sha, r_errs), group=group)
                    all_ok = all(g[1] for g in gathered)
                    if not all_ok:
                        acc_failures += 1
                    if rank == 0:
                        rec = {
                            "geom": gtag,
                            "cfg": cfg_name,
                            "case": ctag,
                            "T": t,
                            "pattern": pat,
                            "world": world,
                            "ranks_passed": f"{sum(g[1] for g in gathered)}/{world}",
                            "status": "PASS" if all_ok else "FAIL",
                            "rank0_data_sha": gathered[0][2],
                            "rank0_sf_sha": gathered[0][3],
                            "errors": [f"r{g[0]}:{g[4]}" for g in gathered if not g[1]][:5],
                        }
                        acc_results.append(rec)
                        print(
                            f"[ACC:{args.label}] {gtag:16s} {cfg_name:7s} {ctag:26s} | {rec['ranks_passed']} {rec['status']}",
                            flush=True,
                        )
            finally:
                buf.destroy()
                torch.npu.synchronize()
                torch.npu.empty_cache()
                dist.barrier(group)

    # =========================================================================
    # Stage 2: Multi-node DFX (OUTL, CONT, DETE, LIFECYCLE)
    # =========================================================================
    dfx_summary: dict[str, Any] = {"skipped": True}
    if not args.skip_dfx:
        dfx_summary = _run_multinode_dfx(
            group, rank, world, domain_start, num_su, cross_host_ranks, rounds=args.lifecycle_rounds
        )
        if rank == 0:
            print(f"[DFX:{args.label}] {json.dumps(dfx_summary)}", flush=True)

    # =========================================================================
    # Stage 3: Multi-node Cold-L2 & Hot-L2 Performance + MEMO
    # =========================================================================
    perf_results: list[dict[str, Any]] = []
    memo_results: list[dict[str, Any]] = []
    if not args.skip_perf:
        perf_epl = [524288, 524309]
        perf_hidden = 256
        perf_ept = 24
        perf_max_t = 16384
        l2_flush = torch.empty((256 * 1024 * 1024 // 4,), dtype=torch.int32, device="npu")
        local_prof_root = Path(tempfile.gettempdir()) / f"deepep_prof_mn_{args.label}_pid{os.getpid()}_r{rank}"
        shutil.rmtree(local_prof_root, ignore_errors=True)

        perf_shapes = [
            ("B1_T6_uniform", 6, "uniform"),
            ("B16_T96_uniform", 96, "uniform"),
            ("B22_T132_uniform", 132, "uniform"),
            ("B32_T192_uniform", 192, "uniform"),
            ("B64_T384_uniform", 384, "uniform"),
            ("B64_T384_cross_host", 384, "cross_host_only"),
            ("B64_T384_pad50", 384, "pad50_cross_host"),
            ("Pre_1K_uniform", 1024, "uniform"),
            ("Pre_4K_uniform", 4096, "uniform"),
            ("Pre_16K_uniform", 16384, "uniform"),
            ("Pre_16K_cross_host", 16384, "cross_host_only"),
            ("Pre_16K_zipf1.1", 16384, "zipf_1.1"),
        ]

        for cfg_name, dtype, col_sf in acc_cfgs:
            sf_packs = 4 if dtype == torch.float8_e4m3fn else 0
            use_fp8 = sf_packs > 0
            eb = torch.empty((), dtype=dtype).element_size()

            gc.collect()
            torch.npu.synchronize()
            torch.npu.empty_cache()
            dist.barrier(group)
            acl_pre = get_acl_used_bytes()
            buf, ng, nr = _make_buf(group, perf_epl, perf_hidden, perf_max_t, perf_ept, dtype, sf_packs)
            try:
                buf.set_config(perf_epl, perf_hidden, perf_max_t, perf_ept, dtype=dtype, num_sf_packs=sf_packs)
                torch.npu.synchronize()
                acl_delta_mib = round((get_acl_used_bytes() - acl_pre) / 1048576.0, 2)
                if rank == 0 and cfg_name in ("fp8_col", "bf16"):
                    mrec = {
                        "label": args.label,
                        "world": world,
                        "cfg": cfg_name,
                        "hint_total_mib": round((ng + nr) / 1048576.0, 2),
                        "acl_buf_delta_mib": acl_delta_mib,
                    }
                    memo_results.append(mrec)
                    print(
                        f"[MEMO:{args.label}] {cfg_name:7s} hint={mrec['hint_total_mib']:.1f}MiB acl_delta={acl_delta_mib:.1f}MiB",
                        flush=True,
                    )

                # Fill random tables directly on NPU (fast for 524K x 2 across 16-32 ranks)
                g_fill = torch.Generator(device="cpu").manual_seed(9900 + rank * 71 + sf_packs)
                local_st = [
                    torch.randint(1, 254, (n, perf_hidden * eb), generator=g_fill, dtype=torch.uint8)
                    .to("npu")
                    .view(dtype)
                    for n in perf_epl
                ]
                sfs = (
                    [
                        torch.randint(-30000, 30000, (world * n, sf_packs), generator=g_fill, dtype=torch.int16).to(
                            "npu"
                        )
                        for n in perf_epl
                    ]
                    if use_fp8
                    else None
                )
                buf.write(local_st, sfs=sfs)
                del local_st, sfs
                torch.npu.synchronize()
                dist.barrier(group)

                for stag, t, pat in perf_shapes:
                    data_bytes = len(perf_epl) * t * perf_ept * perf_hidden * eb
                    rot = [
                        _gen_multinode_indices_cpu(
                            perf_epl,
                            t,
                            perf_ept,
                            domain_start,
                            num_su,
                            rank,
                            cross_host_ranks,
                            pat,
                            seed=6000 + t + ri * 1009,
                        ).to("npu", non_blocking=False)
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

                    pdir_h = local_prof_root / f"{cfg_name}_{stag}_hot"
                    shutil.rmtree(pdir_h, ignore_errors=True)
                    hdurs, hpipes = run_hot_profiled_5_20(_op, pdir_h, group)
                    shutil.rmtree(pdir_h, ignore_errors=True)

                    pdir_c = local_prof_root / f"{cfg_name}_{stag}_cold"
                    shutil.rmtree(pdir_c, ignore_errors=True)
                    cdurs = run_cold_profiled(_op, l2_flush, pdir_c, group, rank, iters=15)
                    shutil.rmtree(pdir_c, ignore_errors=True)
                    del rot

                    gh: list[Any] = [None] * world
                    gc_: list[Any] = [None] * world
                    dist.all_gather_object(gh, (hdurs, hpipes), group=group)
                    dist.all_gather_object(gc_, cdurs, group=group)
                    if rank == 0:
                        h_rmax = sorted(max(v) for v in zip(*[g[0] for g in gh]))
                        c_rmax = sorted(max(v) for v in zip(*gc_))
                        h_mean = statistics.mean(h_rmax)
                        h_p50 = h_rmax[len(h_rmax) // 2]
                        c_trim = c_rmax[1:-1] if len(c_rmax) >= 5 else c_rmax
                        c_mean = statistics.mean(c_trim)
                        c_p50 = c_rmax[len(c_rmax) // 2]
                        mte2 = statistics.mean([g[1].get("aiv_mte2_ratio", 0.0) for g in gh])
                        prec = {
                            "label": args.label,
                            "world": world,
                            "hosts": len(unique_hosts),
                            "num_scaleup_ranks": num_su,
                            "cfg": cfg_name,
                            "shape": stag,
                            "T": t,
                            "pattern": pat,
                            "hot_mean_us": round(h_mean, 2),
                            "hot_p50_us": round(h_p50, 2),
                            "hot_gbps": round((data_bytes / 1e9) / (h_mean / 1e6), 2),
                            "hot_mte2": round(mte2, 4),
                            "cold_mean_us": round(c_mean, 2),
                            "cold_p50_us": round(c_p50, 2),
                            "cold_gbps": round((data_bytes / 1e9) / (c_mean / 1e6), 2),
                        }
                        perf_results.append(prec)
                        print(
                            f"[PERF:{args.label}] {cfg_name:7s} {stag:20s} | "
                            f"hot={prec['hot_mean_us']:7.2f}us (p50={prec['hot_p50_us']:7.2f}us mte2={prec['hot_mte2']:.2f}) | "
                            f"cold={prec['cold_mean_us']:7.2f}us (p50={prec['cold_p50_us']:7.2f}us {prec['cold_gbps']:6.2f}GB/s)",
                            flush=True,
                        )
                    dist.barrier(group)
            finally:
                buf.destroy()
                torch.npu.synchronize()
                torch.npu.empty_cache()
        shutil.rmtree(local_prof_root, ignore_errors=True)

    # =========================================================================
    # Write consolidated multi-node artifacts on rank 0
    # =========================================================================
    overall_ok = (acc_failures == 0) and (args.skip_dfx or bool(dfx_summary.get("overall_pass")))
    if rank == 0:
        summary = {
            "label": args.label,
            "world_size": world,
            "num_hosts": len(unique_hosts),
            "hosts": unique_hosts,
            "num_scaleout_ranks": num_so,
            "num_scaleup_ranks": num_su,
            "comm_backend": comm_backend,
            "has_cross_node_scaleup": has_cross_node_su,
            "accuracy_passed": len(acc_results) - acc_failures,
            "accuracy_total": len(acc_results),
            "dfx": dfx_summary,
            "memo": memo_results,
            "overall_pass": overall_ok,
            "topology_ranks": all_meta,
            "accuracy_rows": acc_results,
            "perf_rows": perf_results,
        }
        (args.out / f"multinode_summary_{args.label}.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        if acc_results:
            with (args.out / f"multinode_acc_{args.label}.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(acc_results[0].keys()))
                w.writeheader()
                w.writerows(acc_results)
        if perf_results:
            with (args.out / f"multinode_perf_{args.label}.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(perf_results[0].keys()))
                w.writeheader()
                w.writerows(perf_results)
        print(
            f"\n=== MULTINODE [{args.label}] ({len(unique_hosts)} hosts x {world // max(1, len(unique_hosts))}P = {world}P, "
            f"scaleup={num_su}) COMPLETE: ACC={len(acc_results) - acc_failures}/{len(acc_results)} | "
            f"DFX={'SKIP' if args.skip_dfx else ('PASS' if dfx_summary.get('overall_pass') else 'FAIL')} | "
            f"OVERALL={'PASS' if overall_ok else 'FAIL'} ===\n",
            flush=True,
        )

    dist.barrier(group)
    dist.destroy_process_group()
    if not overall_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
