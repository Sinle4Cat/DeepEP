#!/usr/bin/env python3
"""Deterministic shared Embedding + SF generator (analogous to weight_pool.py).

Generates identical per-rank local storage shards, global SF tables, and per-rank
int32 fetch indices deterministically from (case_id, seed, rank, world_size), so
CPU Golden (g), NPU Benchmark Official 1.1.0 (n), and NPU DUT Ours (o) receive
bit-for-bit identical inputs without multi-GB duplicate table dumps on disk.
"""

from __future__ import annotations

import hashlib
from typing import Any

import torch


DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float8_e4m3fn": torch.float8_e4m3fn,
    "fp8": torch.float8_e4m3fn,
}


def parse_case_params(case_cfg: dict[str, Any]) -> dict[str, Any]:
    imap = {it["name"]: it for it in case_cfg["inputs"]}
    num_layers, num_tokens, ept = imap["indices"]["shape"]
    st_cfg = imap["storages"]
    return {
        "case_id": int(case_cfg["id"]),
        "scene": str(case_cfg.get("scene", "")),
        "tag": str(case_cfg.get("tag", "")),
        "seed": int(case_cfg.get("default_seed", 42)),
        "world_size": int(case_cfg["world_size"]),
        "num_layers": int(num_layers),
        "num_tokens": int(num_tokens),
        "entries_per_token": int(ept),
        "entries_per_layer": [int(x) for x in imap["num_entries_per_layer"]["range_values"]],
        "hidden": int(imap["hidden"]["range_values"]),
        "num_max_tokens": int(imap["num_max_tokens"]["range_values"]),
        "num_sf_packs": int(imap["num_sf_packs"]["range_values"]),
        "col_major_sf": bool(imap["use_tma_aligned_col_major_sf"]["range_values"]),
        "dtype_str": str(st_cfg["dtype"]),
        "dtype": DTYPE_MAP[str(st_cfg["dtype"])],
        "value_dist": str(st_cfg.get("value_dist", "uniform")),
        "value_range": [float(x) for x in st_cfg.get("range_values", [-5.0, 5.0])],
        "special_mode": str(st_cfg.get("special_mode", "none")),
        "hole_ratio": float(imap["indices"].get("hole_ratio", 0.0)),
        "expected_error_msg": case_cfg.get("expected_error_msg"),
        "outl_mutation": str(imap["outl_mutation"]["range_values"]),
        "cont_mode": str(imap["cont_mode"]["range_values"]),
    }


def _gen_float_tensor_cpu(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    *,
    value_dist: str,
    value_range: list[float],
    special_mode: str,
    gen: torch.Generator,
) -> torch.Tensor:
    if value_dist == "normal":
        mean, std = float(value_range[0]), float(value_range[1])
        base = torch.randn(shape, generator=gen, dtype=torch.float32) * std + mean
    else:
        lo, hi = float(value_range[0]), float(value_range[1])
        base = torch.rand(shape, generator=gen, dtype=torch.float32) * (hi - lo) + lo

    if dtype == torch.float8_e4m3fn:
        if special_mode == "nan_inf_zero":
            # Raw byte patterns: 0x00 (+0), 0x80 (-0), 0x7f (NaN), 0xff (-NaN), 0x7e (+448), 0xfe (-448)
            raw = torch.randint(0, 256, shape, generator=gen, dtype=torch.uint8)
            raw[0, :8] = torch.tensor([0x00, 0x80, 0x7F, 0xFF, 0x7E, 0xFE, 0x01, 0x81], dtype=torch.uint8)
            return raw.view(torch.float8_e4m3fn)
        if special_mode == "extrema":
            raw = torch.randint(0, 256, shape, generator=gen, dtype=torch.uint8)
            raw[:, 0] = 0x7E  # +448 max finite E4M3FN
            raw[:, 1] = 0xFE  # -448 min finite E4M3FN
            raw[:, 2] = 0x01  # min positive subnormal
            raw[:, 3] = 0x7F  # NaN
            return raw.view(torch.float8_e4m3fn)
        # Keep regular FP8 finite values derived from float distribution in [-5,5] or small domain
        return base.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

    # bfloat16
    out = base.to(torch.bfloat16)
    if special_mode == "nan_inf_zero":
        out[0, 0] = float("nan")
        out[0, 1] = float("inf")
        out[0, 2] = float("-inf")
        out[0, 3] = 0.0
        out[0, 4] = -0.0
        out[0, 5] = torch.finfo(torch.bfloat16).max
        out[0, 6] = torch.finfo(torch.bfloat16).min
        out[0, 7] = torch.finfo(torch.bfloat16).tiny
    elif special_mode == "extrema":
        out[:, 0] = torch.finfo(torch.bfloat16).max
        out[:, 1] = torch.finfo(torch.bfloat16).min
        out[:, 2] = float("inf")
        out[:, 3] = float("-inf")
        out[:, 4] = float("nan")
        out[:, 5] = -0.0
    return out


def generate_rank_shard_cpu(
    params: dict[str, Any], rank: int, *, pool_key_seed: int | None = None
) -> tuple[list[torch.Tensor], list[torch.Tensor] | None]:
    """Generate deterministic local storage shard & local SF shard for a single rank."""
    base_seed = pool_key_seed if pool_key_seed is not None else params["seed"]
    use_fp8 = params["num_sf_packs"] > 0
    local_storages: list[torch.Tensor] = []
    local_sfs: list[torch.Tensor] | None = [] if use_fp8 else None
    for li, n in enumerate(params["entries_per_layer"]):
        g = torch.Generator(device="cpu")
        g.manual_seed(base_seed * 1009 + li * 97 + rank * 13 + 7)
        st = _gen_float_tensor_cpu(
            (n, params["hidden"]),
            params["dtype"],
            value_dist=params["value_dist"],
            value_range=params["value_range"],
            special_mode=params["special_mode"],
            gen=g,
        )
        local_storages.append(st)
        if use_fp8 and local_sfs is not None:
            sf = torch.randint(-30000, 30000, (n, params["num_sf_packs"]), generator=g, dtype=torch.int16)
            if params["special_mode"] in ("nan_inf_zero", "extrema"):
                sf[0, :] = torch.tensor([-32768, 32767, 0, -1][: params["num_sf_packs"]], dtype=torch.int16)
            local_sfs.append(sf)
    return local_storages, local_sfs


def generate_rank_indices_cpu(params: dict[str, Any], rank: int) -> torch.Tensor:
    """Generate deterministic [L, T, E] int32 indices for `rank` across all world_size ranks."""
    world = params["world_size"]
    t = params["num_tokens"]
    ept = params["entries_per_token"]
    hole_ratio = params["hole_ratio"]
    per_layer = []
    for li, n in enumerate(params["entries_per_layer"]):
        g = torch.Generator(device="cpu")
        g.manual_seed(params["seed"] * 7919 + li * 131 + rank * 37 + 19)
        if t == 0:
            idx = torch.empty((0, ept), dtype=torch.int32)
        else:
            idx = torch.randint(0, world * n, (t, ept), generator=g, dtype=torch.int32)
            # Ensure cross-rank boundary indices and row-0 special rows are always hit in SPEC
            if params["special_mode"] in ("nan_inf_zero", "extrema"):
                for rr in range(min(world, ept)):
                    idx[0, rr] = rr * n  # hits rank rr row 0 (injected NaN/Inf/extrema)
            if hole_ratio >= 1.0:
                idx.fill_(-1)
            elif hole_ratio > 0.0:
                mask = torch.rand((t, ept), generator=g) < hole_ratio
                idx[mask] = -1
        per_layer.append(idx)
    return torch.stack(per_layer, dim=0).contiguous()


def buffer_group_key(params: dict[str, Any]) -> tuple[Any, ...]:
    """Group cases that share identical UBMEM layout and embedding pool contents."""
    return (
        params["world_size"],
        params["dtype_str"],
        params["num_sf_packs"],
        params["hidden"],
        params["entries_per_token"],
        tuple(params["entries_per_layer"]),
        params["num_max_tokens"],
        params["value_dist"],
        tuple(params["value_range"]),
        params["special_mode"],
    )


def pool_seed_for_key(key: tuple[Any, ...]) -> int:
    """Deterministic seed shared by CPU Golden (g), Official Benchmark (n), and DUT (o)."""
    digest = hashlib.sha256(repr(key).encode("utf-8")).hexdigest()
    return (int(digest[:8], 16) % 900000) + 100000
