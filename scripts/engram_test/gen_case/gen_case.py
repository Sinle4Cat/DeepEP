#!/usr/bin/env python3
"""ATK-style JSON case generator for multi-card dist EngramBuffer L2 acceptance.

Aligned with Mega_Moe/atk/NEW_Run_Mega_Moe/gen_case/gen_case.py:
Generates frozen per-scene ATK JSON suites (SMK, ACCU, ACCU_UN, ACCU_ND, SPEC,
OUTL, CONT, UPB, DETE) with explicit standard.acc (cv_fused_double_benchmark +
0-ULP bitwise exact), perf/mem standards, and deterministic seeds.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any


CV_FUSED_STANDARD = {
    "acc": {
        "cv_fused_double_benchmark": {
            "max_re_ratio": 5,
            "avg_re_ratio": 1.5,
            "root_mean_squared_ratio": 1.5,
            "number_count_radio": 2,
            "exact_bitwise_0ulp": True,
        }
    },
    "perf": [1.0, 1.0],
    "mem": 1.0,
}

SPEC_STANDARD = {
    "acc": {
        "equal": {
            "exact_bitwise_0ulp": True,
            "preserve_special_bits": True,
        }
    },
    "perf": "not_key",
}


def _make_case(
    case_id: int,
    scene: str,
    *,
    world_size: int,
    dtype: str,
    num_sf_packs: int,
    col_major_sf: bool,
    num_tokens: int,
    entries_per_token: int,
    hidden: int,
    entries_per_layer: list[int],
    num_max_tokens: int,
    value_dist: str = "uniform",
    value_range: list[float] | None = None,
    hole_ratio: float = 0.0,
    special_mode: str = "none",
    expected_error_msg: str | None = None,
    outl_mutation: str | None = None,
    cont_mode: str | None = None,
    seed: int = 42,
    tag: str = "",
) -> dict[str, Any]:
    if value_range is None:
        value_range = [-5.0, 5.0]
    num_layers = len(entries_per_layer)
    return {
        "id": case_id,
        "scene": scene,
        "tag": tag,
        "default_seed": seed,
        "name": "deep_ep.EngramBuffer.fetch",
        "aclnn_name": None,
        "version": "v2.1",
        "expected_error_msg": expected_error_msg,
        "api": "pytorch",
        "api_type": "engram_fetch",
        "dist_api_type": "engram_fetch",
        "backward": False,
        "world_size": world_size,
        "standard": SPEC_STANDARD if scene in ("SPEC", "OUTL", "CONT") else CV_FUSED_STANDARD,
        "inputs": [
            {
                "name": "indices",
                "type": "tensor",
                "dtype": "int32",
                "shape": [num_layers, num_tokens, entries_per_token],
                "range_values": [0, max(entries_per_layer) * world_size - 1],
                "hole_ratio": hole_ratio,
            },
            {
                "name": "storages",
                "type": "tensors",
                "dtype": dtype,
                "shape": [[n, hidden] for n in entries_per_layer],
                "value_dist": value_dist,
                "range_values": value_range,
                "special_mode": special_mode,
            },
            {
                "name": "num_entries_per_layer",
                "type": "attrs",
                "dtype": "int",
                "range_values": entries_per_layer,
            },
            {"name": "hidden", "type": "attr", "dtype": "int", "range_values": hidden},
            {"name": "num_max_tokens", "type": "attr", "dtype": "int", "range_values": num_max_tokens},
            {"name": "num_entries_per_token", "type": "attr", "dtype": "int", "range_values": entries_per_token},
            {"name": "num_sf_packs", "type": "attr", "dtype": "int", "range_values": num_sf_packs},
            {"name": "use_tma_aligned_col_major_sf", "type": "attr", "dtype": "bool", "range_values": col_major_sf},
            {"name": "outl_mutation", "type": "attr", "dtype": "str", "range_values": outl_mutation or ""},
            {"name": "cont_mode", "type": "attr", "dtype": "str", "range_values": cont_mode or ""},
        ],
    }


def build_smk(world_size: int) -> list[dict[str, Any]]:
    """SMK (27 cases): Full A5 Decode MTP=6 (6 key points) + Prefill (1K/4K/16K) x 3 configs."""
    cases = []
    cid = 0
    tokens = [
        (6, "decode_mtp6_B1"),
        (96, "decode_mtp6_B16"),
        (132, "decode_mtp6_B22"),
        (192, "decode_mtp6_B32"),
        (288, "decode_mtp6_B48"),
        (384, "decode_mtp6_B64"),
        (1024, "prefill_1k"),
        (4096, "prefill_4k"),
        (16384, "prefill_16k"),
    ]
    cfgs = [
        ("fp8_col", "float8_e4m3fn", 4, True),
        ("fp8_row", "float8_e4m3fn", 4, False),
        ("bf16", "bfloat16", 0, False),
    ]
    for cfg_name, dtype, sf_packs, col_sf in cfgs:
        for t, ttag in tokens:
            cases.append(
                _make_case(
                    cid,
                    "SMK",
                    world_size=world_size,
                    dtype=dtype,
                    num_sf_packs=sf_packs,
                    col_major_sf=col_sf,
                    num_tokens=t,
                    entries_per_token=24,
                    hidden=256,
                    entries_per_layer=[524288, 524309],
                    num_max_tokens=16384,
                    value_dist="uniform",
                    value_range=[-5.0, 5.0],
                    hole_ratio=0.0,
                    seed=1000 + cid,
                    tag=f"{cfg_name}_{ttag}",
                )
            )
            cid += 1
    return cases


def build_accu(world_size: int) -> list[dict[str, Any]]:
    """ACCU (60 cases): Generalized random geometry, non-aligned T, diverse E/H/L, uneven entries, holes."""
    rng = random.Random(20261221)
    cases = []
    cid = 0
    # 3 diverse buffer geometries (L=1,2,4; H=128,256,512; E=8,16,24) x 20 cases per config = 60 cases
    geoms = [
        ("L1_H128_E8", [2048], 128, 8, 512, [1, 3, 7, 33, 65, 131, 257]),
        ("L2_H256_E24", [8192, 8213], 256, 24, 1024, [2, 13, 64, 97, 133, 289, 513]),
        ("L4_H512_E16", [1024, 1031, 1039, 1049], 512, 16, 512, [4, 24, 65, 132, 256, 385]),
    ]
    cfgs = [
        ("fp8_col", "float8_e4m3fn", True),
        ("fp8_row", "float8_e4m3fn", False),
        ("bf16", "bfloat16", False),
    ]
    for cfg_name, dtype, col_sf in cfgs:
        for gtag, epl, hidden, ept, max_t, t_choices in geoms:
            sf_packs = (hidden // 64) if dtype == "float8_e4m3fn" else 0
            for idx_i, t_val in enumerate(t_choices):
                if idx_i in (2, 4):
                    t_use = max(1, min(max_t, t_val + rng.randint(-2, 3)))
                else:
                    t_use = t_val
                hole_r = 0.15 if (idx_i % 2 == 1) else 0.0
                cases.append(
                    _make_case(
                        cid,
                        "ACCU",
                        world_size=world_size,
                        dtype=dtype,
                        num_sf_packs=sf_packs,
                        col_major_sf=col_sf,
                        num_tokens=t_use,
                        entries_per_token=ept,
                        hidden=hidden,
                        entries_per_layer=epl,
                        num_max_tokens=max_t,
                        value_dist="uniform",
                        value_range=[-5.0, 5.0],
                        hole_ratio=hole_r,
                        seed=2000 + cid,
                        tag=f"{cfg_name}_{gtag}_T{t_use}_h{int(hole_r * 100)}",
                    )
                )
                cid += 1
    return cases


def build_small_domain(world_size: int, scene: str) -> list[dict[str, Any]]:
    """ACCU_UN ([-0.001, 0.001]) or ACCU_ND (N(0, 0.001^2)): 12 cases each."""
    cases = []
    cid = 0
    is_nd = scene == "ACCU_ND"
    cfgs = [
        ("fp8_col", "float8_e4m3fn", 4, True),
        ("fp8_row", "float8_e4m3fn", 4, False),
        ("bf16", "bfloat16", 0, False),
    ]
    t_list = [6, 96, 192, 384]
    for cfg_name, dtype, sf_packs, col_sf in cfgs:
        for t in t_list:
            cases.append(
                _make_case(
                    cid,
                    scene,
                    world_size=world_size,
                    dtype=dtype,
                    num_sf_packs=sf_packs,
                    col_major_sf=col_sf,
                    num_tokens=t,
                    entries_per_token=24,
                    hidden=256,
                    entries_per_layer=[16384, 16411],
                    num_max_tokens=1024,
                    value_dist="normal" if is_nd else "uniform",
                    value_range=[0.0, 0.001] if is_nd else [-0.001, 0.001],
                    hole_ratio=0.05 if t == 192 else 0.0,
                    seed=(3000 if not is_nd else 4000) + cid,
                    tag=f"{cfg_name}_T{t}",
                )
            )
            cid += 1
    return cases


def build_spec(world_size: int) -> list[dict[str, Any]]:
    """SPEC (15 cases): T=0 empty, all -1 holes, mixed holes, NaN/Inf/-0/max finite bit preservation."""
    cases = []
    cid = 0
    cfgs = [
        ("fp8_col", "float8_e4m3fn", 4, True),
        ("fp8_row", "float8_e4m3fn", 4, False),
        ("bf16", "bfloat16", 0, False),
    ]
    modes = [
        ("empty_T0", 0, 0.0, "none"),
        ("all_holes", 24, 1.0, "none"),
        ("mixed_holes_50pct", 96, 0.5, "none"),
        ("special_nan_inf_zero", 64, 0.0, "nan_inf_zero"),
        ("special_extrema_holes", 132, 0.25, "extrema"),
    ]
    for cfg_name, dtype, sf_packs, col_sf in cfgs:
        for mtag, t, hr, smode in modes:
            cases.append(
                _make_case(
                    cid,
                    "SPEC",
                    world_size=world_size,
                    dtype=dtype,
                    num_sf_packs=sf_packs,
                    col_major_sf=col_sf,
                    num_tokens=t,
                    entries_per_token=24,
                    hidden=256,
                    entries_per_layer=[4096, 4111],
                    num_max_tokens=512,
                    value_dist="uniform",
                    value_range=[-5.0, 5.0],
                    hole_ratio=hr,
                    special_mode=smode,
                    seed=5000 + cid,
                    tag=f"{cfg_name}_{mtag}",
                )
            )
            cid += 1
    return cases


def build_outl(world_size: int) -> list[dict[str, Any]]:
    """OUTL (12 cases): Illegal parameter single-constraint rejection + post-error recovery."""
    specs = [
        ("indices_wrong_dtype_int64", "bfloat16", 0, False, "int32"),
        ("indices_wrong_rank_2d", "bfloat16", 0, False, "3D"),
        ("indices_wrong_layers", "bfloat16", 0, False, "layer"),
        ("indices_exceed_max_tokens", "bfloat16", 0, False, "num_max_tokens"),
        ("indices_wrong_ept", "bfloat16", 0, False, "entries_per_token"),
        ("indices_cpu_device", "bfloat16", 0, False, "npu"),
        ("fetch_nonzero_num_qps", "bfloat16", 0, False, "NotImplemented"),
        ("fetch_before_set_config", "bfloat16", 0, False, "set_config"),
        ("fetch_after_destroy", "bfloat16", 0, False, "destroy"),
        ("set_config_unsupported_dtype_fp32", "bfloat16", 0, False, "Unsupported"),
        ("set_config_fp8_zero_sf", "float8_e4m3fn", 4, True, "num_sf_packs"),
        ("write_missing_sfs_for_fp8", "float8_e4m3fn", 4, True, "SF"),
    ]
    cases = []
    for cid, (mut, dtype, sf_packs, col_sf, err_pat) in enumerate(specs):
        cases.append(
            _make_case(
                cid,
                "OUTL",
                world_size=world_size,
                dtype=dtype,
                num_sf_packs=sf_packs,
                col_major_sf=col_sf,
                num_tokens=16,
                entries_per_token=24,
                hidden=256,
                entries_per_layer=[1024, 1024],
                num_max_tokens=128,
                expected_error_msg=err_pat,
                outl_mutation=mut,
                seed=6000 + cid,
                tag=mut,
            )
        )
    return cases


def build_cont(world_size: int) -> list[dict[str, Any]]:
    """CONT (9 cases): Real non-contiguous views (slice/transpose/offset) rejection contract."""
    specs = [
        ("indices_slice_step2_bf16", "bfloat16", 0, False, "indices_slice_step2"),
        ("indices_transpose_bf16", "bfloat16", 0, False, "indices_transpose"),
        ("indices_slice_step2_fp8_col", "float8_e4m3fn", 4, True, "indices_slice_step2"),
        ("indices_transpose_fp8_col", "float8_e4m3fn", 4, True, "indices_transpose"),
        ("indices_slice_step2_fp8_row", "float8_e4m3fn", 4, False, "indices_slice_step2"),
        ("storage_slice_step2_bf16", "bfloat16", 0, False, "storage_slice_step2"),
        ("storage_transpose_bf16", "bfloat16", 0, False, "storage_transpose"),
        ("storage_slice_step2_fp8", "float8_e4m3fn", 4, True, "storage_slice_step2"),
        ("sf_slice_step2_fp8", "float8_e4m3fn", 4, True, "sf_slice_step2"),
    ]
    cases = []
    for cid, (tag, dtype, sf_packs, col_sf, cmode) in enumerate(specs):
        cases.append(
            _make_case(
                cid,
                "CONT",
                world_size=world_size,
                dtype=dtype,
                num_sf_packs=sf_packs,
                col_major_sf=col_sf,
                num_tokens=16,
                entries_per_token=24,
                hidden=256,
                entries_per_layer=[1024, 1024],
                num_max_tokens=128,
                expected_error_msg="contiguous",
                cont_mode=cmode,
                seed=7000 + cid,
                tag=tag,
            )
        )
    return cases


def build_upb(world_size: int) -> list[dict[str, Any]]:
    """UPB (6 cases): Large-scale legal upper bounds on 4P (16K tokens, large H=512, L=4, 1M entries)."""
    specs = [
        ("upb_fp8_col_16k_prod", "float8_e4m3fn", 4, True, 16384, 24, 256, [524288, 524309], 16384),
        ("upb_fp8_row_16k_prod", "float8_e4m3fn", 4, False, 16384, 24, 256, [524288, 524309], 16384),
        ("upb_bf16_16k_prod", "bfloat16", 0, False, 16384, 24, 256, [524288, 524309], 16384),
        ("upb_bf16_large_table_1M", "bfloat16", 0, False, 4096, 24, 256, [1048576, 1048576], 4096),
        ("upb_fp8_col_H512_8k", "float8_e4m3fn", 8, True, 8192, 24, 512, [262144, 262144], 8192),
        ("upb_fp8_col_L4_4k", "float8_e4m3fn", 4, True, 4096, 24, 256, [131072, 131072, 131072, 131072], 4096),
    ]
    cases = []
    for cid, (tag, dtype, sf_packs, col_sf, t, ept, h, epl, max_t) in enumerate(specs):
        cases.append(
            _make_case(
                cid,
                "UPB",
                world_size=world_size,
                dtype=dtype,
                num_sf_packs=sf_packs,
                col_major_sf=col_sf,
                num_tokens=t,
                entries_per_token=ept,
                hidden=h,
                entries_per_layer=epl,
                num_max_tokens=max_t,
                value_dist="uniform",
                value_range=[-5.0, 5.0],
                seed=8000 + cid,
                tag=tag,
            )
        )
    return cases


def build_dete(world_size: int) -> list[dict[str, Any]]:
    """DETE (9 cases): 3-round bitwise determinism across Decode MTP=6 + Prefill 16K x 3 configs."""
    cases = []
    cid = 0
    cfgs = [
        ("fp8_col", "float8_e4m3fn", 4, True),
        ("fp8_row", "float8_e4m3fn", 4, False),
        ("bf16", "bfloat16", 0, False),
    ]
    for cfg_name, dtype, sf_packs, col_sf in cfgs:
        for t in (132, 384, 16384):
            cases.append(
                _make_case(
                    cid,
                    "DETE",
                    world_size=world_size,
                    dtype=dtype,
                    num_sf_packs=sf_packs,
                    col_major_sf=col_sf,
                    num_tokens=t,
                    entries_per_token=24,
                    hidden=256,
                    entries_per_layer=[524288, 524309],
                    num_max_tokens=16384,
                    hole_ratio=0.1 if t == 132 else 0.0,
                    seed=9000 + cid,
                    tag=f"{cfg_name}_T{t}",
                )
            )
            cid += 1
    return cases


def generate_all(out_dir: Path, world_size: int) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    builders = {
        "SMK": lambda: build_smk(world_size),
        "ACCU": lambda: build_accu(world_size),
        "ACCU_UN": lambda: build_small_domain(world_size, "ACCU_UN"),
        "ACCU_ND": lambda: build_small_domain(world_size, "ACCU_ND"),
        "SPEC": lambda: build_spec(world_size),
        "OUTL": lambda: build_outl(world_size),
        "CONT": lambda: build_cont(world_size),
        "UPB": lambda: build_upb(world_size),
        "DETE": lambda: build_dete(world_size),
    }
    counts = {}
    for scene, fn in builders.items():
        data = fn()
        p = out_dir / f"engram_fetch_{scene}.json"
        p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        counts[scene] = len(data)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate ATK-style multi-card dist EngramBuffer L2 JSON cases")
    parser.add_argument("-o", "--out_dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("-w", "--world_size", type=int, default=4)
    args = parser.parse_args()
    counts = generate_all(args.out_dir, args.world_size)
    print(f"Generated L2 suites (world_size={args.world_size}) in {args.out_dir}: {counts}")


if __name__ == "__main__":
    main()
