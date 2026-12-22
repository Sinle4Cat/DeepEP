#!/usr/bin/env python3
"""ATK-standard 2100-case (700 per legal dtype/layout config) Precision Generalization Generator.

Generates `engram_fetch_ACCU_GEN.json` with EXACTLY:
  - 700 cases for `float8_e4m3fn` + col-major SF (`use_tma_aligned_col_major_sf=True`)
  - 700 cases for `float8_e4m3fn` + row-major SF (`use_tma_aligned_col_major_sf=False`)
  - 700 cases for `bfloat16` (`num_sf_packs=0`)
  Total = 2,100 frozen cases (8,400 rank-cases on 4P), all with default `[-5.0, 5.0]` value range.

White-box kernel branch coverage across 14 diverse geometries (50 cases/geom/config = 700/config):
  G01: L=1, E=1 (< kBatch), H_bytes=32B, prime N_l, sf_packs=1, L*E<16 (R10 fallback + idle cores)
  G02: L=1, E=3 (< kBatch), H_bytes=48B (non-32B aligned -> kHiddenContiguousInUb=false, kBatch=1), sf_packs=2
  G03: L=2, E=4 (< kBatch), H_bytes=80B (non-32B aligned -> kBatch=1), unequal prime N_l, odd sf_packs=3
  G04: L=2, E=8 (== kBatch), H_bytes=128B, L*E=16 (exact lower bound of ColSf fast path), sf_packs=2
  G05: L=2, E=12, H_bytes=192B (non-pow2), odd sf_packs=3, L*E=24 <= AIV
  G06: L=2, E=24, H_bytes=256B (production FP8), sf_packs=4 (packed 64b transpose), L*E=48 <= AIV (F2-1/F4-small/F4-decode/R10)
  G07: L=2, E=24, H_bytes=512B (production BF16), sf_packs=8 (dual 64b transpose), L*E=48 <= AIV
  G08: L=3 (odd L), E=16, H_bytes=384B (non-pow2), uneven layers, sf_packs=6, L*E=48 <= AIV
  G09: L=3, E=32, H_bytes=256B, L*E=96 > AIV (F2 my_tasks>=2 ping-pong + cross-layer boundary + decode fallback)
  G10: L=4, E=24, H_bytes=256B, L*E=96 > AIV (F2 multi-layer idx reload + 4-layer uneven prime div_layer_entries)
  G11: L=2, E=64 (exact upper bound of ColSf fast path), H_bytes=256B, L*E=128 > AIV, clamped kColTokChunk
  G12: L=1, E=96 (> 64 -> forces R10 strided SF for all T including T=1..8), H_bytes=256B, sf_packs=4
  G13: L=2, E=16, H_bytes=1024B, sf_packs=16 (exact upper bound of ColSf fast path), kEntryUbBytes=1056B
  G14: L=1, E=16, H_bytes=4096B, sf_packs=32 (> 16 -> R10 + kEntryUbBytes=4160B -> odd kBatch=3)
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
    "perf": "not_key",
    "mem": "not_key",
}

# 14 white-box geometries covering all compile-time & runtime dispatch paths
# Tuple: (gtag, entries_per_layer, hidden_bytes, fp8_sf_packs, ept, max_tokens, branches)
GEOMETRIES: list[tuple[str, list[int], int, int, int, int, list[str]]] = [
    ("G01_L1_E1_H32B_prime", [257], 32, 1, 1, 256, ["R10_E_lt_kBatch", "sf_generic_1", "idle_cores", "prime_Nl"]),
    ("G02_L1_E3_H48B_unalign", [521], 48, 2, 3, 256, ["unaligned_hidden_kBatch1", "R10_E_lt_kBatch", "sf_generic_2"]),
    (
        "G03_L2_E4_H80B_unalign",
        [509, 523],
        80,
        3,
        4,
        256,
        ["unaligned_hidden_kBatch1", "unequal_prime_Nl", "sf_generic_3"],
    ),
    (
        "G04_L2_E8_H128B_colMin",
        [1024, 1031],
        128,
        2,
        8,
        512,
        ["ColSf_LE16_min", "E_eq_kBatch", "F2_t1", "F4_small", "F4_decode", "R10"],
    ),
    (
        "G05_L2_E12_H192B_sf3",
        [1511, 2048],
        192,
        3,
        12,
        512,
        ["ColSf_sf3", "nonpow2_H", "F2_t1", "F4_small", "F4_decode", "R10"],
    ),
    (
        "G06_L2_E24_H256B_prod",
        [4096, 4111],
        256,
        4,
        24,
        1024,
        ["prod_fp8", "ColSf_sf4_64b", "F2_t1", "F4_small", "F4_decode", "R10"],
    ),
    (
        "G07_L2_E24_H512B_sf8",
        [2048, 2063],
        512,
        8,
        24,
        512,
        ["prod_bf16", "ColSf_sf8_128b", "F2_t1", "F4_small", "F4_decode", "R10"],
    ),
    (
        "G08_L3_E16_H384B_oddL",
        [769, 1024, 1277],
        384,
        6,
        16,
        512,
        ["odd_L3", "nonpow2_H", "ColSf_sf6", "F2_t1", "F4_small", "F4_decode"],
    ),
    (
        "G09_L3_E32_H256B_mt2",
        [1024, 1033, 1039],
        256,
        4,
        32,
        512,
        ["F2_my_tasks_ge2", "boundary_layer_switch", "decode_R10_fallback"],
    ),
    (
        "G10_L4_E24_H256B_L4mt2",
        [512, 521, 541, 557],
        256,
        4,
        24,
        512,
        ["L4_uneven_prime", "F2_my_tasks_ge2", "multi_layer_idx_reload"],
    ),
    (
        "G11_L2_E64_H256B_E64",
        [1024, 1031],
        256,
        4,
        64,
        256,
        ["ColSf_E64_max", "clamped_kColTokChunk", "F2_my_tasks_ge2"],
    ),
    ("G12_L1_E96_H256B_Egt64", [1024], 256, 4, 96, 256, ["E_gt_64_force_R10_strided_sf"]),
    (
        "G13_L2_E16_H1024B_sf16",
        [512, 521],
        1024,
        16,
        16,
        256,
        ["ColSf_sf16_max", "large_entry_1056B", "F2_t1", "F4_small", "F4_decode"],
    ),
    ("G14_L1_E16_H4096B_kB3", [512], 4096, 32, 16, 128, ["sf_gt_16_force_R10", "large_entry_4160B", "odd_kBatch_3"]),
]

# 50 curated + randomized (T, hole_mode, access_pattern) specs per geometry = 700 per config!
# Every critical token boundary, hole pattern (including run_start%16 != 0), and 4P rank routing pattern.
CURATED_T_AND_PATTERNS: list[tuple[int, str, str]] = [
    # 0..10: Tiny / F2 (1 <= T <= kBatch) + T=0 empty + hole/alignment corners
    (0, "none", "uniform"),
    (1, "none", "uniform"),
    (1, "all_holes", "uniform"),
    (2, "alt_holes", "all_remote"),
    (3, "h15", "hotspot_r0"),
    (4, "none", "all_local"),
    (5, "h50_odd_run", "uniform"),
    (6, "none", "uniform"),
    (6, "h35_neg_sentinels", "boundary_edges"),
    (7, "h50_odd_run", "all_remote"),
    (8, "none", "uniform"),
    # 11..24: F4 col_sf_small_t (kBatch < T <= 64) + 16-pack alignment boundaries
    (9, "none", "uniform"),
    (9, "h50_odd_run", "all_remote"),
    (13, "h15", "hotspot_r0"),
    (15, "h50_odd_run", "uniform"),
    (16, "none", "boundary_edges"),
    (17, "h50_odd_run", "uniform"),
    (23, "h35_neg_sentinels", "all_local"),
    (24, "none", "all_remote"),
    (31, "h50_odd_run", "uniform"),
    (32, "none", "uniform"),
    (33, "h15", "boundary_edges"),
    (48, "all_holes", "uniform"),
    (55, "h90_sparse", "all_remote"),
    (63, "h50_odd_run", "uniform"),
    (64, "none", "uniform"),
    # 26..36: F4 col_sf_decode_t (64 < T <= 132) + multi-chunk & wave edges
    (65, "none", "uniform"),
    (65, "h50_odd_run", "all_remote"),
    (72, "h15", "hotspot_r0"),
    (96, "none", "uniform"),
    (96, "h35_neg_sentinels", "boundary_edges"),
    (112, "h50_odd_run", "all_local"),
    (127, "h15", "uniform"),
    (128, "none", "all_remote"),
    (129, "h50_odd_run", "uniform"),
    (132, "none", "uniform"),
    (132, "h50_odd_run", "boundary_edges"),
    # 37..44: R10 fall-through (T > 132) & large multi-wave boundaries
    (133, "none", "uniform"),
    (144, "h15", "all_remote"),
    (192, "none", "uniform"),
    (192, "h50_odd_run", "hotspot_r0"),
    (224, "h35_neg_sentinels", "boundary_edges"),
    (255, "h15", "uniform"),
    (256, "none", "all_remote"),
    (257, "h50_odd_run", "uniform"),
]
# Plus 5 deterministic pseudo-random (T, hole_mode, access_pattern) draws per geometry -> total 50/geom!

HOLE_MODES = ["none", "h05", "h15", "h35_neg_sentinels", "h50_odd_run", "alt_holes", "h90_sparse", "all_holes"]
ACCESS_PATTERNS = ["uniform", "all_local", "all_remote", "hotspot_r0", "boundary_edges"]


def _clamp_t(t_raw: int, max_t: int, rng: random.Random) -> int:
    if t_raw <= max_t:
        return t_raw
    # Map large T cleanly into upper half of [1, max_t] without collapsing duplicates
    lo = max(1, max_t // 2)
    return rng.randint(lo, max_t)


def build_accu_gen(world_size: int) -> list[dict[str, Any]]:
    assert len(GEOMETRIES) == 14
    assert len(CURATED_T_AND_PATTERNS) == 45
    rng = random.Random(2026122104)

    configs = [
        ("fp8_col", "float8_e4m3fn", True),
        ("fp8_row", "float8_e4m3fn", False),
        ("bf16", "bfloat16", False),
    ]

    cases: list[dict[str, Any]] = []
    cid = 0
    for cfg_name, dtype, col_sf in configs:
        elem_size = 1 if dtype == "float8_e4m3fn" else 2
        for gtag, epl, hidden_bytes, fp8_sf_packs, ept, max_t, branches in GEOMETRIES:
            assert hidden_bytes % elem_size == 0
            hidden = hidden_bytes // elem_size
            sf_packs = fp8_sf_packs if dtype == "float8_e4m3fn" else 0
            geom_specs = list(CURATED_T_AND_PATTERNS)
            # Add 5 diverse random draws per geometry -> exactly 50 cases/geom -> 700/config
            for r_i in range(5):
                if r_i == 0:
                    rt = max_t  # exact num_max_tokens boundary
                elif r_i == 1:
                    rt = max(1, max_t - 1)  # max_t - 1 boundary
                else:
                    rt = rng.randint(1, max_t)
                rh = rng.choice(HOLE_MODES)
                ra = rng.choice(ACCESS_PATTERNS)
                geom_specs.append((rt, rh, ra))
            assert len(geom_specs) == 50

            for local_i, (t_raw, hole_mode, access_pat) in enumerate(geom_specs):
                t_val = _clamp_t(t_raw, max_t, rng)
                cases.append(
                    {
                        "id": cid,
                        "scene": "ACCU_GEN",
                        "tag": f"{cfg_name}_{gtag}_c{local_i:02d}_T{t_val}_{hole_mode}_{access_pat}",
                        "geom_tag": gtag,
                        "config_key": cfg_name,
                        "branches": branches,
                        "default_seed": 20000 + cid,
                        "name": "deep_ep.EngramBuffer.fetch",
                        "aclnn_name": None,
                        "version": "v2.1",
                        "api": "pytorch",
                        "api_type": "engram_fetch",
                        "dist_api_type": "engram_fetch",
                        "backward": False,
                        "world_size": world_size,
                        "standard": CV_FUSED_STANDARD,
                        "inputs": [
                            {
                                "name": "indices",
                                "type": "tensor",
                                "dtype": "int32",
                                "shape": [len(epl), t_val, ept],
                                "range_values": [0, max(epl) * world_size - 1],
                                "hole_mode": hole_mode,
                                "access_pattern": access_pat,
                            },
                            {
                                "name": "storages",
                                "type": "tensors",
                                "dtype": dtype,
                                "shape": [[n, hidden] for n in epl],
                                "value_dist": "uniform",
                                "range_values": [-5.0, 5.0],
                                "special_mode": "none",
                            },
                            {"name": "num_entries_per_layer", "type": "attrs", "dtype": "int", "range_values": epl},
                            {"name": "hidden", "type": "attr", "dtype": "int", "range_values": hidden},
                            {"name": "num_max_tokens", "type": "attr", "dtype": "int", "range_values": max_t},
                            {"name": "num_entries_per_token", "type": "attr", "dtype": "int", "range_values": ept},
                            {"name": "num_sf_packs", "type": "attr", "dtype": "int", "range_values": sf_packs},
                            {
                                "name": "use_tma_aligned_col_major_sf",
                                "type": "attr",
                                "dtype": "bool",
                                "range_values": col_sf,
                            },
                        ],
                    }
                )
                cid += 1

    # Verify exact ATK quota: 700 per legal config = 2,100 total
    counts = {k: sum(1 for c in cases if c["config_key"] == k) for k, _, _ in configs}
    assert counts == {"fp8_col": 700, "fp8_row": 700, "bf16": 700}, f"Quota mismatch: {counts}"
    assert len(cases) == 2100
    return cases


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate 2100-case ATK precision generalization JSON (700 x 3 configs)")
    ap.add_argument("-w", "--world_size", type=int, default=4)
    ap.add_argument("-o", "--out", type=Path, required=True)
    args = ap.parse_args()
    cases = build_accu_gen(args.world_size)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(cases, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    by_cfg = {}
    for c in cases:
        by_cfg[c["config_key"]] = by_cfg.get(c["config_key"], 0) + 1
    print(f"Generated {len(cases)} ACCU_GEN cases (world={args.world_size}) -> {args.out} | per_config={by_cfg}")


if __name__ == "__main__":
    main()
