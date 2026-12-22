#!/usr/bin/env python3
"""(g) CPU Golden generator for multi-card dist EngramBuffer L2 acceptance.

Produces per-rank CPU exact reference outputs (golden/cpu_benchmark/<json>/<id>/rank_<r>/output_0.pt)
and saves per-rank indices into input/<json>/<id>/rank_<r>/input.bin.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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


def run_golden_suite(json_path: Path, output_dir: Path, case_ids: list[int] | None = None) -> None:
    cases = json.loads(json_path.read_text(encoding="utf-8"))
    if case_ids is not None:
        id_set = set(case_ids)
        cases = [c for c in cases if int(c["id"]) in id_set]
    json_name = json_path.stem

    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for c in cases:
        p = parse_case_params(c)
        grouped[buffer_group_key(p)].append(c)

    for gkey, gcases in grouped.items():
        p0 = parse_case_params(gcases[0])
        world = p0["world_size"]
        num_layers = p0["num_layers"]
        hidden = p0["hidden"]
        use_fp8 = p0["num_sf_packs"] > 0
        pseed = pool_seed_for_key(gkey)

        # Build global concatenated tables across all ranks on CPU once per group
        per_rank_st = []
        per_rank_sf = []
        for r in range(world):
            st_r, sf_r = generate_rank_shard_cpu(p0, r, pool_key_seed=pseed)
            per_rank_st.append(st_r)
            if use_fp8 and sf_r is not None:
                per_rank_sf.append(sf_r)

        global_st_u8 = [
            torch.cat([per_rank_st[r][li].view(torch.uint8) for r in range(world)], dim=0).contiguous()
            for li in range(num_layers)
        ]
        global_sf = (
            [torch.cat([per_rank_sf[r][li] for r in range(world)], dim=0).contiguous() for li in range(num_layers)]
            if use_fp8
            else None
        )
        del per_rank_st, per_rank_sf

        for c in gcases:
            p = parse_case_params(c)
            cid = p["case_id"]
            t = p["num_tokens"]
            ept = p["entries_per_token"]
            dtype = p["dtype"]
            elem_bytes = torch.empty((), dtype=dtype).element_size()

            for r in range(world):
                indices = generate_rank_indices_cpu(p, r)
                in_dir = output_dir / "input" / json_name / str(cid) / f"rank_{r}"
                in_dir.mkdir(parents=True, exist_ok=True)
                torch.save({"indices": indices, "pool_seed": pseed}, in_dir / "input.bin")

                out_data_raw = []
                out_sf = [] if use_fp8 else None
                out_md5 = []
                for li in range(num_layers):
                    if t == 0:
                        raw_d = torch.empty((0, ept * hidden), dtype=dtype)
                        out_data_raw.append(raw_d)
                        out_md5.append(_tensor_md5(raw_d))
                        if use_fp8 and out_sf is not None:
                            out_sf.append(torch.empty((0, ept * p["num_sf_packs"]), dtype=torch.int16))
                        continue

                    safe_idx = indices[li].clamp_min(0).to(torch.long)
                    u8_sel = global_st_u8[li][safe_idx].reshape(t, ept * hidden * elem_bytes).contiguous()
                    raw_d = u8_sel.view(dtype)
                    out_data_raw.append(raw_d)
                    out_md5.append(_tensor_md5(raw_d))
                    if use_fp8 and global_sf is not None and out_sf is not None:
                        sf_sel = global_sf[li][safe_idx].reshape(t, ept * p["num_sf_packs"]).contiguous()
                        out_sf.append(sf_sel)

                g_dir = output_dir / "golden" / "cpu_benchmark" / json_name / str(cid) / f"rank_{r}"
                g_dir.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "data_raw": out_data_raw,
                        "sf": out_sf,
                        "md5": out_md5,
                        "dtype": p["dtype_str"],
                    },
                    g_dir / "output_0.pt",
                )
            print(f"[GOLDEN] {json_name} case {cid:3d} ({p['tag']}) world={world} OK", flush=True)

        del global_st_u8, global_sf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-f", "--json_path", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ids", type=str, default=None)
    args = ap.parse_args()
    ids = [int(x) for x in args.ids.split(",") if x.strip()] if args.ids else None
    run_golden_suite(args.json_path, args.out, ids)


if __name__ == "__main__":
    main()
