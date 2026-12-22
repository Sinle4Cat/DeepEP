#!/usr/bin/env python3
"""Compare 3-way multi-card outputs: golden (g), npu_benchmark (n), engram_fetch (o).

Verifies BOTH exact 0-ULP bitwise equality (including valid mask for holes &
SF stride layout) AND ATK CvFusedDoubleBenchmarkAccuracyCompare on every rank.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from comparison.compare_common import get_cv_fused_double_result, record_exact_0ulp_cv_result


MODE_PATH = {
    "g": os.path.join("golden", "cpu_benchmark"),
    "n": os.path.join("npu_benchmark", "dist_npu_bm"),
    "o": "engram_fetch",
}


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    fa = a.to(torch.float32).reshape(-1)
    fb = b.to(torch.float32).reshape(-1)
    mask = torch.isfinite(fa) & torch.isfinite(fb)
    if not bool(mask.any().item()):
        return 1.0 if torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)) else 0.0
    fa = fa[mask]
    fb = fb[mask]
    if fa.norm().item() == 0.0 and fb.norm().item() == 0.0:
        return 1.0
    return float(F.cosine_similarity(fa.unsqueeze(0), fb.unsqueeze(0)).item())


def _mask_valid_slots(
    tensor: torch.Tensor, valid_mask: torch.Tensor | None, num_tokens: int, ept: int, inner_dim: int
) -> torch.Tensor:
    if valid_mask is None or num_tokens == 0:
        return tensor.contiguous()
    if bool(valid_mask.all().item()):
        return tensor.contiguous()
    elem_bytes = tensor.element_size()
    u8 = tensor.contiguous().view(torch.uint8).reshape(num_tokens, ept, inner_dim * elem_bytes)
    selected = u8[valid_mask]
    return selected.contiguous().view(tensor.dtype)


def compare_case_all_ranks(
    output_dir: Path,
    json_name: str,
    case_cfg: dict[str, Any],
    modes: str = "gon",
) -> dict[str, dict[str, Any]]:
    """Compare all ranks for one case across active modes ('gon', 'go', 'on')."""
    case_id = int(case_cfg["id"])
    world_size = int(case_cfg["world_size"])
    inputs_map = {it["name"]: it for it in case_cfg["inputs"]}
    num_layers, num_tokens, ept = inputs_map["indices"]["shape"]
    hidden = int(inputs_map["hidden"]["range_values"])
    num_sf_packs = int(inputs_map["num_sf_packs"]["range_values"])
    col_major_sf = bool(inputs_map["use_tma_aligned_col_major_sf"]["range_values"])
    use_fp8 = num_sf_packs > 0

    per_rank: dict[str, dict[str, Any]] = {}
    for rank in range(world_size):
        rname = f"rank_{rank}"
        loaded: dict[str, dict[str, Any]] = {}
        for m in modes:
            p = output_dir / MODE_PATH[m] / json_name / str(case_id) / rname / "output_0.pt"
            if not p.is_file():
                per_rank[rname] = {
                    "overall_pass": False,
                    "error": f"missing output for mode={m}: {p}",
                }
                break
            loaded[m] = torch.load(p, map_location="cpu", weights_only=False)
        else:
            # Load valid_mask from saved input if holes exist
            in_path = output_dir / "input" / json_name / str(case_id) / rname / "input.bin"
            valid_masks = None
            if in_path.is_file():
                inp = torch.load(in_path, map_location="cpu", weights_only=False)
                indices = inp["indices"]
                valid_masks = [indices[li] >= 0 for li in range(num_layers)]

            rank_pass = True
            exact_o_g = True
            exact_o_n = True
            exact_n_g = True
            sf_stride_ok = True
            cv_details: list[dict[str, Any]] = []
            cos_go_list, cos_gn_list, cos_on_list = [], [], []
            errors: list[str] = []

            for li in range(num_layers):
                vmask = valid_masks[li] if valid_masks is not None else None
                # 1) Data tensor per layer
                d_g_raw = loaded["g"]["data_raw"][li] if "g" in loaded else None
                d_n = loaded["n"]["data"][li] if "n" in loaded else None
                d_o = loaded["o"]["data"][li] if "o" in loaded else None

                vo = _mask_valid_slots(d_o, vmask, num_tokens, ept, hidden) if d_o is not None else None
                vn = _mask_valid_slots(d_n, vmask, num_tokens, ept, hidden) if d_n is not None else None
                vg_raw = _mask_valid_slots(d_g_raw, vmask, num_tokens, ept, hidden) if d_g_raw is not None else None

                layer_og_eq = False
                layer_ng_eq = False
                layer_on_eq = False

                if vo is not None and vg_raw is not None:
                    layer_og_eq = bool(
                        vo.dtype == vg_raw.dtype and torch.equal(vo.view(torch.uint8), vg_raw.view(torch.uint8))
                    )
                    if not layer_og_eq:
                        exact_o_g = False
                        rank_pass = False
                        errors.append(f"L{li} data DUT!=Golden 0-ULP mismatch")
                    cos_go_list.append(1.0 if layer_og_eq else _cosine(vo, vg_raw))

                if vn is not None and vg_raw is not None:
                    layer_ng_eq = bool(
                        vn.dtype == vg_raw.dtype and torch.equal(vn.view(torch.uint8), vg_raw.view(torch.uint8))
                    )
                    if not layer_ng_eq:
                        exact_n_g = False
                        errors.append(f"L{li} data Official!=Golden 0-ULP mismatch")
                    cos_gn_list.append(1.0 if layer_ng_eq else _cosine(vn, vg_raw))

                if vo is not None and vn is not None:
                    layer_on_eq = bool(
                        (layer_og_eq and layer_ng_eq)
                        or (vo.dtype == vn.dtype and torch.equal(vo.view(torch.uint8), vn.view(torch.uint8)))
                    )
                    if not layer_on_eq:
                        exact_o_n = False
                        rank_pass = False
                        errors.append(f"L{li} data DUT!=Official 0-ULP mismatch")
                    cos_on_list.append(1.0 if layer_on_eq else _cosine(vo, vn))

                if "g" in loaded and "n" in loaded and "o" in loaded and num_tokens > 0:
                    if layer_og_eq and layer_ng_eq and layer_on_eq:
                        ok_cv = record_exact_0ulp_cv_result(
                            rank=rank, name=f"layer{li}_data", accuracy_configs=cv_details
                        )
                    else:
                        vg_f64 = vg_raw.to(torch.float64)
                        ok_cv = get_cv_fused_double_result(
                            rank=rank,
                            output=vo,
                            golden=vg_f64,
                            bm_golden=vn,
                            name=f"layer{li}_data",
                            accuracy_configs=cv_details,
                        )
                    if not ok_cv:
                        rank_pass = False
                        errors.append(f"L{li} data cv_fused_double_benchmark FAIL")

                # 2) FP8 SF tensor per layer + stride contract check
                if use_fp8:
                    sf_o = loaded["o"]["sf"][li] if "o" in loaded else None
                    sf_n = loaded["n"]["sf"][li] if "n" in loaded else None
                    sf_g = loaded["g"]["sf"][li] if "g" in loaded else None
                    sf_o_stride = tuple(loaded["o"]["sf_strides"][li]) if "o" in loaded else None
                    if sf_o_stride is not None and num_tokens > 1:
                        exp_stride = (1, num_tokens) if col_major_sf else (ept * num_sf_packs, 1)
                        if sf_o_stride != exp_stride:
                            sf_stride_ok = False
                            rank_pass = False
                            errors.append(f"L{li} SF stride {sf_o_stride} != {exp_stride}")

                    vso = _mask_valid_slots(sf_o, vmask, num_tokens, ept, num_sf_packs) if sf_o is not None else None
                    vsn = _mask_valid_slots(sf_n, vmask, num_tokens, ept, num_sf_packs) if sf_n is not None else None
                    vsg = _mask_valid_slots(sf_g, vmask, num_tokens, ept, num_sf_packs) if sf_g is not None else None

                    sf_og_eq = False
                    sf_ng_eq = False
                    sf_on_eq = False

                    if vso is not None and vsg is not None:
                        sf_og_eq = bool(torch.equal(vso, vsg))
                        if not sf_og_eq:
                            exact_o_g = False
                            rank_pass = False
                            errors.append(f"L{li} SF DUT!=Golden 0-ULP mismatch")

                    if vsn is not None and vsg is not None:
                        sf_ng_eq = bool(torch.equal(vsn, vsg))

                    if vso is not None and vsn is not None:
                        sf_on_eq = bool((sf_og_eq and sf_ng_eq) or torch.equal(vso, vsn))
                        if not sf_on_eq:
                            exact_o_n = False
                            rank_pass = False
                            errors.append(f"L{li} SF DUT!=Official 0-ULP mismatch")

                    if "g" in loaded and "n" in loaded and "o" in loaded and num_tokens > 0:
                        if sf_og_eq and sf_ng_eq and sf_on_eq:
                            ok_sf_cv = record_exact_0ulp_cv_result(
                                rank=rank, name=f"layer{li}_sf", accuracy_configs=cv_details
                            )
                        else:
                            vsg_f64 = vsg.to(torch.float64)
                            ok_sf_cv = get_cv_fused_double_result(
                                rank=rank,
                                output=vso,
                                golden=vsg_f64,
                                bm_golden=vsn,
                                name=f"layer{li}_sf",
                                accuracy_configs=cv_details,
                            )
                        if not ok_sf_cv:
                            rank_pass = False
                            errors.append(f"L{li} SF cv_fused_double_benchmark FAIL")

            per_rank[rname] = {
                "overall_pass": rank_pass,
                "cv_fused_double": all(d.get("result", False) for d in cv_details) if cv_details else rank_pass,
                "exact_o_g": exact_o_g,
                "exact_o_n": exact_o_n,
                "exact_n_g": exact_n_g,
                "sf_stride_ok": sf_stride_ok,
                "cos_g_o": min(cos_go_list) if cos_go_list else None,
                "cos_g_n": min(cos_gn_list) if cos_gn_list else None,
                "cos_o_n": min(cos_on_list) if cos_on_list else None,
                "cv_fused_details": cv_details,
                "errors": errors,
            }
    return per_rank
