#!/usr/bin/env python3
"""Aggregate per-case / per-rank 3-way comparison results into CSV + summary.

Directly matches Mega_Moe/atk/NEW_Run_Mega_Moe/comparison/compare_results.py output
format (`compare_result_<json_name>.csv` + PIPELINE SUMMARY).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def summarize_and_write_csv(
    output_dir: Path,
    json_name: str,
    cases: list[dict[str, Any]],
    all_case_results: dict[int, dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    csv_path = output_dir / f"compare_result_{json_name}.csv"
    detail_path = output_dir / f"compare_detail_{json_name}.json"

    fieldnames = [
        "case_id",
        "scene",
        "tag",
        "world_size",
        "num_ranks_passed",
        "exact_0ulp_dut_vs_golden",
        "exact_0ulp_dut_vs_official",
        "sf_stride_ok",
        "cv_fused_double_pass",
        "max_re_ratio",
        "avg_re_ratio",
        "rmse_ratio",
        "cos_g_o_min",
        "cos_o_n_min",
        "overall_status",
        "failure_detail",
    ]

    passed_cases = 0
    rows = []
    for c in cases:
        cid = int(c["id"])
        comp = all_case_results.get(cid, {})
        world = int(c["world_size"])
        ranks_ok = sum(1 for r in comp.values() if r.get("overall_pass"))
        all_o_g = bool(comp) and all(r.get("exact_o_g", False) for r in comp.values())
        all_o_n = bool(comp) and all(r.get("exact_o_n", False) for r in comp.values())
        all_stride = bool(comp) and all(r.get("sf_stride_ok", True) for r in comp.values())
        all_cv = bool(comp) and all(r.get("cv_fused_double", False) for r in comp.values())

        max_re = 0.0
        avg_re = 0.0
        rmse_re = 0.0
        for r in comp.values():
            for d in r.get("cv_fused_details", []):
                ind = d.get("new_benchmark_indicate", {})
                if "最大相对误差比例" in ind:
                    max_re = max(max_re, float(ind["最大相对误差比例"][1]))
                if "平均相对误差比例" in ind:
                    avg_re = max(avg_re, float(ind["平均相对误差比例"][1]))
                if "均方根误差比例" in ind:
                    rmse_re = max(rmse_re, float(ind["均方根误差比例"][1]))

        cos_go = [r["cos_g_o"] for r in comp.values() if r.get("cos_g_o") is not None]
        cos_on = [r["cos_o_n"] for r in comp.values() if r.get("cos_o_n") is not None]
        errs = [
            f"{rn}: {'; '.join(r.get('errors', []))}" for rn, r in comp.items() if r.get("errors") or r.get("error")
        ]
        if any(r.get("error") for r in comp.values()):
            errs.extend(f"{rn}: {r['error']}" for rn, r in comp.items() if r.get("error"))

        ok = ranks_ok == world and all_o_g and all_o_n and all_stride and all_cv
        if ok:
            passed_cases += 1

        rows.append(
            {
                "case_id": cid,
                "scene": c.get("scene", ""),
                "tag": c.get("tag", ""),
                "world_size": world,
                "num_ranks_passed": f"{ranks_ok}/{world}",
                "exact_0ulp_dut_vs_golden": all_o_g,
                "exact_0ulp_dut_vs_official": all_o_n,
                "sf_stride_ok": all_stride,
                "cv_fused_double_pass": all_cv,
                "max_re_ratio": round(max_re, 6),
                "avg_re_ratio": round(avg_re, 6),
                "rmse_ratio": round(rmse_re, 6),
                "cos_g_o_min": round(min(cos_go), 6) if cos_go else "",
                "cos_o_n_min": round(min(cos_on), 6) if cos_on else "",
                "overall_status": "PASS" if ok else "FAIL",
                "failure_detail": " | ".join(errs),
            }
        )

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    summary = {
        "json_name": json_name,
        "total_cases": len(cases),
        "passed_cases": passed_cases,
        "failed_cases": len(cases) - passed_cases,
        "overall_pass": passed_cases == len(cases),
        "csv_path": str(csv_path),
    }
    detail_path.write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary
