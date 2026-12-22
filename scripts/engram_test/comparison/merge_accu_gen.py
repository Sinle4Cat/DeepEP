#!/usr/bin/env python3
"""Merge multi-card ACCU_GEN JSONLs into CSV + white-box branch coverage summary.

Supports both:
  - Dual-benchmark 3-way mode (when `accu_gen_n_rank_*.jsonl` exists alongside `o`)
  - Standalone 2-way mode (`g + o`: CPU Golden vs Ours when Official is not present)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from comparison.compare_common import CvFusedDoubleBenchmarkAccuracyCompare, get_re_ratio  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-f", "--json_path", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    cases = json.loads(args.json_path.read_text(encoding="utf-8"))
    world = int(cases[0]["world_size"])

    has_official = all((args.out / f"accu_gen_n_rank_{r}.jsonl").is_file() for r in range(world))
    rec_n: dict[tuple[int, int], dict] = {}
    rec_o: dict[tuple[int, int], dict] = {}
    for r in range(world):
        if has_official:
            pn = args.out / f"accu_gen_n_rank_{r}.jsonl"
            for line in pn.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    d = json.loads(line)
                    rec_n[(int(d["case_id"]), int(d["rank"]))] = d
        po = args.out / f"accu_gen_o_rank_{r}.jsonl"
        for line in po.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                rec_o[(int(d["case_id"]), int(d["rank"]))] = d

    cmp = CvFusedDoubleBenchmarkAccuracyCompare()
    csv_rows = []
    by_cfg = defaultdict(lambda: [0, 0])
    by_geom = defaultdict(lambda: [0, 0])
    by_hole = defaultdict(lambda: [0, 0])
    by_pat = defaultdict(lambda: [0, 0])
    by_branch = defaultdict(lambda: [0, 0])
    failures = []

    for c in cases:
        cid = int(c["id"])
        cfg = str(c["config_key"])
        gtag = str(c["geom_tag"])
        imap = {it["name"]: it for it in c["inputs"]}
        dtype_s = str(imap["storages"]["dtype"])
        hole_m = str(imap["indices"].get("hole_mode", "none"))
        acc_p = str(imap["indices"].get("access_pattern", "uniform"))
        t_val = int(imap["indices"]["shape"][1])
        thd = 2**-8 if dtype_s == "bfloat16" else 2**-14

        ranks_passed = 0
        exact_og_all = True
        exact_on_all = True
        sf_ok_all = True
        cv_ok_all = True
        worst_max_re, worst_avg_re, worst_rmse = 0.0, 0.0, 0.0
        min_cos = 1.0
        err_msgs = []

        for r in range(world):
            do = rec_o.get((cid, r))
            dn = rec_n.get((cid, r)) if has_official else None
            if do is None or (has_official and dn is None):
                exact_og_all = exact_on_all = sf_ok_all = cv_ok_all = False
                err_msgs.append(f"r{r}:missing")
                continue
            r_og = bool(do["exact_vs_golden"])
            r_sf = bool(do["sf_stride_ok"])
            if has_official and dn is not None:
                r_ng = bool(dn["exact_vs_golden"])
                r_on = (do["data_sha256"] == dn["data_sha256"]) and (do["sf_sha256"] == dn["sf_sha256"])
                max_r = get_re_ratio(float(do["max_re"]), float(dn["max_re"]), thd)
                avg_r = get_re_ratio(float(do["avg_re"]), float(dn["avg_re"]), thd)
                rmse_r = get_re_ratio(float(do["rmse"]), float(dn["rmse"]), thd)
                cnt_r = int(do["small_cnt"]) / max(int(dn["small_cnt"]), 1)
                r_cv = (
                    max_r <= cmp.max_re_ratio
                    and avg_r <= cmp.avg_re_ratio
                    and rmse_r <= cmp.root_mean_squared_ratio
                    and cnt_r <= cmp.number_count_radio
                    and r_on
                )
            else:
                r_ng = True
                r_on = True
                max_r = float(do["max_re"])
                avg_r = float(do["avg_re"])
                rmse_r = float(do["rmse"])
                r_cv = r_og
            worst_max_re = max(worst_max_re, max_r)
            worst_avg_re = max(worst_avg_re, avg_r)
            worst_rmse = max(worst_rmse, rmse_r)
            min_cos = min(min_cos, float(do["cos_vs_golden"]))

            exact_og_all = exact_og_all and r_og
            exact_on_all = exact_on_all and r_on and r_ng
            sf_ok_all = sf_ok_all and r_sf
            cv_ok_all = cv_ok_all and r_cv
            if r_og and r_on and r_sf and r_cv:
                ranks_passed += 1
            else:
                err_msgs.append(f"r{r}:og={r_og},on={r_on},sf={r_sf},cv={r_cv},{do.get('errors')}")

        ok = ranks_passed == world
        by_cfg[cfg][0] += int(ok)
        by_cfg[cfg][1] += 1
        by_geom[gtag][0] += int(ok)
        by_geom[gtag][1] += 1
        by_hole[hole_m][0] += int(ok)
        by_hole[hole_m][1] += 1
        by_pat[acc_p][0] += int(ok)
        by_pat[acc_p][1] += 1
        for br in c.get("branches", []):
            by_branch[br][0] += int(ok)
            by_branch[br][1] += 1
        if not ok and len(failures) < 20:
            failures.append({"case_id": cid, "tag": c["tag"], "errors": err_msgs})

        csv_rows.append(
            {
                "case_id": cid,
                "config_key": cfg,
                "geom_tag": gtag,
                "T": t_val,
                "hole_mode": hole_m,
                "access_pattern": acc_p,
                "world_size": world,
                "num_ranks_passed": f"{ranks_passed}/{world}",
                "exact_0ulp_dut_vs_golden": exact_og_all,
                "exact_0ulp_dut_vs_official": exact_on_all if has_official else "N/A",
                "sf_stride_ok": sf_ok_all,
                "cv_fused_double_pass": cv_ok_all,
                "max_re_ratio": round(worst_max_re, 6),
                "avg_re_ratio": round(worst_avg_re, 6),
                "rmse_ratio": round(worst_rmse, 6),
                "cos_g_o_min": round(min_cos, 6),
                "overall_status": "PASS" if ok else "FAIL",
                "failure_detail": "; ".join(err_msgs),
            }
        )

    csv_path = args.out / "compare_result_engram_fetch_ACCU_GEN.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    passed_total = sum(1 for r in csv_rows if r["overall_status"] == "PASS")
    summary = {
        "scene": "ACCU_GEN",
        "mode": "dual_benchmark_3way" if has_official else "standalone_golden_2way",
        "world_size": world,
        "total_cases": len(csv_rows),
        "total_rank_cases": len(csv_rows) * world,
        "passed_cases": passed_total,
        "overall_pass": passed_total == len(csv_rows),
        "per_config": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_cfg.items())},
        "per_geometry": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_geom.items())},
        "per_hole_mode": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_hole.items())},
        "per_access_pattern": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_pat.items())},
        "per_branch": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_branch.items())},
        "failures": failures,
    }
    (args.out / "accu_gen_coverage_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"\n=== {world}P ACCU_GEN ({summary['mode']}) SUMMARY: {passed_total}/{len(csv_rows)} PASS "
        f"({passed_total * world}/{len(csv_rows) * world} rank-cases) | "
        f"per_config={summary['per_config']} ===\n",
        flush=True,
    )
    if passed_total != len(csv_rows):
        print("FAILURES_SAMPLE:", json.dumps(failures[:5], indent=2), flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
