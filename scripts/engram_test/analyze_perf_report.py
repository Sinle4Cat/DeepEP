#!/usr/bin/env python3
"""Analyze multi-card dist PERF (Hot-L2 5+20 + Cold-L2) and MEMO results: Official vs Ours."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--json_name", type=str, default="engram_fetch_SMK")
    args = ap.parse_args()

    out = args.out
    off_p = out / f"perf_benchmark_{args.json_name}.json"
    our_p = out / f"perf_engram_fetch_{args.json_name}.json"
    off_m = out / f"memo_benchmark_{args.json_name}.json"
    our_m = out / f"memo_engram_fetch_{args.json_name}.json"
    p_label = "DIST"

    if off_p.is_file() and our_p.is_file():
        off = {r["case_id"]: r for r in json.loads(off_p.read_text(encoding="utf-8"))}
        our = {r["case_id"]: r for r in json.loads(our_p.read_text(encoding="utf-8"))}
        sample_rec = next(iter(our.values()), {})
        world_p = len(sample_rec.get("hot_per_rank_mean_us", [])) or 0
        p_label = f"{world_p}P" if world_p > 0 else "DIST"
        rows = []
        hot_wins, hot_sig, cold_wins, cold_sig = 0, 0, 0, 0
        print(f"\n==================== {p_label} DIST PERF COMPARISON (Official vs Ours) ====================")
        print(
            f"{'cid':>3s} {'tag':24s} {'T':>5s} | "
            f"{'OffHot':>7s} {'OurHot':>7s} {'OurP50':>7s} {'HotSp':>6s} {'mte2':>5s} | "
            f"{'OffCld':>7s} {'OurCld':>7s} {'CldP50':>7s} {'CldSp':>6s} {'CldGBs':>7s}"
        )
        print("-" * 120)
        for cid in sorted(off.keys()):
            if cid not in our:
                continue
            o, u = off[cid], our[cid]
            h_sp = o["hot_rank_max_mean_us"] / u["hot_rank_max_mean_us"] if u.get("hot_rank_max_mean_us") else 0.0
            c_sp = o["cold_mean_us"] / u["cold_mean_us"] if u.get("cold_mean_us") else 0.0
            if h_sp > 1.0:
                hot_wins += 1
            if h_sp >= 1.05:
                hot_sig += 1
            if c_sp > 1.0:
                cold_wins += 1
            if c_sp >= 1.05:
                cold_sig += 1
            print(
                f"{cid:3d} {o['tag']:24s} {o['T']:5d} | "
                f"{o['hot_rank_max_mean_us']:7.2f} {u['hot_rank_max_mean_us']:7.2f} {u['hot_p50_us']:7.2f} {h_sp:5.2f}x {u['hot_mte2']:5.2f} | "
                f"{o['cold_mean_us']:7.2f} {u['cold_mean_us']:7.2f} {u['cold_med_us']:7.2f} {c_sp:5.2f}x {u['cold_gbps']:7.2f}"
            )
            rows.append(
                {
                    "case_id": cid,
                    "tag": o["tag"],
                    "dtype": o["dtype"],
                    "col_major_sf": o["col_major_sf"],
                    "T": o["T"],
                    "off_hot_us": o["hot_rank_max_mean_us"],
                    "our_hot_us": u["hot_rank_max_mean_us"],
                    "our_hot_p50_us": u["hot_p50_us"],
                    "our_hot_spread_us": u["hot_spread_us"],
                    "hot_speedup": round(h_sp, 3),
                    "off_hot_gbps": o["hot_gbps"],
                    "our_hot_gbps": u["hot_gbps"],
                    "off_hot_mte2": o["hot_mte2"],
                    "our_hot_mte2": u["hot_mte2"],
                    "off_cold_us": o["cold_mean_us"],
                    "our_cold_us": u["cold_mean_us"],
                    "off_cold_med_us": o["cold_med_us"],
                    "our_cold_med_us": u["cold_med_us"],
                    "cold_speedup": round(c_sp, 3),
                    "off_cold_gbps": o["cold_gbps"],
                    "our_cold_gbps": u["cold_gbps"],
                }
            )
        print(
            f"{p_label} HOT-L2 (5+20) WINS: >1.00x={hot_wins}/{len(rows)}, >=1.05x={hot_sig}/{len(rows)} | "
            f"{p_label} COLD-L2 WINS: >1.00x={cold_wins}/{len(rows)}, >=1.05x={cold_sig}/{len(rows)}"
        )
        csv_p = out / f"perf_compare_{args.json_name}.csv"
        if rows:
            with csv_p.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
    elif our_p.is_file():
        our = {r["case_id"]: r for r in json.loads(our_p.read_text(encoding="utf-8"))}
        sample_rec = next(iter(our.values()), {})
        world_p = len(sample_rec.get("hot_per_rank_mean_us", [])) or 0
        p_label = f"{world_p}P" if world_p > 0 else "DIST"
        rows = []
        print(f"\n==================== {p_label} STANDALONE PERF SUMMARY (Ours) ====================")
        print(
            f"{'cid':>3s} {'tag':24s} {'T':>5s} | "
            f"{'HotMean':>8s} {'HotP50':>8s} {'HotGBs':>7s} {'mte2':>5s} | "
            f"{'CldMean':>8s} {'CldP50':>8s} {'CldGBs':>7s}"
        )
        print("-" * 98)
        for cid in sorted(our.keys()):
            u = our[cid]
            print(
                f"{cid:3d} {u['tag']:24s} {u['T']:5d} | "
                f"{u.get('hot_rank_max_mean_us', 0.0):8.2f} {u.get('hot_p50_us', 0.0):8.2f} "
                f"{u.get('hot_gbps', 0.0):7.2f} {u.get('hot_mte2', 0.0):5.2f} | "
                f"{u.get('cold_mean_us', 0.0):8.2f} {u.get('cold_med_us', 0.0):8.2f} {u.get('cold_gbps', 0.0):7.2f}"
            )
            rows.append(
                {
                    "case_id": cid,
                    "tag": u["tag"],
                    "dtype": u["dtype"],
                    "col_major_sf": u["col_major_sf"],
                    "T": u["T"],
                    "our_hot_us": u.get("hot_rank_max_mean_us", 0.0),
                    "our_hot_p50_us": u.get("hot_p50_us", 0.0),
                    "our_hot_gbps": u.get("hot_gbps", 0.0),
                    "our_hot_mte2": u.get("hot_mte2", 0.0),
                    "our_cold_us": u.get("cold_mean_us", 0.0),
                    "our_cold_med_us": u.get("cold_med_us", 0.0),
                    "our_cold_gbps": u.get("cold_gbps", 0.0),
                }
            )
        if rows:
            with (out / f"perf_standalone_{args.json_name}.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

    if off_m.is_file() and our_m.is_file():
        om = {r["tag"]: r for r in json.loads(off_m.read_text(encoding="utf-8"))}
        um = {r["tag"]: r for r in json.loads(our_m.read_text(encoding="utf-8"))}
        print(f"\n==================== {p_label} MEMO PEAK HBM COMPARISON ====================")
        print(
            f"{'tag':24s} | {'Hint MiB':>9s} | {'Off ACL':>9s} {'Off PTA':>8s} | {'Our ACL':>9s} {'Our PTA':>8s} | {'Saved MiB':>9s}"
        )
        print("-" * 86)
        memo_rows = []
        for tag, o in om.items():
            u = um.get(tag)
            if not u:
                continue
            saved = round(o["acl_buf_delta_mib"] - u["acl_buf_delta_mib"], 2)
            print(
                f"{tag:24s} | {o['hint_total_mib']:9.1f} | {o['acl_buf_delta_mib']:9.1f} {o['torch_pta_delta_mib']:8.1f} | "
                f"{u['acl_buf_delta_mib']:9.1f} {u['torch_pta_delta_mib']:8.1f} | {saved:+9.1f}"
            )
            memo_rows.append(
                {
                    "tag": tag,
                    "hint_total_mib": o["hint_total_mib"],
                    "off_acl_mib": o["acl_buf_delta_mib"],
                    "off_pta_mib": o["torch_pta_delta_mib"],
                    "our_acl_mib": u["acl_buf_delta_mib"],
                    "our_pta_mib": u["torch_pta_delta_mib"],
                    "saved_mib": saved,
                }
            )
        if memo_rows:
            with (out / f"memo_compare_{args.json_name}.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(memo_rows[0].keys()))
                w.writeheader()
                w.writerows(memo_rows)
    elif our_m.is_file():
        um = json.loads(our_m.read_text(encoding="utf-8"))
        print(f"\n==================== {p_label} STANDALONE MEMO PEAK HBM (Ours) ====================")
        print(f"{'tag':24s} | {'Hint MiB':>9s} | {'Our ACL':>9s} {'Our PTA':>8s}")
        print("-" * 60)
        for u in um:
            print(
                f"{u['tag']:24s} | {u['hint_total_mib']:9.1f} | "
                f"{u['acl_buf_delta_mib']:9.1f} {u['torch_pta_delta_mib']:8.1f}"
            )


if __name__ == "__main__":
    main()
