#!/usr/bin/env bash
# Unified cross-environment test runner for Ascend 950DT EngramBuffer.
#
# Works on any Ascend 950 bare-metal or Docker environment (28C/32C/36C, 1P/2P/4P/8P)
# in either Standalone mode (CPU Golden vs Ours) or Dual-Benchmark mode (vs Official
# DeepEP-Ascend when --official-pypath or --use-installed-official is specified).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

MODE="smoke"
WORLDS=""
DEVICES=""
OUT_DIR=""
PY_BIN="${PYTHON_BIN:-python3}"
OFFICIAL_PYPATH=""
USE_INSTALLED_OFFICIAL=0
SKIP_PERF=0
SKIP_SANI=0
REQUIRE_SANI=0
SKU_CORES=""
PORT_OFFSET=0

usage() {
    cat <<'EOF'
Usage: bash scripts/engram_test/run_engram_test.sh [options]

Modes (--mode):
  cpu        Host CPU + Torch unit tests & API contract tests (no NPU required)
  smoke      Fast multi-card 0-ULP smoke + SPEC + DFX (OUTL/CONT/DETE/LIFECYCLE)
  atk        Full 11-stage ATK L2 suite across --worlds (default: "1 2 4 8" filtered by idle NPUs)
  accu-gen   2,100-case white-box full-branch precision generalization (14 geometries, 35 branches)
  dsv41      DeepSeek V4.1 high-priority shapes + half-full padded graph (pad50) + Zipf 1.1 benchmark
  sku-cores  Ascend 950DT 28C/32C/36C & sliced AIV (DEEPEP_ENGRAM_NUM_VEC_CORES) accuracy + perf sweep
  all        Run cpu + atk + accu-gen + dsv41 + sku-cores

Options:
  --mode <name>                Execution mode (default: smoke)
  --worlds "<list>"            Space-separated world sizes, e.g. "4" or "1 2 4 8"
  --devices "<ids>"            Explicit ASCEND_RT_VISIBLE_DEVICES, e.g. "0,1,2,3" (auto-selects idle NPUs if omitted)
  --out <dir>                  Output report directory (default: ./engram_test_results_<timestamp>)
  --python <path>              Python executable (default: python3 or $PYTHON_BIN)
  --official-pypath <dir>      Path to Official DeepEP-Ascend checkout/site-packages for 3-way Dual-Benchmark
  --use-installed-official     Use official `deep_ep` already installed in Python site-packages for 3-way comparison
  --sku-cores "<list>"         Explicit AIV core counts for sku-cores mode (default: auto subset of "28 32 36 56 64 72")
  --skip-perf                  Skip profiler PERF/MEMO stages in atk / sku-cores mode
  --skip-sani                  Skip mssanitizer memcheck stage in atk mode
  --require-sani               Fail if mssanitizer is not found in PATH / CANN
  --port-offset <int>          Shift torchrun master ports (default: 0)
  -h, --help                   Show this help
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --mode) MODE="$2"; shift 2 ;;
        --worlds) WORLDS="$2"; shift 2 ;;
        --devices) DEVICES="$2"; shift 2 ;;
        --out) OUT_DIR="$2"; shift 2 ;;
        --python) PY_BIN="$2"; shift 2 ;;
        --official-pypath) OFFICIAL_PYPATH="$2"; shift 2 ;;
        --use-installed-official) USE_INSTALLED_OFFICIAL=1; shift ;;
        --sku-cores) SKU_CORES="$2"; shift 2 ;;
        --skip-perf) SKIP_PERF=1; shift ;;
        --skip-sani) SKIP_SANI=1; shift ;;
        --require-sani) REQUIRE_SANI=1; shift ;;
        --port-offset) PORT_OFFSET="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
    esac
done

TS="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/engram_test_results_${TS}}"
mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"

# Choose fast temporary workspace (/dev/shm if >= 64 GiB free, else /tmp)
SHM_AVAIL_KB="$(df -Pk /dev/shm 2>/dev/null | awk 'NR==2 {print $4}' || echo 0)"
if [ "${SHM_AVAIL_KB:-0}" -ge 67108864 ]; then
    WORK_ROOT="/dev/shm/deepep_engram_test_${TS}_$$"
else
    WORK_ROOT="${TMPDIR:-/tmp}/deepep_engram_test_${TS}_$$"
fi
mkdir -p "$WORK_ROOT/jit_cache" "$WORK_ROOT/gen_cases"

cleanup() {
    rm -rf "$WORK_ROOT"
}
trap cleanup EXIT

# Auto-source CANN environment if on Linux with Ascend installed
setup_cann_env() {
    if [ -n "${ASCEND_HOME_PATH:-}" ] && [ -f "$ASCEND_HOME_PATH/set_env.sh" ]; then
        # shellcheck disable=SC1090
        source "$ASCEND_HOME_PATH/set_env.sh" >/dev/null 2>&1 || true
    else
        for cand in /usr/local/Ascend/cann-*/set_env.sh /usr/local/Ascend/cann/set_env.sh /usr/local/Ascend/ascend-toolkit/set_env.sh; do
            if [ -f "$cand" ]; then
                # shellcheck disable=SC1090
                source "$cand" >/dev/null 2>&1 || true
                export ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-$(dirname "$cand")}"
                break
            fi
        done
    fi
    if [ -n "${ASCEND_HOME_PATH:-}" ]; then
        for bindir in "$ASCEND_HOME_PATH/tools/mssanitizer/bin" "$ASCEND_HOME_PATH/aarch64-linux/bin"; do
            if [ -d "$bindir" ]; then
                export PATH="$bindir:$PATH"
            fi
        done
        if [ -d "$ASCEND_HOME_PATH/tools/hcc/aarch64-target-linux-gnu/lib64" ]; then
            export OFFICIAL_LD_LIB="${OFFICIAL_LD_LIB:-$ASCEND_HOME_PATH/tools/hcc/aarch64-target-linux-gnu/lib64}"
        fi
    fi
    export TASK_QUEUE_ENABLE=1
    export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-300}"
    export DEEPEP_ENGRAM_CACHE_DIR="${DEEPEP_ENGRAM_CACHE_DIR:-$WORK_ROOT/jit_cache}"
    export EP_JIT_CACHE_DIR="${EP_JIT_CACHE_DIR:-$WORK_ROOT/official_jit_cache}"
}

detect_idle_npus() {
    "$PY_BIN" - <<'PY'
import re, subprocess
try:
    smi = subprocess.check_output(["npu-smi", "info"], text=True, stderr=subprocess.DEVNULL)
except Exception:
    print("")
    raise SystemExit(0)
idle = [int(m.group(1)) for m in re.finditer(r"No running processes found in NPU\s+(\d+)", smi)]
print(",".join(str(x) for x in sorted(set(idle))))
PY
}

pick_devices_for_world() {
    local w="$1"
    if [ -n "$DEVICES" ]; then
        "$PY_BIN" - "$w" "$DEVICES" <<'PY'
import sys
w = int(sys.argv[1])
devs = [x.strip() for x in sys.argv[2].split(",") if x.strip()]
if len(devs) < w:
    sys.exit(2)
print(",".join(devs[:w]))
PY
        return $?
    fi
    local idle_csv
    idle_csv="$(detect_idle_npus)"
    "$PY_BIN" - "$w" "$idle_csv" <<'PY'
import sys
w = int(sys.argv[1])
idle = [int(x) for x in sys.argv[2].split(",") if x.strip()]
if len(idle) < w:
    sys.stderr.write(f"ERROR: need {w} idle NPUs, found idle={idle}. Pass --devices explicitly or wait.\n")
    sys.exit(2)
if w == 4:
    for grp in ([0, 1, 2, 3], [4, 5, 6, 7]):
        if all(x in idle for x in grp):
            print(",".join(str(x) for x in grp))
            sys.exit(0)
if w == 2:
    for pair in ([0, 1], [2, 3], [4, 5], [6, 7]):
        if all(x in idle for x in pair):
            print(",".join(str(x) for x in pair))
            sys.exit(0)
print(",".join(str(x) for x in idle[:w]))
PY
}

has_official_mode() {
    if [ -n "$OFFICIAL_PYPATH" ] || [ "$USE_INSTALLED_OFFICIAL" -eq 1 ]; then
        return 0
    fi
    return 1
}

run_cpu_tests() {
    echo "========================================================================"
    echo "=== [CPU] Host Unit Tests & API Contracts ==="
    echo "========================================================================"
    PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}" "$PY_BIN" -m pytest \
        "$REPO_ROOT/tests/engram" \
        "$REPO_ROOT/tests/api/test_contracts.py" \
        "$REPO_ROOT/tests/api/test_backend_layout.py" \
        "$REPO_ROOT/tests/api/test_ep_placement.py" -q
}

run_dfx_worker() {
    local w="$1"
    local devs="$2"
    local async_val="$3"
    local port="$4"
    shift 4
    (
        export ASCEND_RT_VISIBLE_DEVICES="$devs"
        export PYTHONPATH="$REPO_ROOT"
        if [ "$async_val" = "1" ]; then
            export DEEPEP_ENGRAM_ASYNC_LAUNCH=1
        else
            unset DEEPEP_ENGRAM_ASYNC_LAUNCH || true
        fi
        if [ "$w" -eq 1 ]; then
            RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 MASTER_ADDR=127.0.0.1 MASTER_PORT="$port" \
                "$PY_BIN" "$SCRIPT_DIR/execution/run_dfx.py" "$@"
        else
            "$PY_BIN" -m torch.distributed.run --standalone --nproc_per_node="$w" --master_port="$port" \
                "$SCRIPT_DIR/execution/run_dfx.py" "$@"
        fi
    )
}

run_smoke_for_world() {
    local w="$1"
    local devs
    devs="$(pick_devices_for_world "$w")"
    local w_out="$OUT_DIR/smoke_${w}p"
    local gdir="$WORK_ROOT/gen_cases/gen_${w}p"
    local pbase=$((29100 + w * 100 + PORT_OFFSET))
    local acc_mod="go"
    if has_official_mode; then acc_mod="gon"; fi
    mkdir -p "$w_out"

    echo "========================================================================"
    echo "=== [SMOKE ${w}P] devices=${devs} acc_mode=${acc_mod} ==="
    echo "========================================================================"
    "$PY_BIN" "$SCRIPT_DIR/gen_case/gen_case.py" -w "$w" -o "$gdir"

    ASCEND_RT_VISIBLE_DEVICES="$devs" "$PY_BIN" "$SCRIPT_DIR/run.py" \
        -f "$gdir/engram_fetch_SMK.json" -m "$acc_mod" \
        --official_pypath "$OFFICIAL_PYPATH" --ours_pypath "$REPO_ROOT" \
        --out "$w_out" --base_port $((pbase + 10))
    ASCEND_RT_VISIBLE_DEVICES="$devs" "$PY_BIN" "$SCRIPT_DIR/run.py" \
        -f "$gdir/engram_fetch_SPEC.json" -m "$acc_mod" \
        --official_pypath "$OFFICIAL_PYPATH" --ours_pypath "$REPO_ROOT" \
        --out "$w_out" --base_port $((pbase + 14))
    run_dfx_worker "$w" "$devs" 0 $((pbase + 20)) --task OUTL -f "$gdir/engram_fetch_OUTL.json" --out "$w_out"
    run_dfx_worker "$w" "$devs" 0 $((pbase + 22)) --task CONT -f "$gdir/engram_fetch_CONT.json" --out "$w_out"
    run_dfx_worker "$w" "$devs" 1 $((pbase + 24)) --task LIFECYCLE --rounds 10 --out "$w_out"
    echo "=== [SMOKE ${w}P] PASS -> ${w_out} ==="
}

run_atk_for_world() {
    local w="$1"
    local devs
    devs="$(pick_devices_for_world "$w")"
    local w_out="$OUT_DIR/atk_${w}p"
    local gdir="$WORK_ROOT/gen_cases/gen_${w}p"
    local pbase=$((29000 + w * 100 + PORT_OFFSET))
    local acc_mod="go"
    local perf_mod="o"
    if has_official_mode; then
        acc_mod="gon"
        perf_mod="on"
    fi
    mkdir -p "$w_out"

    echo "========================================================================"
    echo "=== [ATK ${w}P] devices=${devs} acc_mode=${acc_mod} perf_mode=${perf_mod} ==="
    echo "========================================================================"
    "$PY_BIN" "$SCRIPT_DIR/gen_case/gen_case.py" -w "$w" -o "$gdir"

    local idx=1
    for scene in SMK ACCU ACCU_UN ACCU_ND SPEC UPB; do
        echo "=== [${w}P ${idx}/11] ${scene} (${acc_mod}) ==="
        ASCEND_RT_VISIBLE_DEVICES="$devs" "$PY_BIN" "$SCRIPT_DIR/run.py" \
            -f "$gdir/engram_fetch_${scene}.json" -m "$acc_mod" \
            --official_pypath "$OFFICIAL_PYPATH" --ours_pypath "$REPO_ROOT" \
            --out "$w_out" --base_port $((pbase + idx * 4))
        idx=$((idx + 1))
    done

    echo "=== [${w}P 7/11] OUTL ==="
    run_dfx_worker "$w" "$devs" 0 $((pbase + 34)) --task OUTL -f "$gdir/engram_fetch_OUTL.json" --out "$w_out"
    echo "=== [${w}P 8/11] CONT ==="
    run_dfx_worker "$w" "$devs" 0 $((pbase + 36)) --task CONT -f "$gdir/engram_fetch_CONT.json" --out "$w_out"
    echo "=== [${w}P 9/11] DETE & LIFECYCLE ==="
    run_dfx_worker "$w" "$devs" 1 $((pbase + 38)) --task DETE -f "$gdir/engram_fetch_DETE.json" --out "$w_out"
    run_dfx_worker "$w" "$devs" 1 $((pbase + 40)) --task LIFECYCLE --rounds 20 --out "$w_out"

    if [ "$SKIP_SANI" -eq 0 ]; then
        if command -v mssanitizer >/dev/null 2>&1; then
            echo "=== [${w}P 10/11] SANI (mssanitizer --tool memcheck) ==="
            run_dfx_worker "$w" "$devs" 0 $((pbase + 41)) --task SANI --out "$WORK_ROOT/sani_prewarm_${w}p" >/dev/null 2>&1 || true
            set +e
            if [ "$w" -eq 1 ]; then
                ASCEND_RT_VISIBLE_DEVICES="$devs" PYTHONPATH="$REPO_ROOT" \
                    RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=$((pbase + 42)) \
                    timeout --signal=TERM --kill-after=30s 600s \
                    mssanitizer --tool memcheck --log-file "$w_out/sani_mssanitizer.log" -- \
                    "$PY_BIN" "$SCRIPT_DIR/execution/run_dfx.py" --task SANI --out "$w_out" > "$w_out/sani_stdout.log" 2>&1
            else
                ASCEND_RT_VISIBLE_DEVICES="$devs" PYTHONPATH="$REPO_ROOT" \
                    timeout --signal=TERM --kill-after=30s 600s \
                    mssanitizer --tool memcheck --log-file "$w_out/sani_mssanitizer.log" -- \
                    "$PY_BIN" -m torch.distributed.run --standalone --nproc_per_node="$w" --master_port=$((pbase + 42)) \
                    "$SCRIPT_DIR/execution/run_dfx.py" --task SANI --out "$w_out" > "$w_out/sani_stdout.log" 2>&1
            fi
            sani_rc=$?
            set -e
            "$PY_BIN" - "$w_out" "$w" "$sani_rc" <<'PY'
import json, pathlib, sys
out = pathlib.Path(sys.argv[1])
w = int(sys.argv[2])
rc = int(sys.argv[3])
log_txt = (out / "sani_mssanitizer.log").read_text(errors="ignore") if (out / "sani_mssanitizer.log").is_file() else ""
std_txt = (out / "sani_stdout.log").read_text(errors="ignore") if (out / "sani_stdout.log").is_file() else ""
wl = json.loads((out / "dfx_SANI_workload.json").read_text()) if (out / "dfx_SANI_workload.json").is_file() else {}
err_lines = [
    ln for ln in (log_txt + "\n" + std_txt).splitlines()
    if ("ERROR" in ln or "====== Error" in ln) and "0 errors" not in ln.lower() and "err99999" not in ln.lower()
]
clean = [ln for ln in log_txt.splitlines() if "engram_fetch" in ln and "No error detected" in ln]
rec = {
    "scene": "SANI", "world": w, "rc": rc, "workload": wl,
    "engram_kernels_clean_count": len(clean), "expected_clean_min": 6 * w,
    "error_line_count": len(err_lines), "error_sample": err_lines[:10],
    "status": "PASS" if (rc == 0 and not err_lines and wl.get("total", 0) > 0 and wl.get("passed_0ulp") == wl.get("total") and len(clean) >= 6 * w) else "FAIL",
}
(out / "dfx_SANI_summary.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
print("SANI_SUMMARY:", json.dumps(rec), flush=True)
if rec["status"] != "PASS":
    sys.exit(1)
PY
        elif [ "$REQUIRE_SANI" -eq 1 ]; then
            echo "ERROR: mssanitizer not found and --require-sani was specified" >&2
            exit 1
        else
            echo "=== [${w}P 10/11] SANI SKIPPED (mssanitizer not found in PATH/CANN) ==="
        fi
    fi

    if [ "$SKIP_PERF" -eq 0 ]; then
        echo "=== [${w}P 11/11] PERF (5+20 Hot-L2 + 256MiB Cold-L2) & MEMO (${perf_mod}) ==="
        ASCEND_RT_VISIBLE_DEVICES="$devs" "$PY_BIN" "$SCRIPT_DIR/run.py" \
            -f "$gdir/engram_fetch_SMK.json" -m "$perf_mod" --prof --cold_prof --memo \
            --official_pypath "$OFFICIAL_PYPATH" --ours_pypath "$REPO_ROOT" \
            --out "$w_out" --base_port $((pbase + 50))
        "$PY_BIN" "$SCRIPT_DIR/analyze_perf_report.py" --out "$w_out" --json_name engram_fetch_SMK
    fi
    echo "=== [ATK ${w}P] COMPLETE -> ${w_out} ==="
}

run_accu_gen_for_world() {
    local w="$1"
    local devs
    devs="$(pick_devices_for_world "$w")"
    local w_out="$OUT_DIR/accu_gen_${w}p"
    local gjson="$WORK_ROOT/gen_cases/engram_fetch_ACCU_GEN_${w}p.json"
    local pbase=$((29800 + w * 10 + PORT_OFFSET))
    mkdir -p "$w_out"

    echo "========================================================================"
    echo "=== [ACCU_GEN ${w}P] 2,100-Case White-Box Branch Coverage (devices=${devs}) ==="
    echo "========================================================================"
    "$PY_BIN" "$SCRIPT_DIR/gen_case/gen_accu_gen.py" -w "$w" -o "$gjson"

    if has_official_mode; then
        (
            export ASCEND_RT_VISIBLE_DEVICES="$devs"
            if [ -n "$OFFICIAL_PYPATH" ]; then export PYTHONPATH="$OFFICIAL_PYPATH"; else unset PYTHONPATH || true; fi
            if [ -n "${OFFICIAL_LD_LIB:-}" ]; then export LD_LIBRARY_PATH="$OFFICIAL_LD_LIB:${LD_LIBRARY_PATH:-}"; fi
            "$PY_BIN" -m torch.distributed.run --standalone --nproc_per_node="$w" --master_port=$((pbase + 1)) \
                "$SCRIPT_DIR/execution/run_accu_gen_dist.py" -m n -f "$gjson" --out "$w_out"
        )
    fi

    (
        export ASCEND_RT_VISIBLE_DEVICES="$devs"
        export PYTHONPATH="$REPO_ROOT"
        export DEEPEP_ENGRAM_ASYNC_LAUNCH=1
        "$PY_BIN" -m torch.distributed.run --standalone --nproc_per_node="$w" --master_port=$((pbase + 2)) \
            "$SCRIPT_DIR/execution/run_accu_gen_dist.py" -m o -f "$gjson" --out "$w_out"
    )
    "$PY_BIN" "$SCRIPT_DIR/comparison/merge_accu_gen.py" -f "$gjson" --out "$w_out"
    rm -f "$w_out"/accu_gen_*_rank_*.jsonl
}

run_dsv41_for_world() {
    local w="$1"
    local devs
    devs="$(pick_devices_for_world "$w")"
    local w_out="$OUT_DIR/dsv41_${w}p"
    local pbase=$((29900 + w * 10 + PORT_OFFSET))
    mkdir -p "$w_out"

    echo "========================================================================"
    echo "=== [DSv4.1 ${w}P] High-Priority + Pad50 + Zipf 1.1 (devices=${devs}) ==="
    echo "========================================================================"
    if has_official_mode; then
        (
            export ASCEND_RT_VISIBLE_DEVICES="$devs"
            if [ -n "$OFFICIAL_PYPATH" ]; then export PYTHONPATH="$OFFICIAL_PYPATH"; else unset PYTHONPATH || true; fi
            if [ -n "${OFFICIAL_LD_LIB:-}" ]; then export LD_LIBRARY_PATH="$OFFICIAL_LD_LIB:${LD_LIBRARY_PATH:-}"; fi
            "$PY_BIN" -m torch.distributed.run --standalone --nproc_per_node="$w" --master_port=$((pbase + 1)) \
                "$SCRIPT_DIR/bench_dsv41.py" --label Official --out "$w_out" --verify-acc
        )
    fi
    (
        export ASCEND_RT_VISIBLE_DEVICES="$devs"
        export PYTHONPATH="$REPO_ROOT"
        export DEEPEP_ENGRAM_ASYNC_LAUNCH=1
        "$PY_BIN" -m torch.distributed.run --standalone --nproc_per_node="$w" --master_port=$((pbase + 2)) \
            "$SCRIPT_DIR/bench_dsv41.py" --label Ours --out "$w_out" --verify-acc
    )
    rm -rf "$w_out/Saved_Prof"
}

run_sku_cores_for_world() {
    local w="$1"
    local devs
    devs="$(pick_devices_for_world "$w")"
    local w_out="$OUT_DIR/sku_cores_${w}p"
    local pbase=$((29700 + w * 10 + PORT_OFFSET))
    mkdir -p "$w_out"

    local hw_aiv
    hw_aiv="$(ASCEND_RT_VISIBLE_DEVICES="$devs" PYTHONPATH="$REPO_ROOT" "$PY_BIN" -c "import torch, torch_npu; torch.npu.set_device(0); from deep_ep.buffers._ubmem import get_device_info; print(get_device_info(0).vec_cores)")"
    local core_list="$SKU_CORES"
    if [ -z "$core_list" ]; then
        core_list="$("$PY_BIN" - "$hw_aiv" <<'PY'
import sys
hw = int(sys.argv[1])
cands = [c for c in (28, 32, 36, 56, 64, 72) if c <= hw]
if hw not in cands:
    cands.append(hw)
print(" ".join(str(c) for c in cands))
PY
)"
    fi

    echo "========================================================================"
    echo "=== [SKU-CORES ${w}P] hw_aiv=${hw_aiv} sweep=[${core_list}] devices=${devs} ==="
    echo "========================================================================"
    local extra_flags=()
    if [ "$SKIP_PERF" -eq 1 ]; then extra_flags+=(--skip-perf); fi
    local ci=0
    for c in $core_list; do
        ci=$((ci + 1))
        (
            export ASCEND_RT_VISIBLE_DEVICES="$devs"
            export PYTHONPATH="$REPO_ROOT"
            export DEEPEP_ENGRAM_ASYNC_LAUNCH=1
            "$PY_BIN" -m torch.distributed.run --standalone --nproc_per_node="$w" --master_port=$((pbase + ci)) \
                "$SCRIPT_DIR/bench_sku_cores.py" --out "$w_out" --vec-cores "$c" "${extra_flags[@]}"
        )
    done
    rm -rf "$w_out"/_prof_sku_*
}

resolve_default_worlds() {
    if [ -n "$WORLDS" ]; then
        echo "$WORLDS"
        return
    fi
    if [ -n "$DEVICES" ]; then
        local cnt
        cnt="$(echo "$DEVICES" | awk -F',' '{print NF}')"
        echo "$cnt"
        return
    fi
    local idle_csv cnt
    idle_csv="$(detect_idle_npus)"
    cnt="$(echo "$idle_csv" | awk -F',' '{print ($0=="" ? 0 : NF)}')"
    case "$MODE" in
        atk|all)
            local out=""
            for cand in 8 4 2 1; do
                if [ "$cnt" -ge "$cand" ]; then out="$out $cand"; fi
            done
            echo "${out# }"
            ;;
        *)
            if [ "$cnt" -ge 4 ]; then echo "4"
            elif [ "$cnt" -ge 2 ]; then echo "2"
            elif [ "$cnt" -ge 1 ]; then echo "1"
            else echo ""; fi
            ;;
    esac
}

if [ "$MODE" = "cpu" ]; then
    run_cpu_tests
    exit 0
fi

setup_cann_env
TARGET_WORLDS="$(resolve_default_worlds)"
if [ -z "$TARGET_WORLDS" ]; then
    echo "ERROR: No idle Ascend NPUs detected (and --devices not set)." >&2
    exit 2
fi

echo "=== Engram Test Runner | mode=${MODE} | worlds=[${TARGET_WORLDS}] | out=${OUT_DIR} ==="

case "$MODE" in
    smoke)
        for w in $TARGET_WORLDS; do run_smoke_for_world "$w"; done
        ;;
    atk)
        for w in $TARGET_WORLDS; do run_atk_for_world "$w"; done
        ;;
    accu-gen)
        for w in $TARGET_WORLDS; do run_accu_gen_for_world "$w"; done
        ;;
    dsv41)
        for w in $TARGET_WORLDS; do run_dsv41_for_world "$w"; done
        ;;
    sku-cores)
        for w in $TARGET_WORLDS; do run_sku_cores_for_world "$w"; done
        ;;
    all)
        run_cpu_tests
        for w in $TARGET_WORLDS; do run_atk_for_world "$w"; done
        first_w="$(echo "$TARGET_WORLDS" | awk '{print $1}')"
        run_accu_gen_for_world "$([ "$first_w" -ge 2 ] && echo 2 || echo 1)"
        run_dsv41_for_world "$([ "$first_w" -ge 4 ] && echo 4 || echo "$first_w")"
        run_sku_cores_for_world "$([ "$first_w" -ge 4 ] && echo 4 || echo "$first_w")"
        ;;
    *)
        echo "Unknown mode: $MODE" >&2
        usage
        exit 2
        ;;
esac

echo "=== ALL REQUESTED ENGRAM TESTS PASSED -> ${OUT_DIR} ==="
