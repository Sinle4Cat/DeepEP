#!/usr/bin/env bash
# Optional 1-click SSH multi-node launcher for scripts/engram_test/run_engram_test.sh.
#
# Launches run_engram_test.sh simultaneously across all listed hosts via passwordless SSH
# (Node 0 becomes MASTER_ADDR). If you do not have SSH between nodes, run
# `run_engram_test.sh --mode multinode --nnodes N --node-rank R --master-addr <IP>`
# directly on each node instead.

set -euo pipefail

HOSTS=""
REPO_DIR=""
MODE="multinode"
NPROC_PER_NODE="8"
MASTER_PORT="29500"
NET_IF=""
SSH_USER=""
SSH_PORT="22"
EXTRA_ARGS=()

usage() {
    cat <<'EOF'
Usage: bash scripts/engram_test/launch_multinode_ssh.sh --hosts "ip0,ip1" --repo /path/to/DeepEP [options] [-- <extra run_engram_test.sh flags>]

Options:
  --hosts "<ip0,ip1,...>"   Comma-separated host IPs/names (first host is rank 0 / MASTER_ADDR)
  --repo <path>             Path to cloned DeepEP repo on every node
  --mode <name>             Test mode (default: multinode; also supports dsv41, sku-cores, accu-gen)
  --nproc-per-node <int>    NPUs per node (default: 8)
  --master-port <int>       Master port on node 0 (default: 29500)
  --net-if <iface>          Network interface for HCCL/Gloo (e.g. eth0, enp189s0f0)
  --ssh-user <user>         SSH user (default: current user)
  --ssh-port <port>         SSH port (default: 22)
  -h, --help                Show help

Example:
  bash scripts/engram_test/launch_multinode_ssh.sh \
      --hosts "10.0.0.1,10.0.0.2" --repo /workspace/DeepEP --nproc-per-node 8 \
      -- --use-installed-official --out /workspace/mn_report
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --hosts) HOSTS="$2"; shift 2 ;;
        --repo) REPO_DIR="$2"; shift 2 ;;
        --mode) MODE="$2"; shift 2 ;;
        --nproc-per-node) NPROC_PER_NODE="$2"; shift 2 ;;
        --master-port) MASTER_PORT="$2"; shift 2 ;;
        --net-if) NET_IF="$2"; shift 2 ;;
        --ssh-user) SSH_USER="$2"; shift 2 ;;
        --ssh-port) SSH_PORT="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        --) shift; EXTRA_ARGS=("$@"); break ;;
        *) EXTRA_ARGS+=("$1"); shift ;;
    esac
done

if [ -z "$HOSTS" ] || [ -z "$REPO_DIR" ]; then
    echo "ERROR: --hosts and --repo are required." >&2
    usage
    exit 2
fi

IFS=',' read -r -a HOST_ARR <<< "$HOSTS"
NNODES="${#HOST_ARR[@]}"
MASTER_ADDR="${HOST_ARR[0]}"

if [ "$NNODES" -lt 2 ]; then
    echo "ERROR: --hosts must contain at least 2 hosts for multi-node launch." >&2
    exit 2
fi

echo "=== Launching multi-node Engram test: ${NNODES} nodes x ${NPROC_PER_NODE}P = $((NNODES * NPROC_PER_NODE))P ==="
echo "    MASTER_ADDR=${MASTER_ADDR}:${MASTER_PORT} | hosts=${HOSTS} | mode=${MODE}"

PIDS=()
for idx in "${!HOST_ARR[@]}"; do
    host="${HOST_ARR[$idx]}"
    target="$host"
    if [ -n "$SSH_USER" ]; then target="${SSH_USER}@${host}"; fi

    cmd=(bash "$REPO_DIR/scripts/engram_test/run_engram_test.sh"
        --mode "$MODE"
        --nnodes "$NNODES"
        --node-rank "$idx"
        --nproc-per-node "$NPROC_PER_NODE"
        --master-addr "$MASTER_ADDR"
        --master-port "$MASTER_PORT"
    )
    if [ -n "$NET_IF" ]; then
        cmd+=(--net-if "$NET_IF")
    fi
    if [ "${#EXTRA_ARGS[@]}" -gt 0 ]; then
        cmd+=("${EXTRA_ARGS[@]}")
    fi

    quoted_cmd="$(printf '%q ' "${cmd[@]}")"
    echo ">>> [node_rank=${idx} @ ${host}] ${quoted_cmd}"
    (
        set -o pipefail
        ssh -p "$SSH_PORT" -o BatchMode=yes -o ServerAliveInterval=30 "$target" "$quoted_cmd" 2>&1 \
            | sed -u "s/^/[node${idx}:${host}] /"
    ) &
    PIDS+=($!)
done

FAIL=0
for pid in "${PIDS[@]}"; do
    if ! wait "$pid"; then
        FAIL=1
    fi
done

if [ "$FAIL" -ne 0 ]; then
    echo "=== MULTI-NODE RUN FAILED (one or more nodes exited non-zero) ===" >&2
    exit 1
fi
echo "=== MULTI-NODE RUN COMPLETE (${NNODES} nodes x ${NPROC_PER_NODE}P) ==="
