# EngramBuffer 单机与跨机多节点测试指南（`test/engram-fetch-suite`）

本分支基于 PR 分支 `feat/engram-fetch`（提交 `3a10690`），提供零硬编码、开箱即用的单机与跨机全套测试与性能验收脚本（位于 `scripts/engram_test/`），适用于任意 Ascend 950DT（**28C / 32C / 36C**，单机 **1P/2P/4P/8P** 及跨机 **2×8P=16P / 4×8P=32P / … 最高 256P**）裸机或容器环境。

- **独立运行模式（默认）**：无需安装官方 `DeepEP-Ascend`，直接与 CPU FP64/0-ULP Golden 校验并输出我方性能/显存指标。
- **双标杆对比模式（可选）**：传入 `--official-pypath <目录>` 或 `--use-installed-official`（当容器 `site-packages` 已预装官方 `deep_ep` 时），自动执行三路双标杆精度（`g + n + o`）及 Official vs Ours 性能/HBM 对比。

## 1. 拉取测试分支（跨机需在每台节点上拉取同一提交）

```bash
git clone -b test/engram-fetch-suite https://github.com/Sinle4Cat/DeepEP.git
cd DeepEP
```

---

## 2. 跨机多节点测试（2×8P=16P / 4×8P=32P 等，无需共享存储）

`scripts/engram_test/test_multinode.py` 采用全流式内存标杆设计，**节点间不需要 NFS / 共享 `/dev/shm`**，每次运行自动完成 4 个阶段并将完整报告汇聚到 Rank 0：

1. **Stage 0 跨机拓扑自检**：打印每台主机、每张卡的 `num_scaleout_ranks / num_scaleup_ranks / domain_start / comm_backend (hcomm/hccl) / instance_id / plane_id / huge1g / hw_aiv`，明确汇报是否成功组建**跨节点单 UB Scale-Up 域**（传入 `--require-cross-node-scaleup` 时，若未能组成跨机单 UB 域会直接报错退出）。
2. **Stage 1 跨机 0-ULP 精度验证**（`fp8_col / fp8_row / bf16` × 3 组几何 `L=1/2/4, H=128/256/512, E=8/16/24`）：
   - **`cross_host_only`**：强制 100% 跨节点远端读取（Node 0 仅读 Node 1，Node 1 仅读 Node 0），直击跨机 UB 互联数据完整性；
   - **`hotspot_remote_host` / `pad50_cross_host` / `zipf_1.1`**：跨机热点拥塞与半满图错峰校验；
   - **`special_all_ranks` / `holes_50pct` / `all_holes` / `T0_empty`**：覆盖全节点全部 rank 的 row-0 `NaN/Inf/-0/extrema` 保位与空洞保留。
3. **Stage 2 跨机 DFX & 生命周期长稳**：`OUTL`（异常拦截+恢复不挂死）、`CONT`（非连续视图拒绝）、`DETE`（3 轮逐位一致）、`LIFECYCLE`（10 轮跨机建链→跨节点 0-ULP 查表→集体销毁，校验全节点 HBM 零泄漏）。
4. **Stage 3 跨机 Cold-L2 / Hot-L2 性能与 HBM 对比**：全节点全 rank 同步 `5+20` Hot-L2（25 组轮换 indices）+ `256 MiB` Flush Cold-L2（覆盖 `uniform`、`cross_host_only`、`pad50`、`zipf_1.1`，`B1..B64` + `Prefill 1K/4K/16K`）与 `aclrtGetMemInfo` HBM 统计；开启双标杆模式时自动输出 `Official vs Ours` 加速比与 SHA-256 逐位一致性核对。

### 方式 A：各节点分别启动（推荐，不依赖免密 SSH，兼容 K8s / Volcano / Slurm）

假设两台机器为 `Node 0 (IP: 10.0.0.1)` 和 `Node 1 (IP: 10.0.0.2)`，每台 8 卡，互联管理网卡为 `eth0`（用 `ip -br a` 查看实际网卡名）：

```bash
# ===== 在 Node 0 上执行 =====
bash scripts/engram_test/run_engram_test.sh \
    --mode multinode \
    --nnodes 2 --node-rank 0 --nproc-per-node 8 \
    --master-addr 10.0.0.1 --master-port 29500 \
    --net-if eth0 \
    --require-cross-node-scaleup \
    --out ./report_16p

# ===== 同时在 Node 1 上执行 =====
bash scripts/engram_test/run_engram_test.sh \
    --mode multinode \
    --nnodes 2 --node-rank 1 --nproc-per-node 8 \
    --master-addr 10.0.0.1 --master-port 29500 \
    --net-if eth0 \
    --require-cross-node-scaleup \
    --out ./report_16p
```

- **若容器预装了官方 `DeepEP-Ascend`，想跑跨机双标杆性能/精度对比**：在两台机器命令末尾同时追加 `--use-installed-official`（或 `--official-pypath /path/to/official_deepep`）。
- **若只测跨机拓扑 + 0-ULP 精度 + DFX（快速验证 ~3 分钟）**：追加 `--skip-perf`。
- **若在 2×4P / 4×8P 规模测试**：只需修改 `--nnodes` 与 `--nproc-per-node`（以及可选 `--devices 0,1,2,3`）。
- **跨机跑 DSv4.1 / SKU 核数扫描**：同样支持 `--mode dsv41` 或 `--mode sku-cores` 搭配 `--nnodes 2 --node-rank 0/1 --nproc-per-node 8 --master-addr <IP>`。

### 方式 B：免密 SSH 一键从 Node 0 拉起所有节点

```bash
bash scripts/engram_test/launch_multinode_ssh.sh \
    --hosts "10.0.0.1,10.0.0.2" \
    --repo /path/to/DeepEP \
    --nproc-per-node 8 \
    --net-if eth0 \
    -- --require-cross-node-scaleup --out /path/to/report_16p
# 如需对比官方，在 `--` 后追加 `--use-installed-official` 或 `--official-pypath <dir>`
```

### 跨机排查要点

- **多网卡服务器必传 `--net-if`**：会自动设置 `HCCL_SOCKET_IFNAME`、`GLOO_SOCKET_IFNAME`、`TP_SOCKET_IFNAME`，避免 `dist.init_process_group` 选错管理/Docker 虚拟网卡超时。
- **跨机建链超时**：默认 `HCCL_CONNECT_TIMEOUT=600`，且 HCOMM/UBMEM 监听端口需确保节点间安全组/防火墙互通。
- **多 Scale-Up 域场景**：若两台机器属于不同 UB 平面（`num_scaleout_ranks > 1`），去掉 `--require-cross-node-scaleup` 后脚本会自动在各节点所属 Scale-Up 域 `[domain_start * N_l, (domain_start + num_scaleup_ranks) * N_l)` 内完成验证并打印域划分明细。

---

## 3. 单机测试命令（CPU / 冒烟 / 1-2-4-8P ATK / ACCU_GEN / DSv4.1 / 950DT SKU）

### 3.1 无 NPU 环境：CPU 单元测试与契约检查（~20s）

```bash
bash scripts/engram_test/run_engram_test.sh --mode cpu
```

### 3.2 快速多卡冒烟（~2 min）

```bash
bash scripts/engram_test/run_engram_test.sh --mode smoke
# 或指定卡数/设备/Python 路径：
bash scripts/engram_test/run_engram_test.sh --mode smoke --worlds "4" --devices 0,1,2,3 --python /opt/di-venv/bin/python
```

### 3.3 单机全量 1P / 2P / 4P / 8P ATK L2 验收（11 阶段）

```bash
# 独立模式（无需官方 DeepEP）
bash scripts/engram_test/run_engram_test.sh --mode atk --worlds "8 4 2 1" --out ./report_atk

# 双标杆对比模式（对比预装官方 DeepEP-Ascend）
bash scripts/engram_test/run_engram_test.sh --mode atk --worlds "8 4 2 1" \
    --use-installed-official --out ./report_atk_dual

# 仅跑精度 + DFX（跳过 Profiler / SANI）
bash scripts/engram_test/run_engram_test.sh --mode atk --worlds "4" --skip-perf --skip-sani
```

### 3.4 2,100 用例白盒全分支精度泛化（`ACCU_GEN`）

```bash
bash scripts/engram_test/run_engram_test.sh --mode accu-gen --worlds "2" --out ./report_accu_gen
```

### 3.5 DSv4.1 高优 Shape + 半满图（`pad50`）+ Zipf 1.1 专项

```bash
bash scripts/engram_test/run_engram_test.sh --mode dsv41 --worlds "4" --out ./report_dsv41
```

### 3.6 Ascend 950DT 28C / 32C / 36C 及切核 AIV 适配与性能扫描

```bash
bash scripts/engram_test/run_engram_test.sh --mode sku-cores --worlds "4" --out ./report_sku
```
