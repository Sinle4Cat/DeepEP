# EngramBuffer 跨环境测试指南（`test/engram-fetch-suite`）

本分支基于 PR 分支 `feat/engram-fetch`（提交 `3a10690`），额外提供零硬编码、开箱即用的全套测试与性能验收脚本（位于 `scripts/engram_test/`），适用于任意 Ascend 950DT（**28C / 32C / 36C**，**1P / 2P / 4P / 8P**）裸机或容器环境。

- **独立运行模式（默认）**：无需安装官方 `DeepEP-Ascend`，直接与 CPU FP64/0-ULP Golden 校验并输出我方性能/显存指标。
- **双标杆对比模式（可选）**：传入 `--official-pypath <目录>` 或 `--use-installed-official`（当容器 `site-packages` 已预装官方 `deep_ep` 时），自动执行三路双标杆精度（`g + n + o`）及 Official vs Ours 性能/HBM 对比。

## 1. 拉取测试分支

```bash
git clone -b test/engram-fetch-suite https://github.com/Sinle4Cat/DeepEP.git
cd DeepEP
```

## 2. 常用测试命令

### 2.1 无 NPU 环境：CPU 单元测试与契约检查（~20s）

```bash
bash scripts/engram_test/run_engram_test.sh --mode cpu
```

### 2.2 任意 Ascend 950 环境：快速多卡冒烟（~2 min）

自动探测 CANN、空闲卡并跑 `SMK + SPEC + OUTL + CONT + LIFECYCLE`：

```bash
# 自动选择空闲卡（默认优先 4P / 2P / 1P）
bash scripts/engram_test/run_engram_test.sh --mode smoke

# 或显式指定卡数与设备
bash scripts/engram_test/run_engram_test.sh --mode smoke --worlds "4" --devices 0,1,2,3
```

### 2.3 全量 1P / 2P / 4P / 8P ATK L2 验收（11 阶段）

覆盖 `SMK(27) + ACCU(60) + ACCU_UN(12) + ACCU_ND(12) + SPEC(15) + UPB(6)` + `OUTL / CONT / DETE / LIFECYCLE / SANI(mssanitizer)` + `PERF(Hot/Cold-L2) / MEMO`：

```bash
# 1) 独立模式（无需官方 DeepEP）跑 1P / 2P / 4P / 8P
bash scripts/engram_test/run_engram_test.sh --mode atk --worlds "8 4 2 1" --out ./report_atk

# 2) 双标杆对比模式（容器 site-packages 已装官方 DeepEP-Ascend）
bash scripts/engram_test/run_engram_test.sh --mode atk --worlds "8 4 2 1" \
    --use-installed-official --out ./report_atk_dual

# 3) 双标杆对比模式（指定官方 DeepEP 源码/安装目录）
bash scripts/engram_test/run_engram_test.sh --mode atk --worlds "4" --devices 0,1,2,3 \
    --official-pypath /path/to/official_deepep --out ./report_atk_4p

# 4) 仅测精度 + DFX（跳过耗时较长的 Profiler / SANI）
bash scripts/engram_test/run_engram_test.sh --mode atk --worlds "4" --skip-perf --skip-sani
```

### 2.4 2,100 用例白盒全分支精度泛化（`ACCU_GEN`）

覆盖 14 组极端几何（`L=1..4`、`E=1..96`、`H=32B..4096B`、非 32B 对齐、非 2 次幂）、35 个核函数分支、8 类空洞、5 类跨卡路由：

```bash
# 独立模式（2P 或 4P）
bash scripts/engram_test/run_engram_test.sh --mode accu-gen --worlds "2" --out ./report_accu_gen

# 双标杆对比模式
bash scripts/engram_test/run_engram_test.sh --mode accu-gen --worlds "2" --use-installed-official --out ./report_accu_gen
```

### 2.5 DeepSeek V4.1 高优 Shape + 半满图（`pad50`）+ Zipf 1.1 专项

```bash
bash scripts/engram_test/run_engram_test.sh --mode dsv41 --worlds "4" --out ./report_dsv41
# 若需对比官方：追加 --use-installed-official 或 --official-pypath <dir>
```

### 2.6 Ascend 950DT 28C / 32C / 36C 及切核 AIV 适配与性能扫描

自动探测当前设备最大 AIV 核数（如 28C=56、32C=64、36C=72），遍历 `<= hw_aiv` 的 `{28, 32, 36, 56, 64, 72}` 档位验证 0-ULP 精度与 Hot/Cold-L2 性能：

```bash
# 自动按当前机器规格遍历全部合法核数档位
bash scripts/engram_test/run_engram_test.sh --mode sku-cores --worlds "4" --out ./report_sku

# 或手动指定核数档位（例如在 32C 机器上仅测 28/32/56/64 AIV）
bash scripts/engram_test/run_engram_test.sh --mode sku-cores --worlds "4" --sku-cores "28 32 56 64" --out ./report_sku
```

### 2.7 一键全套执行

```bash
bash scripts/engram_test/run_engram_test.sh --mode all --out ./report_all
```

## 3. 环境适配与常见参数

- **Python 虚拟环境**：通过 `--python /opt/di-venv/bin/python` 或环境变量 `PYTHON_BIN=/path/to/python` 指定。
- **CANN 路径**：脚本自动检测 `$ASCEND_HOME_PATH`、`/usr/local/Ascend/cann*` 与 `/usr/local/Ascend/ascend-toolkit`，并自动补充 `mssanitizer` 路径；若环境未装 `mssanitizer`，默认跳过 `SANI`（传入 `--require-sani` 可强制失败）。
- **无编译器离线缓存测试**：预热一次后，导出 `DEEPEP_ENGRAM_CACHE_DIR=<缓存目录>` 与 `DEEPEP_ENGRAM_JIT_DISABLE=1` 即可验证离线缓存命中。
- **多任务并跑端口隔离**：在同一主机并行运行多组测试时，通过 `--port-offset 1000` 与显式 `--devices` 隔离端口与卡号。
