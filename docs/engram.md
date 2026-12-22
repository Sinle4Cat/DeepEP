# Engram UBMEM 分布式查表（`EngramBuffer`）

`deep_ep.EngramBuffer`（定义于 `deep_ep.buffers.engram`，通过 `deep_ep.__getattr__` 按需懒导出）面向 Ascend 950（`DAV_3510`）UnifiedBus（UBMEM）Scale-Up 对称内存域，提供 DeepSeek Engram 跨卡分布式嵌入表查表拉取能力，并严格保持与上游 `deepseek-ai/DeepEP-Ascend` 一致的输入输出参数与 hook 返回语义。

## 特性与边界

- **完全对齐上游接口**：`EngramBuffer.__init__`（含 `num_rdma_storage_size` 兼容别名）、`get_storage_size_hint`、`get_theoretical_config`、`set_config`、`write`、`fetch(indices, num_qps=0, use_tma_aligned_col_major_sf=True) -> List[Callable]`、`destroy` 与上游签名逐项一致。
- **独立 CANN 运行时**：基于 CANN `libhcomm` / `libhccl` / `libtopoaddrinfo` / `libascendcl` 与 `bisheng` 按需 JIT 编译运行，不依赖 SHMEM 运行库或 DeepJIT，不改动既有 V1/V2 EP Buffer 接口契约。
- **拓扑自适应**：通过 `TopoAddrInfoGet` 自动发现物理拓扑，支持 CLOS Layer-1 交换域（单机 4P/8P、16P 及同 UB 平面多机，最高 256 卡）与 Layer-0 EID Full-Mesh 平台。
- **0-ULP 逐位等价**：支持 `torch.bfloat16` 与 `torch.float8_e4m3fn`（配 16-bit Scale Factor），合法非负索引须落在当前卡所属 Scale-Up 域 `[domain_start * N_l, (domain_start + num_scaleup_ranks) * N_l)` 内；负索引（如 `-1`）视为空洞跳过读写，保持输出缓冲原有内容不变。

## 接口原型

```python
from deep_ep import EngramBuffer

class EngramBuffer:
    def __init__(
        self,
        group: dist.ProcessGroup,
        num_gpu_bytes: int,
        num_rdma_storage_bytes: int,
        use_cpu_rdma_storage: bool,
        num_allocated_qps: int,
        qp_depth: int,
        restrict_rd_atomic: bool = False,
        allow_hybrid_mode: bool = True,
        sl_idx: Optional[int] = None,
        num_gpu_timeout_secs: int = 100,
        explicitly_destroy: bool = False,
        *,
        use_huge1g_page: bool = True,
    ) -> None: ...

    @staticmethod
    def get_storage_size_hint(
        group: dist.ProcessGroup,
        num_entries_per_layer: List[int],
        hidden: int,
        num_max_tokens: int,
        num_entries_per_token: int,
        dtype: torch.dtype = torch.bfloat16,
        num_sf_packs: int = 0,
    ) -> Tuple[int, int]: ...

    @staticmethod
    def get_theoretical_config(
        group: dist.ProcessGroup,
        num_layers: int,
        num_max_tokens: int,
        num_entries_per_token: int,
        num_max_read_requests_per_qp: int = 16,
    ) -> Tuple[int, int, bool]: ...

    def set_config(
        self,
        num_entries_per_layer: List[int],
        hidden: int,
        num_max_tokens: int,
        num_entries_per_token: int,
        dtype: torch.dtype = torch.bfloat16,
        num_sf_packs: int = 0,
    ) -> None: ...

    def write(
        self,
        storages: List[torch.Tensor],
        sfs: Optional[List[torch.Tensor]] = None,
    ) -> None: ...

    def fetch(
        self,
        indices: torch.Tensor,
        num_qps: int = 0,
        use_tma_aligned_col_major_sf: bool = True,
    ) -> List[Callable]: ...

    def destroy(self) -> None: ...
```

### 返回值约定

- `get_storage_size_hint(...)` 返回 `(num_gpu_bytes, num_rdma_storage_bytes)`（均按 `2 MiB` 向上对齐）。
- `get_theoretical_config(...)` 返回 `(0, 0, False)`。
- `fetch(indices, num_qps=0, use_tma_aligned_col_major_sf=True)` 在当前 NPU 流上异步发射并返回长度为 `num_layers` 的 hook 列表 `hooks`（数据视图复用接收缓冲，在下一次 `fetch` 覆写前有效）：
  - BF16 模式：`hooks[l]()` 返回 `fetched[l]`（形状 `[T, E * H]`，`bfloat16`）；
  - FP8 模式：`hooks[l]()` 返回 `(fetched[l], fetched_sf[l])`，其中 `fetched_sf[l]` 形状 `[T, E * num_sf_packs]`（`int16`），`use_tma_aligned_col_major_sf=True` 时 stride 为 `(1, T)`，`False` 时为 `(E * num_sf_packs, 1)`。

## 环境变量

| 变量 | 说明 | 默认值 |
| --- | --- | --- |
| `DEEPEP_ENGRAM_CACHE_DIR` | 运行时与核函数磁盘 JIT 缓存根目录（回退 `DEEPEP_JIT_CACHE_DIR`） | `~/.cache/deep_ep/engram_jit` |
| `DEEPEP_ENGRAM_JIT_DISABLE` | 设为 `1`/`true`/`on` 时禁止运行期编译，仅允许命中缓存（回退 `DEEPEP_JIT_DISABLE`） | 关闭 |
| `DEEPEP_ENGRAM_NUM_VEC_CORES` | 可选覆盖核函数发射的 AIV 核数（`0` 或未设置表示使用设备默认全部 AIV） | `0` |
| `DEEPEP_ENGRAM_DISABLE_PYBIND` | 设为 `1` 时禁用 C++ pybind11 快速发射扩展，回退纯 Python `ctypes` 路径 | 关闭 |
| `DEEPEP_ENGRAM_ASYNC_LAUNCH` | 设为 `0` 时在 pybind11 扩展中使用同步流排空发射，默认走 `OpCommand::RunOpApiV2` 异步任务队列 | 开启 |
| `DEEPEP_UBMEM_PATH_MODE` | 可选 UB_MEM `pathMode`（`0` 默认、`1` 单路径、`2` 多路径） | 未设置 |
| `DEEPEP_UBMEM_BACKEND` | 建链后端选择：`auto` / `hcomm` / `hccl` | `auto` |

## 调用示例

```python
import os
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
from deep_ep import EngramBuffer

local_rank = int(os.environ.get("LOCAL_RANK", "0"))
torch.npu.set_device(local_rank)
dist.init_process_group(backend="hccl")
group = dist.group.WORLD

entries_per_layer = [1024, 1536]
hidden = 256
num_sf_packs = 4
entries_per_token = 24
max_tokens = 384

num_gpu_bytes, num_rdma_storage_bytes = EngramBuffer.get_storage_size_hint(
    group, entries_per_layer, hidden, max_tokens, entries_per_token,
    dtype=torch.float8_e4m3fn, num_sf_packs=num_sf_packs,
)
num_qps, qp_depth, restrict_rd_atomic = EngramBuffer.get_theoretical_config(
    group, len(entries_per_layer), max_tokens, entries_per_token,
)
buf = EngramBuffer(
    group, num_gpu_bytes, num_rdma_storage_bytes,
    use_cpu_rdma_storage=False,
    num_allocated_qps=num_qps,
    qp_depth=qp_depth,
    restrict_rd_atomic=restrict_rd_atomic,
    explicitly_destroy=True,
)
buf.set_config(
    entries_per_layer, hidden, max_tokens, entries_per_token,
    dtype=torch.float8_e4m3fn, num_sf_packs=num_sf_packs,
)

world = dist.get_world_size(group)
storages = [
    torch.randn((n, hidden), dtype=torch.bfloat16, device="npu").to(torch.float8_e4m3fn)
    for n in entries_per_layer
]
sfs = [
    torch.randint(-30000, 30000, (world * n, num_sf_packs), dtype=torch.int16, device="npu")
    for n in entries_per_layer
]
buf.write(storages, sfs)

# 索引须落在当前卡所属 Scale-Up 域 [domain_start * n, (domain_start + num_scaleup_ranks) * n) 内
domain_start = buf.rank_idx - buf.scaleup_rank_idx
indices = torch.stack(
    [
        torch.randint(
            domain_start * n,
            (domain_start + buf.num_scaleup_ranks) * n,
            (6, entries_per_token),
            dtype=torch.int32,
            device="npu",
        )
        for n in entries_per_layer
    ],
    dim=0,
)
hooks = buf.fetch(indices, num_qps=0, use_tma_aligned_col_major_sf=True)
layer0_x, layer0_sf = hooks[0]()

buf.destroy()
dist.destroy_process_group()
```

## 源码与测试

- 原生实现：`csrc/engram/engram_fetch.hpp`、`csrc/engram/ubmem_runtime.cpp`、`csrc/engram/engram_pybind.cpp`（wheel 构建时通过根 `CMakeLists.txt` 安装至 `deep_ep/_engram_src/`；含 `torch_npu` C++ 头文件时按需 JIT 编译 pybind11 快速发射扩展并零拷贝复用 UBMEM `num_gpu_bytes` 接收区，纯 CPU 环境自动回退 Python 路径）
- Python 封装与 CPU 标杆：`deep_ep/buffers/engram.py`、`deep_ep/buffers/_ubmem.py`
- Host 单元测试：

```bash
python -m pytest tests/engram/test_engram_fetch.py -q
```
