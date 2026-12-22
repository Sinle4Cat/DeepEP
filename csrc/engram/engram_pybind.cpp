// Thin C++ pybind11 hot-path launcher and zero-copy UBMEM tensor wrapper for
// DeepEP's Ascend 950 EngramBuffer. Compiled lazily via the Engram JIT cache
// when torch_npu C++ headers are present; CPU-only environments fall back to
// the pure-Python ctypes path automatically.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <iterator>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#if __has_include("torch_npu/csrc/core/npu/NPUFunctions.h")
#include "torch_npu/csrc/core/npu/NPUFunctions.h"
#define DEEPEP_ENGRAM_HAS_NPU_SYNC 1
#else
#define DEEPEP_ENGRAM_HAS_NPU_SYNC 0
#endif

#if __has_include("torch_npu/csrc/framework/OpCommand.h")
#include "torch_npu/csrc/framework/OpCommand.h"
#define DEEPEP_ENGRAM_HAS_OP_COMMAND 1
#else
#define DEEPEP_ENGRAM_HAS_OP_COMMAND 0
#endif

namespace py = pybind11;

namespace deepep::engram {
namespace {

using LaunchFn = int32_t (*)(void*, void*, int32_t*, int64_t, const uint64_t*, int32_t*, int16_t*, int16_t*, int64_t,
                             int64_t, int64_t, int32_t, int32_t, void*);

thread_local std::vector<const void*> g_active_fetchers_on_thread;

inline bool is_python_finalizing() noexcept
{
#if PY_VERSION_HEX >= 0x030D0000
    return Py_IsFinalizing() != 0;
#else
    return _Py_IsFinalizing() != 0;
#endif
}

// GIL-safe Python object owner attached to torch::from_blob deleters and async
// OpCommand captures so UBMEM storage and JIT shared libraries outlive any
// returned view tensor or queued host dispatch.
struct PyKeepAlive {
    py::object obj;

    explicit PyKeepAlive(py::object o) : obj(std::move(o)) {}

    ~PyKeepAlive()
    {
        if (!obj) {
            return;
        }
        if (Py_IsInitialized() && !is_python_finalizing()) {
            py::gil_scoped_acquire gil;
            obj = py::object();
        } else {
            obj.release();
        }
    }
};

class EngramLayerHook {
public:
    EngramLayerHook(torch::Tensor data, torch::Tensor sf, bool use_fp8)
        : data_(std::move(data)), sf_(std::move(sf)), use_fp8_(use_fp8)
    {
    }

    py::object operator()() const
    {
        if (use_fp8_) {
            return py::make_tuple(data_, sf_);
        }
        return py::cast(data_);
    }

private:
    torch::Tensor data_;
    torch::Tensor sf_;
    bool use_fp8_;
};

torch::Tensor make_ubmem_recv_tensor(uint64_t recv_ptr, int64_t num_layers, int64_t num_max_tokens, int64_t width,
                                     bool use_fp8, int device_index, py::object owner)
{
    if (recv_ptr == 0) {
        throw py::value_error("recv_ptr must be non-null");
    }
    if (num_layers <= 0 || num_max_tokens <= 0 || width <= 0) {
        throw py::value_error("recv tensor dimensions must be positive");
    }
    if (device_index < 0) {
        throw py::value_error("device_index must be non-negative");
    }
    auto keepalive = std::make_shared<PyKeepAlive>(std::move(owner));
    const auto dtype = use_fp8 ? torch::kFloat8_e4m3fn : torch::kBFloat16;
    const auto dev = c10::Device(c10::DeviceType::PrivateUse1, static_cast<c10::DeviceIndex>(device_index));
    return torch::from_blob(
        reinterpret_cast<void*>(static_cast<uintptr_t>(recv_ptr)), {num_layers, num_max_tokens, width},
        [keepalive](void*) {}, torch::TensorOptions().dtype(dtype).device(dev));
}

class EngramFastFetcher {
public:
    EngramFastFetcher(uint64_t fn_ptr, uint64_t storage_ptr, uint64_t recv_ptr, int64_t sym_base_addr,
                      uint64_t peer_ptrs_dev, uint64_t error_status_dev, uint64_t sf_ptr, int64_t num_layers,
                      int64_t num_max_tokens, int64_t num_entries_per_token, int64_t hidden, int64_t elem_size,
                      int64_t num_sf_packs, int32_t rank_idx, int device_index, bool use_async_queue, py::object owner)
        : launch_fn_(reinterpret_cast<LaunchFn>(static_cast<uintptr_t>(fn_ptr))),
          storage_ptr_(reinterpret_cast<void*>(static_cast<uintptr_t>(storage_ptr))),
          recv_ptr_(reinterpret_cast<void*>(static_cast<uintptr_t>(recv_ptr))),
          sym_base_addr_(sym_base_addr),
          peer_ptrs_dev_(reinterpret_cast<const uint64_t*>(static_cast<uintptr_t>(peer_ptrs_dev))),
          error_status_dev_(reinterpret_cast<int32_t*>(static_cast<uintptr_t>(error_status_dev))),
          sf_ptr_(reinterpret_cast<int16_t*>(static_cast<uintptr_t>(sf_ptr))),
          num_layers_(num_layers),
          num_max_tokens_(num_max_tokens),
          num_entries_per_token_(num_entries_per_token),
          hidden_(hidden),
          elem_size_(elem_size),
          num_sf_packs_(num_sf_packs),
          num_layer_bytes_(num_max_tokens * num_entries_per_token * hidden * elem_size),
          rank_idx_(rank_idx),
          device_index_(device_index),
          use_fp8_(num_sf_packs > 0),
          use_async_queue_(use_async_queue),
          keepalive_(std::make_shared<PyKeepAlive>(std::move(owner)))
    {
        if (launch_fn_ == nullptr || storage_ptr_ == nullptr || recv_ptr_ == nullptr || peer_ptrs_dev_ == nullptr ||
            error_status_dev_ == nullptr) {
            throw py::value_error("EngramFastFetcher requires non-null launcher and device pointers");
        }
        if (use_fp8_ && sf_ptr_ == nullptr) {
            throw py::value_error("FP8 EngramFastFetcher requires a non-null sf_ptr");
        }
        if (num_layers_ <= 0 || num_max_tokens_ <= 0 || num_entries_per_token_ <= 0 || hidden_ <= 0 ||
            (elem_size_ != 1 && elem_size_ != 2)) {
            throw py::value_error("Invalid EngramFastFetcher geometry");
        }
        if (device_index_ < 0) {
            throw py::value_error("device_index must be non-negative");
        }
    }

    ~EngramFastFetcher()
    {
        closed_.store(true, std::memory_order_release);
    }

    bool is_active_on_current_thread() const noexcept
    {
        return std::find(g_active_fetchers_on_thread.begin(), g_active_fetchers_on_thread.end(),
                         static_cast<const void*>(this)) != g_active_fetchers_on_thread.end();
    }

    // Atomically block new launches, drain any concurrent fetch() host calls
    // and queued async OpCommand tasks on the domain device, then release the
    // keepalive reference on the caller thread before Python finalization.
    void close()
    {
        if (is_active_on_current_thread()) {
            throw std::runtime_error("Cannot close EngramFastFetcher re-entrantly from fetch() on the same thread");
        }
        // Use seq_cst Dekker ordering against ActiveCallGuard::fetch_add +
        // closed_.load in fetch() so ARM64 cannot reorder StoreLoad across threads.
        closed_.store(true, std::memory_order_seq_cst);
        {
            py::gil_scoped_release release;
            std::lock_guard<std::mutex> lk(close_mu_);
            while (active_calls_.load(std::memory_order_seq_cst) != 0) {
                std::this_thread::yield();
            }
            if (!synced_) {
#if DEEPEP_ENGRAM_HAS_NPU_SYNC
                const auto dev =
                    c10::Device(c10::DeviceType::PrivateUse1, static_cast<c10::DeviceIndex>(device_index_));
                c10::DeviceGuard dev_guard(dev);
                c10_npu::npuSynchronizeDevice();
#endif
                synced_ = true;
            }
        }
        keepalive_.reset();
    }

    py::list fetch(const torch::Tensor& indices, bool use_tma_aligned_col_major_sf) const
    {
        struct ActiveCallGuard {
            std::atomic<int64_t>& counter;
            const void* owner;
            ActiveCallGuard(std::atomic<int64_t>& c, const void* o) : counter(c), owner(o)
            {
                g_active_fetchers_on_thread.push_back(owner);
                counter.fetch_add(1, std::memory_order_seq_cst);
            }
            ~ActiveCallGuard()
            {
                counter.fetch_sub(1, std::memory_order_release);
                if (!g_active_fetchers_on_thread.empty() && g_active_fetchers_on_thread.back() == owner) {
                    g_active_fetchers_on_thread.pop_back();
                } else {
                    auto it =
                        std::find(g_active_fetchers_on_thread.rbegin(), g_active_fetchers_on_thread.rend(), owner);
                    if (it != g_active_fetchers_on_thread.rend()) {
                        g_active_fetchers_on_thread.erase(std::next(it).base());
                    }
                }
            }
        };

        ActiveCallGuard call_guard(active_calls_, static_cast<const void*>(this));
        if (closed_.load(std::memory_order_seq_cst)) {
            throw std::runtime_error("EngramFastFetcher has been closed");
        }
        auto keepalive = keepalive_;
        if (!keepalive) {
            throw std::runtime_error("EngramFastFetcher has been closed");
        }

        if (indices.dim() != 3 || indices.scalar_type() != torch::kInt32) {
            throw py::value_error("indices must be a 3D int32 tensor");
        }
        if (!indices.is_contiguous() || indices.device().type() != c10::DeviceType::PrivateUse1) {
            throw py::value_error("indices must be a contiguous NPU tensor");
        }
        if (indices.device().index() != static_cast<c10::DeviceIndex>(device_index_)) {
            throw py::value_error("indices device index does not match EngramBuffer device");
        }

        const int64_t num_layers = indices.size(0);
        const int64_t num_tokens = indices.size(1);
        const int64_t entries_per_token = indices.size(2);
        if (num_layers != num_layers_) {
            throw py::value_error("indices.size(0) does not match configured layers");
        }
        if (num_tokens < 0 || num_tokens > num_max_tokens_) {
            throw py::value_error("indices.size(1) exceeds num_max_tokens");
        }
        if (entries_per_token != num_entries_per_token_) {
            throw py::value_error("indices.size(2) does not match configured entries_per_token");
        }

        const auto dev = indices.device();
        const auto dev_idx = dev.index();
        const int64_t sf_width = entries_per_token * num_sf_packs_;
        int64_t sf_token_stride = 0;
        int64_t sf_hidden_stride = 0;
        int64_t sf_layer_stride = 0;
        torch::Tensor sf_backing;
        if (use_fp8_) {
            sf_token_stride = use_tma_aligned_col_major_sf ? 1 : sf_width;
            sf_hidden_stride = use_tma_aligned_col_major_sf ? num_tokens : 1;
            sf_layer_stride = num_tokens * sf_width;
            // Allocate via native PyTorch NPUCachingAllocator (matching upstream
            // DeepEP-Ascend) so cross-stream consumers and record_stream() remain
            // race-free without manual pool reuse hazards.
            c10::DeviceGuard dev_guard(dev);
            sf_backing =
                torch::empty({num_layers, sf_layer_stride}, torch::TensorOptions().dtype(torch::kInt16).device(dev));
        }

        // Launch the device kernel before constructing per-layer view tensors and
        // Python hook objects so host view setup overlaps with NPU execution.
        if (num_tokens > 0) {
            c10::DeviceGuard dev_guard(dev);
            const int32_t tokens_i32 = static_cast<int32_t>(num_tokens);
            const auto launch_fn = launch_fn_;
            void* const storage_ptr = storage_ptr_;
            void* const recv_ptr = recv_ptr_;
            const int64_t sym_base_addr = sym_base_addr_;
            const uint64_t* const peer_ptrs_dev = peer_ptrs_dev_;
            int32_t* const error_status_dev = error_status_dev_;
            int16_t* const sf_ptr = sf_ptr_;
            const int32_t rank_idx = rank_idx_;

#if DEEPEP_ENGRAM_HAS_OP_COMMAND
            if (use_async_queue_) {
                // Capture indices, sf_backing, and keepalive by value so backing
                // tensors, UBMEM storage, and the JIT shared library remain valid
                // until the async PTA dispatch executes.
                aclrtStream raw_stream = c10_npu::getCurrentNPUStream(dev_idx).stream(false);
                at_npu::native::OpCommand::RunOpApiV2(
                    "deepep_engram_fetch",
                    [launch_fn, storage_ptr, recv_ptr, indices, sym_base_addr, peer_ptrs_dev, error_status_dev, sf_ptr,
                     sf_backing, keepalive, sf_token_stride, sf_hidden_stride, sf_layer_stride, tokens_i32, rank_idx,
                     raw_stream]() -> int {
                        int16_t* fetched_sf_ptr = sf_backing.defined() ? sf_backing.data_ptr<int16_t>() : nullptr;
                        return launch_fn(storage_ptr, recv_ptr, indices.data_ptr<int32_t>(), sym_base_addr,
                                         peer_ptrs_dev, error_status_dev, sf_ptr, fetched_sf_ptr, sf_token_stride,
                                         sf_hidden_stride, sf_layer_stride, tokens_i32, rank_idx,
                                         static_cast<void*>(raw_stream));
                    });
            } else
#endif
            {
                aclrtStream stream = c10_npu::getCurrentNPUStream(dev_idx).stream();
                int16_t* fetched_sf_ptr = sf_backing.defined() ? sf_backing.data_ptr<int16_t>() : nullptr;
                const int32_t rc =
                    launch_fn(storage_ptr, recv_ptr, indices.data_ptr<int32_t>(), sym_base_addr, peer_ptrs_dev,
                              error_status_dev, sf_ptr, fetched_sf_ptr, sf_token_stride, sf_hidden_stride,
                              sf_layer_stride, tokens_i32, rank_idx, static_cast<void*>(stream));
                if (rc != 0) {
                    throw std::runtime_error("deepep_launch_engram_fetch returned error code " + std::to_string(rc));
                }
            }
        }

        const auto fetched_dtype = use_fp8_ ? torch::kFloat8_e4m3fn : torch::kBFloat16;
        const auto data_opts = torch::TensorOptions().dtype(fetched_dtype).device(dev);
        const int64_t data_width = entries_per_token * hidden_;
        auto* const recv_base = static_cast<uint8_t*>(recv_ptr_);

        py::list hooks(num_layers);
        for (int64_t layer_idx = 0; layer_idx < num_layers; ++layer_idx) {
            auto layer_keep = keepalive;
            torch::Tensor layer_data = torch::from_blob(
                recv_base + layer_idx * num_layer_bytes_, {num_tokens, data_width},
                [layer_keep = std::move(layer_keep)](void*) {}, data_opts);
            torch::Tensor layer_sf;
            if (use_fp8_) {
                layer_sf =
                    sf_backing[layer_idx].as_strided({num_tokens, sf_width}, {sf_token_stride, sf_hidden_stride});
            }
            hooks[layer_idx] = py::cast(EngramLayerHook(std::move(layer_data), std::move(layer_sf), use_fp8_));
        }
        return hooks;
    }

    bool has_op_command() const
    {
        return DEEPEP_ENGRAM_HAS_OP_COMMAND != 0;
    }

private:
    LaunchFn launch_fn_;
    void* storage_ptr_;
    void* recv_ptr_;
    int64_t sym_base_addr_;
    const uint64_t* peer_ptrs_dev_;
    int32_t* error_status_dev_;
    int16_t* sf_ptr_;
    int64_t num_layers_;
    int64_t num_max_tokens_;
    int64_t num_entries_per_token_;
    int64_t hidden_;
    int64_t elem_size_;
    int64_t num_sf_packs_;
    int64_t num_layer_bytes_;
    int32_t rank_idx_;
    int device_index_;
    bool use_fp8_;
    bool use_async_queue_;
    mutable std::atomic<bool> closed_{false};
    mutable std::atomic<int64_t> active_calls_{0};
    mutable std::mutex close_mu_;
    bool synced_{false};
    std::shared_ptr<PyKeepAlive> keepalive_;
};

}  // namespace
}  // namespace deepep::engram

PYBIND11_MODULE(_deepep_engram_ext, m)
{
    m.doc() = "DeepEP Ascend 950 Engram C++ pybind11 fast launcher";
    m.attr("HAS_OP_COMMAND") = (DEEPEP_ENGRAM_HAS_OP_COMMAND != 0);
    m.def("make_ubmem_recv_tensor", &deepep::engram::make_ubmem_recv_tensor, py::arg("recv_ptr"), py::arg("num_layers"),
          py::arg("num_max_tokens"), py::arg("width"), py::arg("use_fp8"), py::arg("device_index"), py::arg("owner"));

    py::class_<deepep::engram::EngramLayerHook>(m, "EngramLayerHook")
        .def("__call__", &deepep::engram::EngramLayerHook::operator());

    py::class_<deepep::engram::EngramFastFetcher>(m, "EngramFastFetcher")
        .def(py::init<uint64_t, uint64_t, uint64_t, int64_t, uint64_t, uint64_t, uint64_t, int64_t, int64_t, int64_t,
                      int64_t, int64_t, int64_t, int32_t, int, bool, py::object>(),
             py::arg("fn_ptr"), py::arg("storage_ptr"), py::arg("recv_ptr"), py::arg("sym_base_addr"),
             py::arg("peer_ptrs_dev"), py::arg("error_status_dev"), py::arg("sf_ptr"), py::arg("num_layers"),
             py::arg("num_max_tokens"), py::arg("num_entries_per_token"), py::arg("hidden"), py::arg("elem_size"),
             py::arg("num_sf_packs"), py::arg("rank_idx"), py::arg("device_index"), py::arg("use_async_queue"),
             py::arg("owner"))
        .def("fetch", &deepep::engram::EngramFastFetcher::fetch, py::arg("indices"),
             py::arg("use_tma_aligned_col_major_sf") = true)
        .def("close", &deepep::engram::EngramFastFetcher::close)
        .def("is_active_on_current_thread", &deepep::engram::EngramFastFetcher::is_active_on_current_thread)
        .def_property_readonly("has_op_command", &deepep::engram::EngramFastFetcher::has_op_command);
}
