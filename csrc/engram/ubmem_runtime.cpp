// Standalone Ascend 950 (DAV_3510) UnifiedBus UBMEM symmetric-memory runtime.
// Built solely on official CANN ACL, HCOMM, HCCL, and TopoAddrInfo C APIs.

#include <acl/acl.h>
#include <acl/acl_rt.h>
#include <hccl/hccl.h>
#include <hccl/hccl_comm.h>
#include <hccl/hccl_rank_graph.h>
#include <hccl/hccl_res.h>
#include <hcomm/hcomm_channel.h>
#include <hcomm/hcomm_res.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <new>
#include <string>
#include <thread>
#include <vector>

extern "C" {
int TopoAddrInfoGetSize(int phyId, size_t* size);
int TopoAddrInfoGet(int phyId, char* rankInfo, size_t* bufSize);
}

namespace {

constexpr int32_t kMaxScaleupRanks = 256;
constexpr size_t kLastErrorCapacity = 512;

thread_local char g_last_error[kLastErrorCapacity] = {};

int32_t set_error(const char* msg, int32_t code = -1) noexcept
{
    if (msg == nullptr) {
        g_last_error[0] = '\0';
    } else {
        (void)std::snprintf(g_last_error, sizeof(g_last_error), "%s", msg);
    }
    return code;
}

int32_t set_error(const std::string& msg, int32_t code = -1) noexcept
{
    return set_error(msg.c_str(), code);
}

void clear_error() noexcept
{
    g_last_error[0] = '\0';
}

struct UbMemDomainCtx {
    int32_t user_dev_id = 0;
    void* local_buf = nullptr;
    uint64_t buf_bytes = 0;
    std::string mem_tag;
    int32_t num_scaleup_ranks = 1;
    bool single_rank = true;

    EndpointHandle endpoint = nullptr;
    HcommMemHandle mem_handle = nullptr;
    std::vector<ChannelHandle> channels;
    std::vector<std::string> channel_names;

    // HCCL rank-graph fallback state (for L0 EID mesh platforms without CLOS L1).
    // CANN 9.3 hccl_res.h exposes HcclCommMemReg without a matching unregister API
    // and hccl_channel.h HcclChannelDestroy supports COMM_ENGINE_CCU only (not AIV),
    // so registered memory and acquired AIV channels remain owned by hccl_comm.
    HcclComm hccl_comm = nullptr;
    HcclMemHandle hccl_mem_handle = nullptr;
    bool hccl_connect_complete = false;
    std::vector<ChannelHandle> hccl_channels;

    std::vector<uint64_t> host_peer_ptrs;
    void* dev_peer_ptrs = nullptr;
    void* dev_error_status = nullptr;
};

int32_t cleanup_ctx(UbMemDomainCtx* ctx, bool preserve_last_error = false) noexcept
{
    if (ctx == nullptr) {
        return 0;
    }
    int32_t first_err = 0;
    bool unregister_failed = false;
    char err_buf[256] = {};

    auto record_err = [&](int32_t code, const char* fmt, int64_t arg0 = 0, int64_t arg1 = 0) noexcept {
        if (first_err == 0) {
            first_err = code;
            (void)std::snprintf(err_buf, sizeof(err_buf), fmt, static_cast<long long>(arg0),
                                static_cast<long long>(arg1));
        }
    };

    auto store_last_error = [&]() noexcept {
        if (!preserve_last_error && err_buf[0] != '\0') {
            (void)std::snprintf(g_last_error, sizeof(g_last_error), "%s", err_buf);
        }
    };

    const aclError dev_rc = aclrtSetDevice(ctx->user_dev_id);
    if (dev_rc != ACL_SUCCESS) {
        // Do not touch device or HCOMM handles on the wrong device context;
        // retain ctx intact so the caller keeps ownership and never frees backing.
        record_err(-50, "aclrtSetDevice(%lld) failed during cleanup: %lld", ctx->user_dev_id,
                   static_cast<int64_t>(dev_rc));
        store_last_error();
        return first_err;
    }

    if (!ctx->channels.empty()) {
        const HcommResult hrc = HcommChannelDestroy(ctx->channels.data(), static_cast<uint32_t>(ctx->channels.size()));
        if (hrc != HCOMM_SUCCESS) {
            unregister_failed = true;
            record_err(-51, "HcommChannelDestroy failed: %lld", static_cast<int64_t>(hrc));
        } else {
            ctx->channels.clear();
        }
    }
    if (ctx->endpoint != nullptr && ctx->mem_handle != nullptr) {
        if (!unregister_failed) {
            const HcommResult hrc = HcommMemUnreg(ctx->endpoint, ctx->mem_handle);
            if (hrc != HCOMM_SUCCESS) {
                unregister_failed = true;
                record_err(-52, "HcommMemUnreg failed: %lld", static_cast<int64_t>(hrc));
            } else {
                ctx->mem_handle = nullptr;
            }
        }
    }
    if (ctx->endpoint != nullptr && !unregister_failed) {
        const HcommResult hrc = HcommEndpointDestroy(ctx->endpoint);
        if (hrc != HCOMM_SUCCESS) {
            record_err(-53, "HcommEndpointDestroy failed: %lld", static_cast<int64_t>(hrc));
        } else {
            ctx->endpoint = nullptr;
        }
    }
    if (ctx->hccl_mem_handle != nullptr && !ctx->hccl_connect_complete) {
        // HcclCommMemReg succeeded before a later connect step failed; CANN 9.3
        // exposes no HcclCommMemUnreg API so backing must stay pinned to hccl_comm.
        unregister_failed = true;
        record_err(-55, "HCCL fallback registration remains owned by hccl_comm after partial connect failure");
    }
    if (ctx->dev_peer_ptrs != nullptr) {
        const aclError arc = aclrtFree(ctx->dev_peer_ptrs);
        if (arc != ACL_SUCCESS) {
            record_err(-54, "aclrtFree(dev_peer_ptrs) failed: %lld", static_cast<int64_t>(arc));
        } else {
            ctx->dev_peer_ptrs = nullptr;
        }
    }
    if (ctx->dev_error_status != nullptr) {
        const aclError arc = aclrtFree(ctx->dev_error_status);
        if (arc != ACL_SUCCESS) {
            record_err(-54, "aclrtFree(dev_error_status) failed: %lld", static_cast<int64_t>(arc));
        } else {
            ctx->dev_error_status = nullptr;
        }
    }
    // Only delete ctx when all owned handles have been safely released.
    if (first_err == 0) {
        delete ctx;
        return 0;
    }
    store_last_error();
    return first_err;
}

struct CtxGuard {
    UbMemDomainCtx* ptr = nullptr;
    void** out_retained_ctx = nullptr;
    explicit CtxGuard(UbMemDomainCtx* p, void** out_ctx = nullptr) noexcept : ptr(p), out_retained_ctx(out_ctx) {}
    ~CtxGuard() noexcept
    {
        if (ptr != nullptr) {
            const int32_t crc = cleanup_ctx(ptr, /*preserve_last_error=*/true);
            if (crc != 0 && out_retained_ctx != nullptr) {
                // Cleanup could not safely unregister/destroy all handles: return
                // the retained ctx to caller so backing memory is never freed early.
                *out_retained_ctx = ptr;
            }
            ptr = nullptr;
        }
    }
    UbMemDomainCtx* release() noexcept
    {
        auto* p = ptr;
        ptr = nullptr;
        return p;
    }
};

template <typename Fn>
int32_t run_c_api(Fn&& fn) noexcept
{
    try {
        return fn();
    } catch (const std::bad_alloc&) {
        return set_error("Host memory allocation failed inside ubmem_runtime", -100);
    } catch (const std::exception& e) {
        (void)std::snprintf(g_last_error, sizeof(g_last_error), "Unhandled C++ exception in ubmem_runtime: %s",
                            e.what() != nullptr ? e.what() : "unknown");
        return -101;
    } catch (...) {
        return set_error("Unknown C++ exception in ubmem_runtime", -102);
    }
}

int32_t wait_channels_ready(const std::vector<ChannelHandle>& channels, int32_t timeout_secs)
{
    if (channels.empty()) {
        return 0;
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_secs);
    std::vector<int32_t> statuses(channels.size(), HCOMM_CHANNEL_STATUS_CONNECTING);

    while (true) {
        const HcommResult rc =
            HcommChannelGetStatus(channels.data(), static_cast<uint32_t>(channels.size()), statuses.data());
        if (rc != HCOMM_SUCCESS) {
            return set_error("HcommChannelGetStatus failed with code " + std::to_string(rc), -10);
        }
        bool all_ready = true;
        for (size_t i = 0; i < statuses.size(); ++i) {
            if (statuses[i] >= HCOMM_CHANNEL_STATUS_FAILED_INTERNAL) {
                return set_error(
                    "HCOMM UBMEM channel " + std::to_string(i) + " failed with status " + std::to_string(statuses[i]),
                    -11);
            }
            if (statuses[i] != HCOMM_CHANNEL_STATUS_READY) {
                all_ready = false;
            }
        }
        if (all_ready) {
            return 0;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            return set_error("Timed out waiting for HCOMM UBMEM channels (" + std::to_string(timeout_secs) + "s)", -12);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

int32_t resolve_remote_mem_in_list(uint32_t num_mems, const CommMem* remote_mems, char* const* mem_tags,
                                   const std::string& expected_tag, uint64_t expected_bytes, uint64_t* out_addr)
{
    uint64_t matched_addr = 0;
    int matches = 0;
    for (uint32_t i = 0; i < num_mems; ++i) {
        if (mem_tags == nullptr || mem_tags[i] == nullptr || remote_mems == nullptr) {
            continue;
        }
        if (std::strcmp(mem_tags[i], expected_tag.c_str()) != 0) {
            continue;
        }
        if (remote_mems[i].size != expected_bytes) {
            continue;
        }
        matched_addr = reinterpret_cast<uint64_t>(remote_mems[i].addr);
        ++matches;
    }
    if (matches != 1 || matched_addr == 0) {
        return set_error("Expected unique remote UBMEM registration for tag '" + expected_tag + "' (" +
                             std::to_string(expected_bytes) + " bytes), got " + std::to_string(matches) + " matches",
                         -14);
    }
    *out_addr = matched_addr;
    return 0;
}

int32_t resolve_remote_mem_addr(ChannelHandle channel, const std::string& expected_tag, uint64_t expected_bytes,
                                uint64_t* out_addr)
{
    uint32_t num_mems = 0;
    CommMem* remote_mems = nullptr;
    char** mem_tags = nullptr;
    const HcommResult rc = HcommChannelGetRemoteMems(channel, &num_mems, &remote_mems, &mem_tags);
    if (rc != HCOMM_SUCCESS) {
        return set_error("HcommChannelGetRemoteMems failed with code " + std::to_string(rc), -13);
    }
    return resolve_remote_mem_in_list(num_mems, remote_mems, mem_tags, expected_tag, expected_bytes, out_addr);
}

int32_t upload_peer_ptrs(UbMemDomainCtx* ctx, uint64_t* out_peer_ptrs)
{
    const size_t ptrs_bytes = ctx->host_peer_ptrs.size() * sizeof(uint64_t);
    if (ctx->dev_peer_ptrs != nullptr) {
        const aclError free_rc = aclrtFree(ctx->dev_peer_ptrs);
        if (free_rc != ACL_SUCCESS) {
            return set_error("aclrtFree(old dev_peer_ptrs) failed: " + std::to_string(free_rc), -8);
        }
        ctx->dev_peer_ptrs = nullptr;
    }
    aclError arc = aclrtMalloc(&ctx->dev_peer_ptrs, ptrs_bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (arc != ACL_SUCCESS) {
        return set_error("aclrtMalloc(dev_peer_ptrs) failed: " + std::to_string(arc), -6);
    }
    arc =
        aclrtMemcpy(ctx->dev_peer_ptrs, ptrs_bytes, ctx->host_peer_ptrs.data(), ptrs_bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    if (arc != ACL_SUCCESS) {
        return set_error("aclrtMemcpy(dev_peer_ptrs) failed: " + std::to_string(arc), -9);
    }
    if (out_peer_ptrs != nullptr) {
        std::memcpy(out_peer_ptrs, ctx->host_peer_ptrs.data(), ptrs_bytes);
    }
    return 0;
}

int32_t find_hccl_ubmem_desc(HcclComm comm, uint32_t layer, uint32_t local_rank, uint32_t peer_rank,
                             HcclMemHandle* mem_handle, int32_t path_mode, HcclChannelDesc* out_desc, bool* out_found)
{
    *out_found = false;
    CommLink* links = nullptr;
    uint32_t num_links = 0;
    const HcclResult rc = HcclRankGraphGetLinks(comm, layer, local_rank, peer_rank, &links, &num_links);
    if (rc != HCCL_SUCCESS) {
        return set_error("HcclRankGraphGetLinks(layer=" + std::to_string(layer) + ", peer=" +
                             std::to_string(peer_rank) + ") failed: " + std::to_string(static_cast<int>(rc)),
                         -40);
    }
    for (uint32_t i = 0; i < num_links; ++i) {
        const CommLink& link = links[i];
        if (link.linkAttr.linkProtocol != COMM_PROTOCOL_UB_MEM) {
            continue;
        }
        const HcclResult irc = HcclChannelDescInit(out_desc, 1);
        if (irc != HCCL_SUCCESS) {
            return set_error("HcclChannelDescInit failed: " + std::to_string(static_cast<int>(irc)), -41);
        }
        out_desc->remoteRank = peer_rank;
        out_desc->channelProtocol = COMM_PROTOCOL_UB_MEM;
        out_desc->localEndpoint.protocol = link.srcEndpointDesc.protocol;
        out_desc->localEndpoint.commAddr = link.srcEndpointDesc.commAddr;
        out_desc->localEndpoint.loc = link.srcEndpointDesc.loc;
        out_desc->remoteEndpoint.protocol = link.dstEndpointDesc.protocol;
        out_desc->remoteEndpoint.commAddr = link.dstEndpointDesc.commAddr;
        out_desc->remoteEndpoint.loc = link.dstEndpointDesc.loc;
        out_desc->notifyNum = 3;
        out_desc->memHandles = mem_handle;
        out_desc->memHandleNum = 1;
        if (path_mode >= 0 && path_mode <= 2) {
            out_desc->ubMemAttr.pathMode = static_cast<uint8_t>(path_mode);
        }
        *out_found = true;
        return 0;
    }
    return 0;
}

}  // namespace

extern "C" {

const char* deepep_ubmem_last_error() noexcept
{
    return g_last_error;
}

uint32_t deepep_ubmem_endpoint_desc_size() noexcept
{
    return static_cast<uint32_t>(sizeof(EndpointDesc));
}

int32_t deepep_ubmem_get_device_info(int32_t user_dev_id, int32_t* out_vec_cores, int32_t* out_cube_cores,
                                     int64_t* out_ub_bytes, int32_t* out_npu_arch)
{
    return run_c_api([&]() -> int32_t {
        clear_error();
        const uint32_t dev = static_cast<uint32_t>(user_dev_id);
        int64_t vec_cores = 0;
        int64_t cube_cores = 0;
        int64_t ub_bytes = 0;
        int64_t npu_arch = 0;

        aclError rc = aclrtGetDeviceInfo(dev, ACL_DEV_ATTR_VECTOR_CORE_NUM, &vec_cores);
        if (rc != ACL_SUCCESS) {
            return set_error("aclrtGetDeviceInfo(VECTOR_CORE_NUM) failed: " + std::to_string(rc), -1);
        }
        rc = aclrtGetDeviceInfo(dev, ACL_DEV_ATTR_CUBE_CORE_NUM, &cube_cores);
        if (rc != ACL_SUCCESS) {
            return set_error("aclrtGetDeviceInfo(CUBE_CORE_NUM) failed: " + std::to_string(rc), -1);
        }
        rc = aclrtGetDeviceInfo(dev, ACL_DEV_ATTR_UBUF_PER_VECTOR_CORE, &ub_bytes);
        if (rc != ACL_SUCCESS) {
            return set_error("aclrtGetDeviceInfo(UBUF_PER_VECTOR_CORE) failed: " + std::to_string(rc), -1);
        }
        rc = aclrtGetDeviceInfo(dev, ACL_DEV_ATTR_NPU_ARCH, &npu_arch);
        if (rc != ACL_SUCCESS) {
            npu_arch = 0;
        }

        if (out_vec_cores != nullptr) {
            *out_vec_cores = static_cast<int32_t>(vec_cores);
        }
        if (out_cube_cores != nullptr) {
            *out_cube_cores = static_cast<int32_t>(cube_cores);
        }
        if (out_ub_bytes != nullptr) {
            *out_ub_bytes = ub_bytes;
        }
        if (out_npu_arch != nullptr) {
            *out_npu_arch = static_cast<int32_t>(npu_arch);
        }
        return 0;
    });
}

int32_t deepep_ubmem_query_local_topo(int32_t user_dev_id, int32_t* out_phy_dev_id, char* out_json, uint64_t* inout_len)
{
    return run_c_api([&]() -> int32_t {
        clear_error();
        if (inout_len == nullptr) {
            return set_error("inout_len must not be null", -2);
        }
        int32_t phy_dev_id = -1;
        aclError arc = aclrtGetPhyDevIdByUserDevId(user_dev_id, &phy_dev_id);
        if (arc != ACL_SUCCESS) {
            return set_error(
                "aclrtGetPhyDevIdByUserDevId(" + std::to_string(user_dev_id) + ") failed: " + std::to_string(arc), -3);
        }
        if (out_phy_dev_id != nullptr) {
            *out_phy_dev_id = phy_dev_id;
        }

        size_t required = 0;
        int trc = TopoAddrInfoGetSize(phy_dev_id, &required);
        if (trc != 0 || required == 0) {
            return set_error(
                "TopoAddrInfoGetSize(phy=" + std::to_string(phy_dev_id) + ") failed: " + std::to_string(trc), -4);
        }
        const uint64_t needed = static_cast<uint64_t>(required) + 1U;
        if (out_json == nullptr || *inout_len < needed) {
            *inout_len = needed;
            return 1;
        }

        size_t buf_sz = required;
        trc = TopoAddrInfoGet(phy_dev_id, out_json, &buf_sz);
        if (trc != 0) {
            return set_error("TopoAddrInfoGet(phy=" + std::to_string(phy_dev_id) + ") failed: " + std::to_string(trc),
                             -5);
        }
        out_json[std::min<uint64_t>(buf_sz, *inout_len - 1U)] = '\0';
        *inout_len = static_cast<uint64_t>(buf_sz);
        return 0;
    });
}

int32_t deepep_ubmem_malloc(uint64_t num_bytes, int32_t prefer_huge1g, int32_t* out_used_huge1g, void** out_ptr)
{
    return run_c_api([&]() -> int32_t {
        clear_error();
        if (num_bytes == 0 || out_ptr == nullptr) {
            return set_error("deepep_ubmem_malloc requires num_bytes > 0 and non-null out_ptr", -2);
        }
        *out_ptr = nullptr;
        void* ptr = nullptr;
        int32_t used_huge1g = 0;
        bool allocated = false;
        aclError rc = ACL_SUCCESS;
        if (prefer_huge1g != 0) {
            rc = aclrtMalloc(&ptr, static_cast<size_t>(num_bytes), ACL_MEM_MALLOC_HUGE1G_ONLY);
            if (rc == ACL_SUCCESS && ptr != nullptr) {
                used_huge1g = 1;
                allocated = true;
            } else {
                ptr = nullptr;
            }
        }
        if (!allocated) {
            rc = aclrtMalloc(&ptr, static_cast<size_t>(num_bytes), ACL_MEM_MALLOC_HUGE_FIRST);
            if (rc != ACL_SUCCESS || ptr == nullptr) {
                return set_error("aclrtMalloc(" + std::to_string(num_bytes) + " bytes) failed: " + std::to_string(rc),
                                 -6);
            }
        }
        if ((reinterpret_cast<uintptr_t>(ptr) & 31U) != 0U) {
            const aclError free_rc = aclrtFree(ptr);
            if (free_rc != ACL_SUCCESS) {
                // Transfer unfreed ownership BEFORE formatting error (stack buffer,
                // zero heap allocation) so bad_alloc can never lose the pointer.
                *out_ptr = ptr;
                char msg[128] = {};
                (void)std::snprintf(msg, sizeof(msg),
                                    "aclrtMalloc returned pointer not 32-byte aligned (rollback aclrtFree failed: %d)",
                                    static_cast<int>(free_rc));
                return set_error(msg, -6);
            }
            return set_error("aclrtMalloc returned pointer not 32-byte aligned", -6);
        }
        rc = aclrtMemset(ptr, static_cast<size_t>(num_bytes), 0, static_cast<size_t>(num_bytes));
        if (rc != ACL_SUCCESS) {
            const aclError free_rc = aclrtFree(ptr);
            if (free_rc != ACL_SUCCESS) {
                *out_ptr = ptr;
                char msg[128] = {};
                (void)std::snprintf(msg, sizeof(msg), "aclrtMemset failed: %d (rollback aclrtFree failed: %d)",
                                    static_cast<int>(rc), static_cast<int>(free_rc));
                return set_error(msg, -7);
            }
            char msg[96] = {};
            (void)std::snprintf(msg, sizeof(msg), "aclrtMemset failed: %d", static_cast<int>(rc));
            return set_error(msg, -7);
        }
        *out_ptr = ptr;
        if (out_used_huge1g != nullptr) {
            *out_used_huge1g = used_huge1g;
        }
        return 0;
    });
}

int32_t deepep_ubmem_free(void* ptr)
{
    return run_c_api([&]() -> int32_t {
        clear_error();
        if (ptr == nullptr) {
            return 0;
        }
        const aclError rc = aclrtFree(ptr);
        if (rc != ACL_SUCCESS) {
            return set_error("aclrtFree failed: " + std::to_string(rc), -8);
        }
        return 0;
    });
}

int32_t deepep_ubmem_free_ref(void** ptr_slot)
{
    return run_c_api([&]() -> int32_t {
        clear_error();
        if (ptr_slot == nullptr || *ptr_slot == nullptr) {
            return 0;
        }
        const aclError rc = aclrtFree(*ptr_slot);
        if (rc != ACL_SUCCESS) {
            return set_error("aclrtFree failed: " + std::to_string(rc), -8);
        }
        // Clear caller's ctypes slot inside C before returning so a Python-side
        // interrupt or MemoryError cannot leave a dangling pointer for retries.
        *ptr_slot = nullptr;
        return 0;
    });
}

int32_t deepep_ubmem_memcpy_d2d(void* dst, const void* src, uint64_t num_bytes, void* stream)
{
    return run_c_api([&]() -> int32_t {
        clear_error();
        if (num_bytes == 0) {
            return 0;
        }
        aclError rc = ACL_SUCCESS;
        if (stream == nullptr) {
            rc = aclrtMemcpy(dst, static_cast<size_t>(num_bytes), src, static_cast<size_t>(num_bytes),
                             ACL_MEMCPY_DEVICE_TO_DEVICE);
        } else {
            rc = aclrtMemcpyAsync(dst, static_cast<size_t>(num_bytes), src, static_cast<size_t>(num_bytes),
                                  ACL_MEMCPY_DEVICE_TO_DEVICE, static_cast<aclrtStream>(stream));
        }
        if (rc != ACL_SUCCESS) {
            return set_error("aclrtMemcpy(D2D) failed: " + std::to_string(rc), -9);
        }
        return 0;
    });
}

int32_t deepep_ubmem_flush_l2()
{
    return run_c_api([&]() -> int32_t {
        clear_error();
        aclError rc = aclrtSynchronizeDevice();
        if (rc != ACL_SUCCESS) {
            return set_error("aclrtSynchronizeDevice failed: " + std::to_string(rc), -9);
        }
        rc = aclrtDeviceL2CacheFlush(nullptr);
        if (rc != ACL_SUCCESS) {
            return set_error("aclrtDeviceL2CacheFlush failed: " + std::to_string(rc), -9);
        }
        return 0;
    });
}

int32_t deepep_ubmem_create_domain(int32_t user_dev_id, void* buf_ptr, uint64_t buf_bytes, const char* mem_tag,
                                   const uint8_t* eid16, int32_t single_rank, uint8_t* out_ep_desc,
                                   uint32_t* inout_ep_desc_len, uint16_t* out_port, void** out_ctx)
{
    return run_c_api([&]() -> int32_t {
        clear_error();
        if (buf_ptr == nullptr || buf_bytes == 0 || mem_tag == nullptr || out_ctx == nullptr) {
            return set_error("Invalid arguments to deepep_ubmem_create_domain", -2);
        }
        *out_ctx = nullptr;
        if (std::strlen(mem_tag) == 0 || std::strlen(mem_tag) > HCOMM_RES_TAG_MAX_LEN) {
            return set_error("mem_tag length out of range", -2);
        }
        if (inout_ep_desc_len != nullptr && *inout_ep_desc_len < sizeof(EndpointDesc)) {
            *inout_ep_desc_len = static_cast<uint32_t>(sizeof(EndpointDesc));
            return set_error("out_ep_desc buffer too small", -2);
        }

        CtxGuard guard(new UbMemDomainCtx(), out_ctx);
        auto* ctx = guard.ptr;
        ctx->user_dev_id = user_dev_id;
        ctx->local_buf = buf_ptr;
        ctx->buf_bytes = buf_bytes;
        ctx->mem_tag = mem_tag;
        ctx->single_rank = (single_rank != 0);

        aclError arc = aclrtSetDevice(user_dev_id);
        if (arc != ACL_SUCCESS) {
            return set_error("aclrtSetDevice(" + std::to_string(user_dev_id) + ") failed: " + std::to_string(arc), -6);
        }
        arc = aclrtMalloc(&ctx->dev_error_status, sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);
        if (arc != ACL_SUCCESS) {
            return set_error("aclrtMalloc(dev_error_status) failed: " + std::to_string(arc), -6);
        }
        arc = aclrtMemset(ctx->dev_error_status, sizeof(int32_t), 0, sizeof(int32_t));
        if (arc != ACL_SUCCESS) {
            return set_error("aclrtMemset(dev_error_status) failed: " + std::to_string(arc), -7);
        }

        if (ctx->single_rank) {
            if (out_ep_desc != nullptr) {
                std::memset(out_ep_desc, 0, sizeof(EndpointDesc));
            }
            if (inout_ep_desc_len != nullptr) {
                *inout_ep_desc_len = static_cast<uint32_t>(sizeof(EndpointDesc));
            }
            if (out_port != nullptr) {
                *out_port = 0;
            }
            *out_ctx = guard.release();
            return 0;
        }

        if (eid16 == nullptr || out_ep_desc == nullptr || out_port == nullptr) {
            return set_error("Multi-rank UBMEM domain requires eid16, out_ep_desc, out_port", -2);
        }

        uint32_t desc_num = 0;
        HcommResult hrc = HcommEndpointGetDescNum(user_dev_id, &desc_num);
        if (hrc != HCOMM_SUCCESS || desc_num == 0) {
            return set_error("HcommEndpointGetDescNum(" + std::to_string(user_dev_id) +
                                 ") failed: rc=" + std::to_string(hrc) + ", count=" + std::to_string(desc_num),
                             -20);
        }
        std::vector<EndpointDesc> descs(desc_num);
        uint32_t capacity = desc_num;
        hrc = HcommEndpointGetDescs(user_dev_id, &capacity, descs.data());
        if (hrc != HCOMM_SUCCESS) {
            return set_error("HcommEndpointGetDescs failed: " + std::to_string(hrc), -21);
        }
        descs.resize(capacity);

        bool found = false;
        EndpointDesc chosen{};
        for (const auto& candidate : descs) {
            if (candidate.protocol == COMM_PROTOCOL_UBC_CTP &&
                std::memcmp(candidate.commAddr.raws, eid16, COMM_ADDR_EID_LEN) == 0) {
                chosen = candidate;
                found = true;
                break;
            }
        }
        if (!found) {
            for (const auto& candidate : descs) {
                if (candidate.protocol == COMM_PROTOCOL_UB_MEM &&
                    std::memcmp(candidate.commAddr.raws, eid16, COMM_ADDR_EID_LEN) == 0) {
                    chosen = candidate;
                    found = true;
                    break;
                }
            }
        }
        if (!found) {
            return set_error("No matching UBC_CTP/UB_MEM endpoint descriptor found for local scale-up EID", -22);
        }

        chosen.protocol = COMM_PROTOCOL_UB_MEM;
        hrc = HcommEndpointCreate(&chosen, &ctx->endpoint);
        if (hrc != HCOMM_SUCCESS) {
            return set_error("HcommEndpointCreate(UB_MEM) failed: " + std::to_string(hrc), -23);
        }

        CommMem comm_mem{};
        comm_mem.type = COMM_MEM_TYPE_DEVICE;
        comm_mem.addr = buf_ptr;
        comm_mem.size = buf_bytes;
        hrc = HcommMemReg(ctx->endpoint, ctx->mem_tag.c_str(), &comm_mem, &ctx->mem_handle);
        if (hrc != HCOMM_SUCCESS) {
            return set_error("HcommMemReg(UB_MEM) failed: " + std::to_string(hrc), -24);
        }

        uint32_t listen_port = 0;
        hrc = HcommEndpointGetListenPort(ctx->endpoint, &listen_port);
        if (hrc != HCOMM_SUCCESS || listen_port == 0 || listen_port > 65535U) {
            return set_error("HcommEndpointGetListenPort failed: rc=" + std::to_string(hrc) +
                                 ", port=" + std::to_string(listen_port),
                             -25);
        }

        std::memcpy(out_ep_desc, &chosen, sizeof(EndpointDesc));
        if (inout_ep_desc_len != nullptr) {
            *inout_ep_desc_len = static_cast<uint32_t>(sizeof(EndpointDesc));
        }
        *out_port = static_cast<uint16_t>(listen_port);
        *out_ctx = guard.release();
        return 0;
    });
}

int32_t deepep_ubmem_connect_peers(void* ctx_ptr, int32_t rank_idx, int32_t num_scaleup_ranks,
                                   const uint8_t* peer_ep_descs, uint32_t ep_desc_len, const uint16_t* peer_ports,
                                   int32_t timeout_secs, int32_t path_mode, uint64_t* out_peer_ptrs)
{
    return run_c_api([&]() -> int32_t {
        clear_error();
        if (ctx_ptr == nullptr) {
            return set_error("ctx_ptr must not be null", -2);
        }
        if (num_scaleup_ranks <= 0 || num_scaleup_ranks > kMaxScaleupRanks) {
            return set_error("num_scaleup_ranks out of [1, 256]", -2);
        }
        if (rank_idx < 0) {
            return set_error("rank_idx must be >= 0", -2);
        }
        if (path_mode < -1 || path_mode > 2) {
            return set_error("path_mode must be -1 (default) or in [0, 2]", -2);
        }
        if (timeout_secs <= 0) {
            timeout_secs = 120;
        }

        auto* ctx = static_cast<UbMemDomainCtx*>(ctx_ptr);
        const aclError dev_rc = aclrtSetDevice(ctx->user_dev_id);
        if (dev_rc != ACL_SUCCESS) {
            return set_error(
                "aclrtSetDevice(" + std::to_string(ctx->user_dev_id) + ") failed: " + std::to_string(dev_rc), -6);
        }
        ctx->num_scaleup_ranks = num_scaleup_ranks;
        ctx->host_peer_ptrs.assign(static_cast<size_t>(num_scaleup_ranks), 0ULL);

        const int32_t block_start = (rank_idx / num_scaleup_ranks) * num_scaleup_ranks;
        const int32_t self_slot = rank_idx - block_start;
        ctx->host_peer_ptrs[static_cast<size_t>(self_slot)] = reinterpret_cast<uint64_t>(ctx->local_buf);

        if (num_scaleup_ranks > 1) {
            if (ctx->single_rank || ctx->endpoint == nullptr || ctx->mem_handle == nullptr) {
                return set_error("Domain was not created for direct HCOMM multi-rank UBMEM", -26);
            }
            if (peer_ep_descs == nullptr || peer_ports == nullptr || ep_desc_len != sizeof(EndpointDesc)) {
                return set_error("Invalid peer endpoint descriptor array", -2);
            }

            const size_t num_peers = static_cast<size_t>(num_scaleup_ranks - 1);
            std::vector<HcommChannelDesc> descs(num_peers);
            std::vector<int32_t> peer_slots(num_peers);
            ctx->channel_names.resize(num_peers);

            size_t ch_idx = 0;
            for (int32_t slot = 0; slot < num_scaleup_ranks; ++slot) {
                if (slot == self_slot) {
                    continue;
                }
                const int32_t peer_rank = block_start + slot;
                const int32_t lo = std::min(rank_idx, peer_rank);
                const int32_t hi = std::max(rank_idx, peer_rank);
                const int32_t server_slot = std::min(self_slot, slot);
                if (peer_ports[slot] == 0) {
                    return set_error("Peer rank " + std::to_string(peer_rank) + " has listen_port == 0", -27);
                }

                ctx->channel_names[ch_idx] = ctx->mem_tag + "/ubmem/" + std::to_string(lo) + "-" + std::to_string(hi);
                if (ctx->channel_names[ch_idx].size() > HCOMM_CHANNEL_NAME_MAX_LEN) {
                    return set_error("UBMEM channel name exceeds HCOMM limit", -28);
                }

                HcommChannelDesc& desc = descs[ch_idx];
                HcommResult hrc = HcommChannelDescInit(&desc, 1);
                if (hrc != HCOMM_SUCCESS) {
                    return set_error("HcommChannelDescInit failed: " + std::to_string(hrc), -29);
                }
                std::memcpy(&desc.remoteEndpoint, peer_ep_descs + static_cast<size_t>(slot) * sizeof(EndpointDesc),
                            sizeof(EndpointDesc));
                desc.memHandles = &ctx->mem_handle;
                desc.memHandleNum = 1;
                desc.role = (rank_idx < peer_rank) ? HCOMM_SOCKET_ROLE_SERVER : HCOMM_SOCKET_ROLE_CLIENT;
                desc.port = peer_ports[server_slot];
                desc.channelName = ctx->channel_names[ch_idx].c_str();
                if (path_mode >= 0 && path_mode <= 2) {
                    desc.ubMemAttr.pathMode = static_cast<uint8_t>(path_mode);
                }
                peer_slots[ch_idx] = slot;
                ++ch_idx;
            }

            ctx->channels.resize(num_peers, 0ULL);
            const HcommResult hrc = HcommChannelCreate(ctx->endpoint, COMM_ENGINE_AIV, descs.data(),
                                                       static_cast<uint32_t>(num_peers), ctx->channels.data());
            if (hrc != HCOMM_SUCCESS) {
                ctx->channels.clear();
                return set_error("HcommChannelCreate(UB_MEM) failed: " + std::to_string(hrc), -30);
            }

            const int32_t wrc = wait_channels_ready(ctx->channels, timeout_secs);
            if (wrc != 0) {
                return wrc;
            }

            for (size_t i = 0; i < num_peers; ++i) {
                uint64_t remote_addr = 0;
                const int32_t rrc =
                    resolve_remote_mem_addr(ctx->channels[i], ctx->mem_tag, ctx->buf_bytes, &remote_addr);
                if (rrc != 0) {
                    return rrc;
                }
                ctx->host_peer_ptrs[static_cast<size_t>(peer_slots[i])] = remote_addr;
            }
        }

        return upload_peer_ptrs(ctx, out_peer_ptrs);
    });
}

int32_t deepep_ubmem_connect_peers_hccl(void* ctx_ptr, const char* hccl_comm_name, int32_t rank_idx,
                                        int32_t num_scaleup_ranks, int32_t path_mode, uint64_t* out_peer_ptrs)
{
    return run_c_api([&]() -> int32_t {
        clear_error();
        if (ctx_ptr == nullptr || hccl_comm_name == nullptr || hccl_comm_name[0] == '\0') {
            return set_error("deepep_ubmem_connect_peers_hccl requires ctx_ptr and hccl_comm_name", -2);
        }
        if (num_scaleup_ranks <= 0 || num_scaleup_ranks > kMaxScaleupRanks) {
            return set_error("num_scaleup_ranks out of [1, 256]", -2);
        }
        if (rank_idx < 0) {
            return set_error("rank_idx must be >= 0", -2);
        }
        if (path_mode < -1 || path_mode > 2) {
            return set_error("path_mode must be -1 (default) or in [0, 2]", -2);
        }

        auto* ctx = static_cast<UbMemDomainCtx*>(ctx_ptr);
        const aclError dev_rc = aclrtSetDevice(ctx->user_dev_id);
        if (dev_rc != ACL_SUCCESS) {
            return set_error(
                "aclrtSetDevice(" + std::to_string(ctx->user_dev_id) + ") failed: " + std::to_string(dev_rc), -6);
        }
        if (ctx->mem_tag.size() > HCCL_RES_TAG_MAX_LEN) {
            return set_error("mem_tag exceeds HCCL_RES_TAG_MAX_LEN", -2);
        }

        ctx->num_scaleup_ranks = num_scaleup_ranks;
        ctx->host_peer_ptrs.assign(static_cast<size_t>(num_scaleup_ranks), 0ULL);

        const int32_t block_start = (rank_idx / num_scaleup_ranks) * num_scaleup_ranks;
        const int32_t self_slot = rank_idx - block_start;
        ctx->host_peer_ptrs[static_cast<size_t>(self_slot)] = reinterpret_cast<uint64_t>(ctx->local_buf);

        if (num_scaleup_ranks > 1) {
            HcclResult rc = HcclCommGetHandleWithName(hccl_comm_name, &ctx->hccl_comm);
            if (rc != HCCL_SUCCESS || ctx->hccl_comm == nullptr) {
                return set_error("HcclCommGetHandleWithName failed: " + std::to_string(static_cast<int>(rc)), -42);
            }

            CommMem comm_mem{};
            comm_mem.type = COMM_MEM_TYPE_DEVICE;
            comm_mem.addr = ctx->local_buf;
            comm_mem.size = ctx->buf_bytes;
            rc = HcclCommMemReg(ctx->hccl_comm, ctx->mem_tag.c_str(), &comm_mem, &ctx->hccl_mem_handle);
            if (rc != HCCL_SUCCESS) {
                return set_error("HcclCommMemReg failed: " + std::to_string(static_cast<int>(rc)), -43);
            }

            uint32_t* layers = nullptr;
            uint32_t num_layers = 0;
            rc = HcclRankGraphGetLayers(ctx->hccl_comm, &layers, &num_layers);
            if (rc != HCCL_SUCCESS || num_layers == 0 || layers == nullptr) {
                return set_error("HcclRankGraphGetLayers failed: " + std::to_string(static_cast<int>(rc)), -44);
            }

            std::vector<uint32_t> candidates(layers, layers + num_layers);
            if (candidates.size() > 1) {
                std::swap(candidates[0], candidates[1]);
            }

            const size_t num_peers = static_cast<size_t>(num_scaleup_ranks - 1);
            std::vector<HcclChannelDesc> descs;
            std::vector<int32_t> peer_slots;
            for (const uint32_t layer : candidates) {
                std::vector<HcclChannelDesc> trial;
                std::vector<int32_t> trial_slots;
                trial.reserve(num_peers);
                trial_slots.reserve(num_peers);
                bool all_ok = true;
                for (int32_t slot = 0; slot < num_scaleup_ranks; ++slot) {
                    if (slot == self_slot) {
                        continue;
                    }
                    const uint32_t peer_rank = static_cast<uint32_t>(block_start + slot);
                    HcclChannelDesc desc{};
                    bool found = false;
                    const int32_t frc =
                        find_hccl_ubmem_desc(ctx->hccl_comm, layer, static_cast<uint32_t>(rank_idx), peer_rank,
                                             &ctx->hccl_mem_handle, path_mode, &desc, &found);
                    if (frc != 0) {
                        return frc;
                    }
                    if (!found) {
                        all_ok = false;
                        break;
                    }
                    trial.push_back(desc);
                    trial_slots.push_back(slot);
                }
                if (all_ok) {
                    descs = std::move(trial);
                    peer_slots = std::move(trial_slots);
                    break;
                }
            }
            if (descs.size() != num_peers) {
                return set_error("No HCCL rank-graph layer provides UB_MEM links to all scale-up peers", -45);
            }

            ctx->hccl_channels.assign(num_peers, 0ULL);
            rc = HcclChannelAcquire(ctx->hccl_comm, COMM_ENGINE_AIV, descs.data(), static_cast<uint32_t>(num_peers),
                                    ctx->hccl_channels.data());
            if (rc != HCCL_SUCCESS) {
                ctx->hccl_channels.clear();
                return set_error("HcclChannelAcquire(UB_MEM) failed: " + std::to_string(static_cast<int>(rc)), -46);
            }

            for (size_t i = 0; i < num_peers; ++i) {
                uint32_t num_mems = 0;
                CommMem* remote_mems = nullptr;
                char** mem_tags = nullptr;
                rc =
                    HcclChannelGetRemoteMems(ctx->hccl_comm, ctx->hccl_channels[i], &num_mems, &remote_mems, &mem_tags);
                if (rc != HCCL_SUCCESS) {
                    return set_error("HcclChannelGetRemoteMems failed: " + std::to_string(static_cast<int>(rc)), -47);
                }
                uint64_t remote_addr = 0;
                const int32_t rrc = resolve_remote_mem_in_list(num_mems, remote_mems, mem_tags, ctx->mem_tag,
                                                               ctx->buf_bytes, &remote_addr);
                if (rrc != 0) {
                    return rrc;
                }
                ctx->host_peer_ptrs[static_cast<size_t>(peer_slots[i])] = remote_addr;
            }
        }

        const int32_t urc = upload_peer_ptrs(ctx, out_peer_ptrs);
        if (urc == 0) {
            ctx->hccl_connect_complete = true;
        }
        return urc;
    });
}

int32_t deepep_ubmem_get_device_ptrs(void* ctx_ptr, uint64_t* out_peer_ptrs_dev, uint64_t* out_error_dev)
{
    return run_c_api([&]() -> int32_t {
        clear_error();
        if (ctx_ptr == nullptr) {
            return set_error("ctx_ptr must not be null", -2);
        }
        auto* ctx = static_cast<UbMemDomainCtx*>(ctx_ptr);
        if (out_peer_ptrs_dev != nullptr) {
            *out_peer_ptrs_dev = reinterpret_cast<uint64_t>(ctx->dev_peer_ptrs);
        }
        if (out_error_dev != nullptr) {
            *out_error_dev = reinterpret_cast<uint64_t>(ctx->dev_error_status);
        }
        return 0;
    });
}

int32_t deepep_ubmem_check_error(void* ctx_ptr, int32_t clear_flag, int32_t* out_error_code)
{
    return run_c_api([&]() -> int32_t {
        clear_error();
        if (ctx_ptr == nullptr || out_error_code == nullptr) {
            return set_error("Invalid arguments to deepep_ubmem_check_error", -2);
        }
        auto* ctx = static_cast<UbMemDomainCtx*>(ctx_ptr);
        aclError arc = aclrtSetDevice(ctx->user_dev_id);
        if (arc != ACL_SUCCESS) {
            return set_error("aclrtSetDevice(" + std::to_string(ctx->user_dev_id) + ") failed: " + std::to_string(arc),
                             -6);
        }
        int32_t code = 0;
        arc = aclrtMemcpy(&code, sizeof(code), ctx->dev_error_status, sizeof(code), ACL_MEMCPY_DEVICE_TO_HOST);
        if (arc != ACL_SUCCESS) {
            return set_error("aclrtMemcpy(error_status) failed: " + std::to_string(arc), -9);
        }
        if (clear_flag != 0 && code != 0) {
            arc = aclrtMemset(ctx->dev_error_status, sizeof(int32_t), 0, sizeof(int32_t));
            if (arc != ACL_SUCCESS) {
                return set_error("aclrtMemset(clear error_status) failed: " + std::to_string(arc), -7);
            }
        }
        *out_error_code = code;
        return 0;
    });
}

int32_t deepep_ubmem_destroy_domain(void* ctx_ptr)
{
    return run_c_api([&]() -> int32_t {
        clear_error();
        return cleanup_ctx(static_cast<UbMemDomainCtx*>(ctx_ptr));
    });
}

int32_t deepep_ubmem_destroy_domain_ref(void** ctx_slot)
{
    return run_c_api([&]() -> int32_t {
        clear_error();
        if (ctx_slot == nullptr || *ctx_slot == nullptr) {
            return 0;
        }
        const int32_t rc = cleanup_ctx(static_cast<UbMemDomainCtx*>(*ctx_slot));
        if (rc == 0) {
            // Clear caller's ctypes slot inside C before returning so a Python-side
            // interrupt or MemoryError cannot trigger double-delete on retry.
            *ctx_slot = nullptr;
        }
        return rc;
    });
}

}  // extern "C"
