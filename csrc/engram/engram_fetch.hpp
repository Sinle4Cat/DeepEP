// Standalone Ascend 950 (DAV_3510) UnifiedBus UBMEM Engram fetch kernel
// (0-ULP bitwise equivalent; requires only CANN kernel_operator.h and c_api/asc_simd.h).
#pragma once

#include <climits>
#include <cstdint>

#include <kernel_operator.h>
#include <c_api/asc_simd.h>
#include <utils/debug/asc_assert.h>

#define DEEPEP_ENGRAM_STATIC_ASSERT(...) static_assert(__VA_ARGS__)

namespace deepep::engram {

using sf_pack_t = int16_t;

static constexpr int kNumMaxScaleupRanks = 256;
static constexpr int kNumUbAlignmentBytes = 32;
static constexpr int32_t kErrInvalidCommMetadata = 1;
static constexpr int32_t kErrInvalidArgument = 2;

namespace math {

template <typename T>
constexpr __aicore__ __forceinline__ T min(T a, T b)
{
    return a < b ? a : b;
}

template <typename T>
constexpr __aicore__ __forceinline__ T max(T a, T b)
{
    return a > b ? a : b;
}

template <typename T>
constexpr __aicore__ __forceinline__ T align(T value, T alignment)
{
    return (value + alignment - 1) / alignment * alignment;
}

template <typename T>
constexpr __aicore__ __forceinline__ bool is_power_of_2(T value)
{
    return value > 0 and (value & (value - 1)) == 0;
}

template <typename DstT, typename SrcT>
constexpr __aicore__ __forceinline__ DstT* advance_ptr(__gm__ SrcT* ptr, int64_t byte_offset)
{
    return reinterpret_cast<DstT*>(reinterpret_cast<__gm__ uint8_t*>(ptr) + byte_offset);
}

template <typename DstT, typename SrcT>
constexpr __aicore__ __forceinline__ DstT* advance_ptr(__ubuf__ SrcT* ptr, int64_t byte_offset)
{
    return reinterpret_cast<DstT*>(reinterpret_cast<__ubuf__ uint8_t*>(ptr) + byte_offset);
}

}  // namespace math

template <int kHiddenBytes, int kEntriesPerToken, int... kEntriesPack>
struct EngramLayout {
    static constexpr int kNumLayers = sizeof...(kEntriesPack);

    static constexpr __aicore__ __forceinline__ int get_num_entries(const int layer_idx)
    {
        constexpr int kNumEntriesPerLayer[kNumLayers] = {kEntriesPack...};
        return kNumEntriesPerLayer[layer_idx];
    }

    static constexpr __aicore__ __forceinline__ int64_t get_num_prefix_entries(const int layer_idx)
    {
        int64_t num_prefix_entries = 0;
        for (int i = 0; i < layer_idx; ++i) num_prefix_entries += get_num_entries(i);
        return num_prefix_entries;
    }

    static constexpr __aicore__ __forceinline__ int64_t get_storage_byte_offset(const int layer_idx,
                                                                                const int entry_idx)
    {
        return (get_num_prefix_entries(layer_idx) + entry_idx) * static_cast<int64_t>(kHiddenBytes);
    }

    static constexpr __aicore__ __forceinline__ int64_t get_recv_byte_offset(const int layer_idx, const int entry_idx,
                                                                             const int num_max_tokens)
    {
        return (static_cast<int64_t>(layer_idx) * kEntriesPerToken * num_max_tokens + entry_idx) *
               static_cast<int64_t>(kHiddenBytes);
    }
};

namespace engram_detail {

template <int kNumScaleupRanks>
constexpr __aicore__ __forceinline__ int get_scaleup_domain_start_rank(const int rank_idx)
{
    static_assert(kNumScaleupRanks > 0);
    return (rank_idx / kNumScaleupRanks) * kNumScaleupRanks;
}

template <typename DtypeT>
__aicore__ __forceinline__ __gm__ DtypeT* get_sym_ptr(const int64_t sym_base_addr,
                                                      __gm__ const uint64_t* scaleup_peer_ptrs,
                                                      __gm__ DtypeT* local_ptr, const int dst_scaleup_rank_idx)
{
    const int64_t offset = reinterpret_cast<int64_t>(local_ptr) - sym_base_addr;
    return reinterpret_cast<__gm__ DtypeT*>(
        static_cast<uint64_t>(static_cast<int64_t>(scaleup_peer_ptrs[dst_scaleup_rank_idx]) + offset));
}

__aicore__ __forceinline__ void record_error_and_trap(__gm__ int32_t* error_status, const int32_t code)
{
    if (error_status != nullptr) {
        AscendC::WriteGmByPassDCache(reinterpret_cast<__gm__ uint32_t*>(error_status), static_cast<uint32_t>(code));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    trap();
}

constexpr __aicore__ __forceinline__ int64_t ceil_div_i64(const int64_t a, const int64_t b)
{
    return a / b + (a % b != 0 ? 1 : 0);
}

template <int kLayerIdx, int kNumLayers, typename LayoutT>
__aicore__ __forceinline__ void init_layer_bases(__ubuf__ const uint64_t* ub_peers, __ubuf__ uint64_t* ub_storage_bases,
                                                 __ubuf__ uint64_t* ub_sf_bases, const int64_t storage_addr,
                                                 const int64_t sf_addr, const int64_t barrier_addr,
                                                 const int num_scaleup_ranks, const int num_sf_packs)
{
    constexpr int64_t kStorageOff = LayoutT::get_storage_byte_offset(kLayerIdx, 0);
    constexpr int64_t kPrefixEntries = LayoutT::get_num_prefix_entries(kLayerIdx);
    const int64_t storage_rel = (storage_addr + kStorageOff) - barrier_addr;
    const int64_t sf_rel =
        (sf_addr + kPrefixEntries * num_sf_packs * static_cast<int64_t>(sizeof(sf_pack_t))) - barrier_addr;
    const int base_off = kLayerIdx * num_scaleup_ranks;
    for (int r = 0; r < num_scaleup_ranks; ++r) {
        const int64_t p = static_cast<int64_t>(ub_peers[r]);
        ub_storage_bases[base_off + r] = static_cast<uint64_t>(p + storage_rel);
        if (num_sf_packs > 0) ub_sf_bases[base_off + r] = static_cast<uint64_t>(p + sf_rel);
    }
    if constexpr (kLayerIdx + 1 < kNumLayers) {
        init_layer_bases<kLayerIdx + 1, kNumLayers, LayoutT>(ub_peers, ub_storage_bases, ub_sf_bases, storage_addr,
                                                             sf_addr, barrier_addr, num_scaleup_ranks, num_sf_packs);
    }
}

template <int kLayerIdx, int kNumLayers, typename LayoutT>
__aicore__ __forceinline__ void get_layer_rel_offsets(const int layer_idx, const int64_t storage_addr,
                                                      const int64_t sf_addr, const int64_t barrier_addr,
                                                      const int num_sf_packs, int64_t& storage_rel_out,
                                                      int64_t& sf_rel_out)
{
    if (layer_idx == kLayerIdx) {
        constexpr int64_t kStorageOff = LayoutT::get_storage_byte_offset(kLayerIdx, 0);
        constexpr int64_t kPrefixEntries = LayoutT::get_num_prefix_entries(kLayerIdx);
        storage_rel_out = (storage_addr + kStorageOff) - barrier_addr;
        if (num_sf_packs > 0)
            sf_rel_out =
                (sf_addr + kPrefixEntries * num_sf_packs * static_cast<int64_t>(sizeof(sf_pack_t))) - barrier_addr;
        return;
    }
    if constexpr (kLayerIdx + 1 < kNumLayers) {
        get_layer_rel_offsets<kLayerIdx + 1, kNumLayers, LayoutT>(layer_idx, storage_addr, sf_addr, barrier_addr,
                                                                  num_sf_packs, storage_rel_out, sf_rel_out);
    }
}

template <int kLayerIdx, int kNumLayers, typename LayoutT>
__aicore__ __forceinline__ int div_layer_entries(const int layer_idx, const int global_idx, int& rem_out)
{
    if (layer_idx == kLayerIdx) {
        constexpr uint32_t kD = static_cast<uint32_t>(LayoutT::get_num_entries(kLayerIdx));
        const uint32_t ug = static_cast<uint32_t>(global_idx);
        const uint32_t q = ug / kD;
        rem_out = static_cast<int>(ug - q * kD);
        return static_cast<int>(q);
    }
    if constexpr (kLayerIdx + 1 < kNumLayers)
        return div_layer_entries<kLayerIdx + 1, kNumLayers, LayoutT>(layer_idx, global_idx, rem_out);
    rem_out = 0;
    return 0;
}

template <int kNumSFPacks>
__aicore__ __forceinline__ void transpose_sf_to_col(__ubuf__ sf_pack_t* cur_sf_t, __ubuf__ const sf_pack_t* ub_sf_b,
                                                    const int tok_c)
{
    if constexpr (kNumSFPacks == 4) {
        // ub_sf_b is 32B-aligned; single 64-bit scalar load replaces 4x 16-bit UB loads
        const uint64_t p4 = *reinterpret_cast<__ubuf__ const uint64_t*>(ub_sf_b);
        cur_sf_t[0 * 64 + tok_c] = static_cast<sf_pack_t>(p4);
        cur_sf_t[1 * 64 + tok_c] = static_cast<sf_pack_t>(p4 >> 16);
        cur_sf_t[2 * 64 + tok_c] = static_cast<sf_pack_t>(p4 >> 32);
        cur_sf_t[3 * 64 + tok_c] = static_cast<sf_pack_t>(p4 >> 48);
    } else if constexpr (kNumSFPacks == 8) {
        const auto p64 = reinterpret_cast<__ubuf__ const uint64_t*>(ub_sf_b);
        const uint64_t lo = p64[0];
        const uint64_t hi = p64[1];
        cur_sf_t[0 * 64 + tok_c] = static_cast<sf_pack_t>(lo);
        cur_sf_t[1 * 64 + tok_c] = static_cast<sf_pack_t>(lo >> 16);
        cur_sf_t[2 * 64 + tok_c] = static_cast<sf_pack_t>(lo >> 32);
        cur_sf_t[3 * 64 + tok_c] = static_cast<sf_pack_t>(lo >> 48);
        cur_sf_t[4 * 64 + tok_c] = static_cast<sf_pack_t>(hi);
        cur_sf_t[5 * 64 + tok_c] = static_cast<sf_pack_t>(hi >> 16);
        cur_sf_t[6 * 64 + tok_c] = static_cast<sf_pack_t>(hi >> 32);
        cur_sf_t[7 * 64 + tok_c] = static_cast<sf_pack_t>(hi >> 48);
    } else {
#pragma unroll
        for (int p = 0; p < kNumSFPacks; ++p) cur_sf_t[p * 64 + tok_c] = ub_sf_b[p];
    }
}

template <int kNumSFPacks>
__aicore__ __forceinline__ void copy_sf_entry_strided(__gm__ sf_pack_t* sf_dst, __ubuf__ sf_pack_t* ub_sf,
                                                      const int64_t sf_hidden_stride)
{
    if constexpr (kNumSFPacks > 0) {
        if (sf_hidden_stride == 1) {
            asc_copy_ub2gm_align(sf_dst, ub_sf,
                                 static_cast<uint32_t>(static_cast<int64_t>(kNumSFPacks) * sizeof(sf_pack_t)));
        } else if constexpr (kNumSFPacks <= 65535) {
            asc_copy_ub2gm_align(
                sf_dst, ub_sf, static_cast<uint16_t>(kNumSFPacks), static_cast<uint32_t>(sizeof(sf_pack_t)),
                static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
                static_cast<uint64_t>(sf_hidden_stride * sizeof(sf_pack_t)), static_cast<uint64_t>(sizeof(sf_pack_t)));
        } else {
            // Keep each UB chunk offset 32B-aligned: 65520 * sizeof(sf_pack_t) = 131040 = 4095 * 32.
            constexpr int kMaxAlignedSfChunk = 65520;
            for (int p_off = 0; p_off < kNumSFPacks; p_off += kMaxAlignedSfChunk) {
                const int cnt = math::min(kMaxAlignedSfChunk, kNumSFPacks - p_off);
                asc_copy_ub2gm_align(sf_dst + static_cast<int64_t>(p_off) * sf_hidden_stride, ub_sf + p_off,
                                     static_cast<uint16_t>(cnt), static_cast<uint32_t>(sizeof(sf_pack_t)),
                                     static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
                                     static_cast<uint64_t>(sf_hidden_stride * sizeof(sf_pack_t)),
                                     static_cast<uint64_t>(sizeof(sf_pack_t)));
            }
        }
    }
}

}  // namespace engram_detail

template <int kNumScaleupRanks, int kNumHiddenBytes, int kNumSFPacks, int kNumEntriesPerToken, int kNumMaxTokens,
          int kNumVecCores, int kNumMTEStages, int... kNumEntriesPack>
__global__ __vector__ void engram_fetch_impl(__gm__ void* storage, __gm__ void* fetched, __gm__ int* indices,
                                             const int64_t sym_base_addr, __gm__ const uint64_t* scaleup_peer_ptrs,
                                             __gm__ int32_t* error_status, __gm__ sf_pack_t* sf,
                                             __gm__ sf_pack_t* fetched_sf, const int64_t sf_token_stride,
                                             const int64_t sf_hidden_stride, const int64_t sf_layer_stride,
                                             const int num_tokens, const int rank_idx)
{
    AscendC::InitSocState();
    DEEPEP_ENGRAM_STATIC_ASSERT(kNumScaleupRanks > 0 and kNumScaleupRanks <= kNumMaxScaleupRanks);
    DEEPEP_ENGRAM_STATIC_ASSERT(kNumMaxTokens > 0 and kNumEntriesPerToken > 0 and kNumVecCores > 0);
    DEEPEP_ENGRAM_STATIC_ASSERT(kNumHiddenBytes > 0 and kNumSFPacks >= 0 and kNumMTEStages > 0);
    DEEPEP_ENGRAM_STATIC_ASSERT(static_cast<int64_t>(kNumMaxTokens) * kNumEntriesPerToken +
                                        static_cast<int64_t>(math::max(1, kNumMTEStages - 1)) * kNumVecCores <=
                                    INT_MAX,
                                "Engram prefetch and loop indices overflow int");
    if (num_tokens < 0 or num_tokens > kNumMaxTokens) {
        engram_detail::record_error_and_trap(error_status, kErrInvalidArgument);
    }

    using engram_layout_t = EngramLayout<kNumHiddenBytes, kNumEntriesPerToken, kNumEntriesPack...>;
    constexpr int kNumLayers = engram_layout_t::kNumLayers;
    constexpr int64_t kNumSFBytes = static_cast<int64_t>(kNumSFPacks) * static_cast<int64_t>(sizeof(sf_pack_t));
    constexpr int64_t kNumAlignedHiddenBytes = math::align<int64_t>(kNumHiddenBytes, kNumUbAlignmentBytes);
    constexpr int64_t kNumAlignedSFBytes = math::align<int64_t>(kNumSFBytes, kNumUbAlignmentBytes);
    constexpr bool kHiddenContiguousInUb = (kNumHiddenBytes == kNumAlignedHiddenBytes);
    constexpr int64_t kEntryUbBytes = kNumAlignedHiddenBytes + kNumAlignedSFBytes;

    const auto vec_core_idx = static_cast<int>(AscendC::GetBlockIdx());
    const int64_t num_entries = static_cast<int64_t>(num_tokens) * kNumEntriesPerToken;
    if (num_entries == 0) return;

    const auto ub = reinterpret_cast<__ubuf__ uint8_t*>(0);
    const auto domain_start = engram_detail::get_scaleup_domain_start_rank<kNumScaleupRanks>(rank_idx);

    constexpr int64_t kGuaranteedUbBytes = static_cast<int64_t>(kNumMTEStages) * kEntryUbBytes;
    constexpr int64_t kUbBudget =
        (kNumMTEStages == 8) ? math::max(kGuaranteedUbBytes, static_cast<int64_t>(64 * 1024)) : kGuaranteedUbBytes;

    constexpr int kIdxChunk = (kNumMTEStages >= 2) ? 256 : 16;
    constexpr bool kPrecomputeAllLayerBases = (kNumMTEStages >= 2) and (kNumLayers <= 256 / kNumScaleupRanks);
    constexpr int64_t kPeerArrayBytes =
        math::align<int64_t>(static_cast<int64_t>(kNumScaleupRanks) * sizeof(uint64_t), kNumUbAlignmentBytes);
    constexpr int64_t kLayerTableBytes =
        kPrecomputeAllLayerBases
            ? math::align<int64_t>(static_cast<int64_t>(kNumLayers) * kNumScaleupRanks * sizeof(uint64_t),
                                   kNumUbAlignmentBytes)
            : 0;
    constexpr int64_t kValidMaskBytes = math::align<int64_t>(4 * sizeof(uint32_t), kNumUbAlignmentBytes);
    constexpr int64_t kIdxBufBytes =
        math::align<int64_t>(static_cast<int64_t>(kIdxChunk) * sizeof(int), kNumUbAlignmentBytes);
    constexpr int64_t kSharedMetaUbBytes =
        kPeerArrayBytes + (kNumSFPacks > 0 ? 2 : 1) * kLayerTableBytes + kValidMaskBytes;
    constexpr int64_t kStdMetaUbBytes = kSharedMetaUbBytes + 2 * kIdxBufBytes;

    constexpr bool kUseMetadataFreeFallback = (kUbBudget < kEntryUbBytes + kStdMetaUbBytes);

    if constexpr (kUseMetadataFreeFallback) {
        // Zero-metadata direct-GM fallback: <= min(6, kNumMTEStages) * kEntryUbBytes, EVENT_ID0..5 only.
        constexpr int kFallbackStages = math::min(6, kNumMTEStages);
        DEEPEP_ENGRAM_STATIC_ASSERT(static_cast<int64_t>(kFallbackStages) * kEntryUbBytes <= kGuaranteedUbBytes);

#pragma unroll
        for (int stage_idx = 0; stage_idx < kFallbackStages; ++stage_idx)
            asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(stage_idx));

#pragma unroll
        for (int layer_idx = 0; layer_idx < kNumLayers; ++layer_idx) {
            const auto num_entries_per_rank = engram_layout_t::get_num_entries(layer_idx);
            const auto num_prefix_entries = engram_layout_t::get_num_prefix_entries(layer_idx);
            const auto layer_indices = indices + static_cast<int64_t>(layer_idx) * num_entries;
            const auto layer_storage =
                math::advance_ptr<__gm__ uint8_t>(storage, engram_layout_t::get_storage_byte_offset(layer_idx, 0));
            const auto layer_fetched = math::advance_ptr<__gm__ uint8_t>(
                fetched, engram_layout_t::get_recv_byte_offset(layer_idx, 0, kNumMaxTokens));

            const auto issue_load = [=](const int64_t entry_idx, const uint8_t stage_idx) __aicore__ -> int {
                if (entry_idx >= num_entries) return -1;
                const auto global_idx = AscendC::ReadGmByPassDCache(layer_indices + entry_idx);
                const auto ub_entry =
                    math::advance_ptr<__ubuf__ uint8_t>(ub, static_cast<int64_t>(stage_idx) * kEntryUbBytes);

                asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(stage_idx));
                if (global_idx >= 0) {
                    const auto src_scaleup_rank_idx = global_idx / num_entries_per_rank - domain_start;
                    if (src_scaleup_rank_idx < 0 or src_scaleup_rank_idx >= kNumScaleupRanks)
                        engram_detail::record_error_and_trap(error_status, kErrInvalidCommMetadata);
                    const auto src_entry_idx = global_idx % num_entries_per_rank;
                    const auto local_entry = math::advance_ptr<__gm__ uint8_t>(
                        layer_storage, static_cast<int64_t>(src_entry_idx) * kNumHiddenBytes);
                    asc_copy_gm2ub_align(
                        ub_entry,
                        engram_detail::get_sym_ptr(sym_base_addr, scaleup_peer_ptrs, local_entry, src_scaleup_rank_idx),
                        static_cast<uint32_t>(kNumHiddenBytes));
                    if constexpr (kNumSFPacks > 0) {
                        const auto local_sf = sf + (num_prefix_entries + src_entry_idx) * kNumSFPacks;
                        asc_copy_gm2ub_align(math::advance_ptr<__ubuf__ sf_pack_t>(ub_entry, kNumAlignedHiddenBytes),
                                             engram_detail::get_sym_ptr(sym_base_addr, scaleup_peer_ptrs, local_sf,
                                                                        src_scaleup_rank_idx),
                                             static_cast<uint32_t>(kNumSFBytes));
                    }
                }
                asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(stage_idx));
                return global_idx;
            };

            int stage_global_indices[kFallbackStages];
#pragma unroll
            for (int stage_idx = 0; stage_idx < kFallbackStages - 1; ++stage_idx) {
                stage_global_indices[stage_idx] =
                    issue_load(static_cast<int64_t>(vec_core_idx) + static_cast<int64_t>(stage_idx) * kNumVecCores,
                               static_cast<uint8_t>(stage_idx));
            }

            uint8_t stage_idx = 0;
            for (int64_t entry_idx = vec_core_idx; entry_idx < num_entries; entry_idx += kNumVecCores) {
                const auto load_stage_idx = static_cast<uint8_t>((stage_idx + kFallbackStages - 1) % kFallbackStages);
                stage_global_indices[load_stage_idx] =
                    issue_load(entry_idx + static_cast<int64_t>(kFallbackStages - 1) * kNumVecCores, load_stage_idx);

                const auto global_idx = stage_global_indices[stage_idx];
                const auto ub_entry =
                    math::advance_ptr<__ubuf__ uint8_t>(ub, static_cast<int64_t>(stage_idx) * kEntryUbBytes);

                asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(stage_idx));
                if (global_idx >= 0) {
                    asc_copy_ub2gm_align(math::advance_ptr<__gm__ uint8_t>(layer_fetched, entry_idx * kNumHiddenBytes),
                                         ub_entry, static_cast<uint32_t>(kNumHiddenBytes));
                    if constexpr (kNumSFPacks > 0) {
                        const int64_t token_idx = entry_idx / kNumEntriesPerToken;
                        const int64_t token_entry_idx = entry_idx % kNumEntriesPerToken;
                        const auto sf_dst = fetched_sf + static_cast<int64_t>(layer_idx) * sf_layer_stride +
                                            token_idx * sf_token_stride +
                                            token_entry_idx * kNumSFPacks * sf_hidden_stride;
                        const auto ub_sf = math::advance_ptr<__ubuf__ sf_pack_t>(ub_entry, kNumAlignedHiddenBytes);
                        engram_detail::copy_sf_entry_strided<kNumSFPacks>(sf_dst, ub_sf, sf_hidden_stride);
                    }
                }
                asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(stage_idx));
                stage_idx = static_cast<uint8_t>((stage_idx + 1) % kFallbackStages);
            }
        }

#pragma unroll
        for (int stage_idx = 0; stage_idx < kFallbackStages; ++stage_idx)
            asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(stage_idx));
        return;
    } else {
        constexpr int64_t kAvailRingBytes = kUbBudget - kStdMetaUbBytes;
        constexpr int64_t kMaxRingEntries = math::max<int64_t>(1, kAvailRingBytes / kEntryUbBytes);
        constexpr int kRingSlots = static_cast<int>(math::min<int64_t>(4, kMaxRingEntries));
        constexpr bool kSlotsPow2 = math::is_power_of_2(kRingSlots);
        constexpr int kRawBatch = static_cast<int>(kMaxRingEntries / kRingSlots);
        constexpr int kBatch = kHiddenContiguousInUb ? math::max(1, math::min(8, kRawBatch)) : 1;

        const auto barrier_addr = sym_base_addr;

        constexpr int64_t kSlotDataBytes = static_cast<int64_t>(kBatch) * kNumAlignedHiddenBytes;
        constexpr int64_t kSlotSFBytes = static_cast<int64_t>(kBatch) * kNumAlignedSFBytes;
        constexpr int64_t kDataRingBytes = static_cast<int64_t>(kRingSlots) * kSlotDataBytes;
        constexpr int64_t kSFRingBytes = static_cast<int64_t>(kRingSlots) * kSlotSFBytes;

        constexpr int64_t kSFRingOffset = kDataRingBytes;
        constexpr int64_t kPeersOffset = kSFRingOffset + kSFRingBytes;
        constexpr int64_t kStorageBasesOffset = kPeersOffset + kPeerArrayBytes;
        constexpr int64_t kSFBasesOffset = kStorageBasesOffset + kLayerTableBytes;
        constexpr int64_t kValidMaskOffset = kSFBasesOffset + (kNumSFPacks > 0 ? kLayerTableBytes : 0);
        constexpr int64_t kIdx0Offset = kValidMaskOffset + kValidMaskBytes;
        constexpr int64_t kIdx1Offset = kIdx0Offset + kIdxBufBytes;
        constexpr int64_t kStdUbEndBytes = kIdx1Offset + kIdxBufBytes;
        DEEPEP_ENGRAM_STATIC_ASSERT(kStdUbEndBytes <= kUbBudget, "Standard ring UB layout exceeds budget");

        const auto ub_data_ring = ub;
        const auto ub_sf_ring = ub + kSFRingOffset;
        const auto ub_peers = reinterpret_cast<__ubuf__ uint64_t*>(ub + kPeersOffset);
        const auto ub_storage_bases = reinterpret_cast<__ubuf__ uint64_t*>(ub + kStorageBasesOffset);
        const auto ub_sf_bases = reinterpret_cast<__ubuf__ uint64_t*>(ub + kSFBasesOffset);
        const auto ub_slot_valid_mask = reinterpret_cast<__ubuf__ uint32_t*>(ub + kValidMaskOffset);
        __ubuf__ int* const ub_indices[2] = {reinterpret_cast<__ubuf__ int*>(ub + kIdx0Offset),
                                             reinterpret_cast<__ubuf__ int*>(ub + kIdx1Offset)};

        constexpr int64_t kLayerFetchedStride =
            static_cast<int64_t>(kNumEntriesPerToken) * kNumMaxTokens * kNumHiddenBytes;

        // =========================================================================
        // Column-Exclusive Fast Path for FP8 col-major SF:
        // - Single-batch direct fast path for 1 <= T <= kBatch:
        //   * my_tasks == 1 (L*E <= AIV, e.g. L=2, E=24 on 28/32/36 AIC = 56/64/72 AIV):
        //     zero startup grants, zero drain, 1-shot load/store.
        //   * my_tasks >= 2 (L*E > AIV or sliced AIV such as 28/32/36 AIV): 2-slot ping-pong
        //     overlapping remote MTE2 loads across consecutive tasks (+ optional 2nd-layer
        //     idx prefetch for boundary core).
        // - Chunked double-buffered UB-transpose path with packed 64b transpose,
        //   dense-batch fast paths, same-layer index reuse, strictly EVENT_ID0..5.
        // =========================================================================
        constexpr int64_t kTotalColTasks = static_cast<int64_t>(kNumLayers) * kNumEntriesPerToken;
        constexpr int kColTokChunk =
            math::max(kBatch, (math::min(64, math::max(kBatch, 2048 / kNumEntriesPerToken)) / kBatch) * kBatch);
        constexpr int64_t kColSfBufBytes = static_cast<int64_t>(kNumSFPacks) * 64 * sizeof(sf_pack_t);
        constexpr int64_t kColIdxBufBytes = math::align<int64_t>(
            static_cast<int64_t>(kColTokChunk) * kNumEntriesPerToken * sizeof(int), kNumUbAlignmentBytes);
        constexpr int64_t kColSfT0Offset = kIdx0Offset;
        constexpr int64_t kColSfT1Offset = kColSfT0Offset + kColSfBufBytes;
        constexpr int64_t kColSfOutOffset = kColSfT1Offset + kColSfBufBytes;
        constexpr int64_t kColIdx0Offset = kColSfOutOffset + kColSfBufBytes;
        constexpr int64_t kColIdx1Offset = kColIdx0Offset + kColIdxBufBytes;
        constexpr int64_t kColUbEndBytes = kColIdx1Offset + kColIdxBufBytes;

        constexpr bool kCanUseColSfFastPath =
            (kNumSFPacks > 0) and (kNumSFPacks <= 16) and (kTotalColTasks >= 16) and (kNumEntriesPerToken <= 64) and
            (kEntryUbBytes <= 4096) and (kNumMTEStages >= 8) and (kRingSlots == 4) and (kColUbEndBytes <= kUbBudget);

        if constexpr (kCanUseColSfFastPath) {
            if (sf_token_stride == 1 and sf_hidden_stride == num_tokens) {
                __ubuf__ sf_pack_t* const ub_sf_t[2] = {reinterpret_cast<__ubuf__ sf_pack_t*>(ub + kColSfT0Offset),
                                                        reinterpret_cast<__ubuf__ sf_pack_t*>(ub + kColSfT1Offset)};
                const auto ub_sf_out = reinterpret_cast<__ubuf__ sf_pack_t*>(ub + kColSfOutOffset);
                __ubuf__ int* const ub_col_idx[2] = {reinterpret_cast<__ubuf__ int*>(ub + kColIdx0Offset),
                                                     reinterpret_cast<__ubuf__ int*>(ub + kColIdx1Offset)};

                // -----------------------------------------------------------------
                // Single-batch direct Col-SF fast path (1 <= num_tokens <= kBatch)
                // -----------------------------------------------------------------
                if (num_tokens >= 1 and num_tokens <= kBatch) {
                    const int64_t t_base = kTotalColTasks / kNumVecCores;
                    const int64_t t_rem = kTotalColTasks % kNumVecCores;
                    const int64_t my_tasks = t_base + (vec_core_idx < t_rem ? 1 : 0);
                    if (my_tasks == 0) return;
                    const int64_t my_task_start =
                        static_cast<int64_t>(vec_core_idx) * t_base + (vec_core_idx < t_rem ? vec_core_idx : t_rem);

                    const int first_layer = static_cast<int>(my_task_start / kNumEntriesPerToken);
                    const uint32_t full_mask = (1u << num_tokens) - 1u;

                    if (my_tasks == 1) {
                        const int t_e =
                            static_cast<int>(my_task_start - static_cast<int64_t>(first_layer) * kNumEntriesPerToken);
                        asc_copy_gm2ub_align(
                            reinterpret_cast<__ubuf__ uint8_t*>(ub_peers),
                            reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ uint64_t*>(scaleup_peer_ptrs)),
                            static_cast<uint32_t>(kNumScaleupRanks * sizeof(uint64_t)));
                        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub_col_idx[0]),
                                             reinterpret_cast<__gm__ uint8_t*>(
                                                 indices + static_cast<int64_t>(first_layer) * num_entries),
                                             static_cast<uint32_t>(num_entries * sizeof(int)));
                        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
                        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);

                        int64_t layer_storage_rel = 0;
                        int64_t layer_sf_rel = 0;
                        engram_detail::get_layer_rel_offsets<0, kNumLayers, engram_layout_t>(
                            first_layer, reinterpret_cast<int64_t>(storage), reinterpret_cast<int64_t>(sf),
                            barrier_addr, kNumSFPacks, layer_storage_rel, layer_sf_rel);

                        uint32_t valid_mask = 0;
                        for (int b = 0; b < num_tokens; ++b) {
                            const int global_idx = ub_col_idx[0][b * kNumEntriesPerToken + t_e];
                            if (global_idx >= 0) {
                                valid_mask |= (1u << b);
                                int src_entry_idx = 0;
                                const int src_rank_global =
                                    engram_detail::div_layer_entries<0, kNumLayers, engram_layout_t>(
                                        first_layer, global_idx, src_entry_idx);
                                const int src_scaleup_rank_idx = src_rank_global - domain_start;
                                if (static_cast<unsigned>(src_scaleup_rank_idx) >=
                                    static_cast<unsigned>(kNumScaleupRanks))
                                    engram_detail::record_error_and_trap(error_status, kErrInvalidCommMetadata);

                                const int64_t peer_base = static_cast<int64_t>(ub_peers[src_scaleup_rank_idx]);
                                const auto remote_entry = reinterpret_cast<__gm__ uint8_t*>(
                                    static_cast<uint64_t>(peer_base + layer_storage_rel) +
                                    static_cast<uint64_t>(src_entry_idx) * kNumHiddenBytes);
                                asc_copy_gm2ub_align(
                                    ub_data_ring + static_cast<int64_t>(b) * kNumAlignedHiddenBytes, remote_entry, 1,
                                    static_cast<uint32_t>(kNumHiddenBytes), 0, 0, false,
                                    static_cast<uint8_t>(LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV), 0, 0);
                                const auto remote_sf = reinterpret_cast<__gm__ sf_pack_t*>(
                                    static_cast<uint64_t>(peer_base + layer_sf_rel) +
                                    static_cast<uint64_t>(src_entry_idx) * kNumSFBytes);
                                asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ sf_pack_t*>(
                                                         ub_sf_ring + static_cast<int64_t>(b) * kNumAlignedSFBytes),
                                                     remote_sf, static_cast<uint32_t>(kNumSFBytes));
                            }
                        }

                        if (valid_mask != 0) {
                            asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
                            asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);

                            const auto layer_fetched_base = math::advance_ptr<__gm__ uint8_t>(
                                fetched, static_cast<int64_t>(first_layer) * kLayerFetchedStride +
                                             static_cast<int64_t>(t_e) * kNumHiddenBytes);
                            const auto sf_col_base = fetched_sf + static_cast<int64_t>(first_layer) * sf_layer_stride +
                                                     static_cast<int64_t>(t_e) * kNumSFPacks * sf_hidden_stride;

                            asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
                            if (valid_mask == full_mask) {
                                asc_copy_ub2gm_align(layer_fetched_base, ub_data_ring,
                                                     static_cast<uint16_t>(num_tokens),
                                                     static_cast<uint32_t>(kNumHiddenBytes),
                                                     static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
                                                     static_cast<uint64_t>(kNumEntriesPerToken) * kNumHiddenBytes,
                                                     static_cast<uint64_t>(kNumAlignedHiddenBytes));
                            } else {
                                uint32_t m = valid_mask;
                                while (m != 0) {
                                    const int run_start = __builtin_ctz(m);
                                    const uint32_t shifted = m >> run_start;
                                    const int run_len = __builtin_ctz(~shifted);
                                    asc_copy_ub2gm_align(
                                        layer_fetched_base +
                                            static_cast<int64_t>(run_start) * kNumEntriesPerToken * kNumHiddenBytes,
                                        ub_data_ring + static_cast<int64_t>(run_start) * kNumAlignedHiddenBytes,
                                        static_cast<uint16_t>(run_len), static_cast<uint32_t>(kNumHiddenBytes),
                                        static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
                                        static_cast<uint64_t>(kNumEntriesPerToken) * kNumHiddenBytes,
                                        static_cast<uint64_t>(kNumAlignedHiddenBytes));
                                    m &= ~(((1u << run_len) - 1u) << run_start);
                                }
                            }

                            asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
                            __ubuf__ sf_pack_t* const cur_sf_t = ub_sf_t[0];
                            if (valid_mask == full_mask) {
                                for (int b = 0; b < num_tokens; ++b) {
                                    const auto ub_sf_b = reinterpret_cast<__ubuf__ const sf_pack_t*>(
                                        ub_sf_ring + static_cast<int64_t>(b) * kNumAlignedSFBytes);
                                    engram_detail::transpose_sf_to_col<kNumSFPacks>(cur_sf_t, ub_sf_b, b);
                                }
                                asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
                                asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
                                asc_copy_ub2gm_align(sf_col_base, cur_sf_t, static_cast<uint16_t>(kNumSFPacks),
                                                     static_cast<uint32_t>(num_tokens * sizeof(sf_pack_t)),
                                                     static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
                                                     static_cast<uint64_t>(sf_hidden_stride * sizeof(sf_pack_t)),
                                                     static_cast<uint64_t>(64 * sizeof(sf_pack_t)));
                            } else {
                                uint32_t m = valid_mask;
                                while (m != 0) {
                                    const int b = __builtin_ctz(m);
                                    const auto ub_sf_b = reinterpret_cast<__ubuf__ const sf_pack_t*>(
                                        ub_sf_ring + static_cast<int64_t>(b) * kNumAlignedSFBytes);
                                    engram_detail::transpose_sf_to_col<kNumSFPacks>(cur_sf_t, ub_sf_b, b);
                                    m &= (m - 1u);
                                }
                                asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
                                asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
                                uint32_t m2 = valid_mask;
                                while (m2 != 0) {
                                    const int run_start = __builtin_ctz(m2);
                                    const uint32_t shifted = m2 >> run_start;
                                    const int run_len = __builtin_ctz(~shifted);
                                    __ubuf__ sf_pack_t* src_ptr = cur_sf_t + run_start;
                                    const bool use_scratch = ((run_start & 15) != 0);
                                    if (use_scratch) {
                                        for (int p = 0; p < kNumSFPacks; ++p) {
                                            for (int k = 0; k < run_len; ++k)
                                                ub_sf_out[p * 64 + k] = cur_sf_t[p * 64 + run_start + k];
                                        }
                                        src_ptr = ub_sf_out;
                                        asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID5);
                                        asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID5);
                                    }
                                    asc_copy_ub2gm_align(sf_col_base + run_start, src_ptr,
                                                         static_cast<uint16_t>(kNumSFPacks),
                                                         static_cast<uint32_t>(run_len * sizeof(sf_pack_t)),
                                                         static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
                                                         static_cast<uint64_t>(sf_hidden_stride * sizeof(sf_pack_t)),
                                                         static_cast<uint64_t>(64 * sizeof(sf_pack_t)));
                                    if (use_scratch) {
                                        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID5);
                                        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID5);
                                    }
                                    m2 &= ~(((1u << run_len) - 1u) << run_start);
                                }
                            }
                        }
                        return;
                    }

                    // my_tasks >= 2 (e.g. L*E > AIV or sliced 28/32/36 AIV): 2-slot ping-pong
                    // overlaps remote MTE2 loads across consecutive tasks (+ optional 2nd-layer
                    // index prefetch so even boundary cores incur zero layer-switch stall).
                    const int second_layer = static_cast<int>((my_task_start + 1) / kNumEntriesPerToken);
                    asc_copy_gm2ub_align(
                        reinterpret_cast<__ubuf__ uint8_t*>(ub_peers),
                        reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ uint64_t*>(scaleup_peer_ptrs)),
                        static_cast<uint32_t>(kNumScaleupRanks * sizeof(uint64_t)));
                    asc_copy_gm2ub_align(
                        reinterpret_cast<__ubuf__ uint8_t*>(ub_col_idx[0]),
                        reinterpret_cast<__gm__ uint8_t*>(indices + static_cast<int64_t>(first_layer) * num_entries),
                        static_cast<uint32_t>(num_entries * sizeof(int)));
                    int loaded_layer_0 = first_layer;
                    int loaded_layer_1 = -1;
                    if (second_layer != first_layer) {
                        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub_col_idx[1]),
                                             reinterpret_cast<__gm__ uint8_t*>(
                                                 indices + static_cast<int64_t>(second_layer) * num_entries),
                                             static_cast<uint32_t>(num_entries * sizeof(int)));
                        loaded_layer_1 = second_layer;
                    }
                    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID4);
                    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID4);

                    asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
                    asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
                    asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
                    asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID1);
                    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
                    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID1);

                    int cached_rel_layer = -1;
                    int64_t layer_storage_rel = 0;
                    int64_t layer_sf_rel = 0;
                    uint32_t slot_valid_mask[2] = {0u, 0u};

                    auto issue_task_load = [&](const int64_t ti, const uint8_t s) __aicore__ {
                        const int64_t task_id = my_task_start + ti;
                        const int t_layer = static_cast<int>(task_id / kNumEntriesPerToken);
                        const int t_e = static_cast<int>(task_id - static_cast<int64_t>(t_layer) * kNumEntriesPerToken);
                        const auto ev = static_cast<event_t>(s);

                        asc_sync_wait(PIPE_MTE3, PIPE_MTE2, ev);
                        asc_sync_wait(PIPE_S, PIPE_MTE2, ev);

                        __ubuf__ const int* cur_idx = ub_col_idx[0];
                        if (t_layer == loaded_layer_0) {
                            cur_idx = ub_col_idx[0];
                        } else if (t_layer == loaded_layer_1) {
                            cur_idx = ub_col_idx[1];
                        } else {
                            asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID4);
                            asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID4);
                            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub_col_idx[0]),
                                                 reinterpret_cast<__gm__ uint8_t*>(
                                                     indices + static_cast<int64_t>(t_layer) * num_entries),
                                                 static_cast<uint32_t>(num_entries * sizeof(int)));
                            asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID4);
                            asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID4);
                            loaded_layer_0 = t_layer;
                            cur_idx = ub_col_idx[0];
                        }

                        if (t_layer != cached_rel_layer) {
                            engram_detail::get_layer_rel_offsets<0, kNumLayers, engram_layout_t>(
                                t_layer, reinterpret_cast<int64_t>(storage), reinterpret_cast<int64_t>(sf),
                                barrier_addr, kNumSFPacks, layer_storage_rel, layer_sf_rel);
                            cached_rel_layer = t_layer;
                        }

                        const auto slot_ub_data = ub_data_ring + static_cast<int64_t>(s) * kSlotDataBytes;
                        const auto slot_ub_sf = ub_sf_ring + static_cast<int64_t>(s) * kSlotSFBytes;
                        uint32_t valid_mask = 0;
                        for (int b = 0; b < num_tokens; ++b) {
                            const int global_idx = cur_idx[b * kNumEntriesPerToken + t_e];
                            if (global_idx >= 0) {
                                valid_mask |= (1u << b);
                                int src_entry_idx = 0;
                                const int src_rank_global =
                                    engram_detail::div_layer_entries<0, kNumLayers, engram_layout_t>(
                                        t_layer, global_idx, src_entry_idx);
                                const int src_scaleup_rank_idx = src_rank_global - domain_start;
                                if (static_cast<unsigned>(src_scaleup_rank_idx) >=
                                    static_cast<unsigned>(kNumScaleupRanks))
                                    engram_detail::record_error_and_trap(error_status, kErrInvalidCommMetadata);

                                const int64_t peer_base = static_cast<int64_t>(ub_peers[src_scaleup_rank_idx]);
                                const auto remote_entry = reinterpret_cast<__gm__ uint8_t*>(
                                    static_cast<uint64_t>(peer_base + layer_storage_rel) +
                                    static_cast<uint64_t>(src_entry_idx) * kNumHiddenBytes);
                                asc_copy_gm2ub_align(
                                    slot_ub_data + static_cast<int64_t>(b) * kNumAlignedHiddenBytes, remote_entry, 1,
                                    static_cast<uint32_t>(kNumHiddenBytes), 0, 0, false,
                                    static_cast<uint8_t>(LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV), 0, 0);
                                const auto remote_sf = reinterpret_cast<__gm__ sf_pack_t*>(
                                    static_cast<uint64_t>(peer_base + layer_sf_rel) +
                                    static_cast<uint64_t>(src_entry_idx) * kNumSFBytes);
                                asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ sf_pack_t*>(
                                                         slot_ub_sf + static_cast<int64_t>(b) * kNumAlignedSFBytes),
                                                     remote_sf, static_cast<uint32_t>(kNumSFBytes));
                            }
                        }
                        slot_valid_mask[s] = valid_mask;
                        asc_sync_notify(PIPE_MTE2, PIPE_MTE3, ev);
                        asc_sync_notify(PIPE_MTE2, PIPE_S, ev);
                    };

                    issue_task_load(0, 0);

                    for (int64_t ti = 0; ti < my_tasks; ++ti) {
                        const uint8_t s = static_cast<uint8_t>(ti & 1);
                        const uint8_t ns = static_cast<uint8_t>(s ^ 1);
                        if (ti + 1 < my_tasks) issue_task_load(ti + 1, ns);

                        const int64_t task_id = my_task_start + ti;
                        const int t_layer = static_cast<int>(task_id / kNumEntriesPerToken);
                        const int t_e = static_cast<int>(task_id - static_cast<int64_t>(t_layer) * kNumEntriesPerToken);
                        const auto ev = static_cast<event_t>(s);
                        const uint32_t valid_mask = slot_valid_mask[s];
                        const auto slot_ub_data = ub_data_ring + static_cast<int64_t>(s) * kSlotDataBytes;
                        const auto slot_ub_sf = ub_sf_ring + static_cast<int64_t>(s) * kSlotSFBytes;
                        const auto layer_fetched_base = math::advance_ptr<__gm__ uint8_t>(
                            fetched, static_cast<int64_t>(t_layer) * kLayerFetchedStride +
                                         static_cast<int64_t>(t_e) * kNumHiddenBytes);
                        const auto sf_col_base = fetched_sf + static_cast<int64_t>(t_layer) * sf_layer_stride +
                                                 static_cast<int64_t>(t_e) * kNumSFPacks * sf_hidden_stride;

                        asc_sync_wait(PIPE_MTE2, PIPE_MTE3, ev);
                        if (valid_mask == full_mask) {
                            asc_copy_ub2gm_align(layer_fetched_base, slot_ub_data, static_cast<uint16_t>(num_tokens),
                                                 static_cast<uint32_t>(kNumHiddenBytes),
                                                 static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
                                                 static_cast<uint64_t>(kNumEntriesPerToken) * kNumHiddenBytes,
                                                 static_cast<uint64_t>(kNumAlignedHiddenBytes));
                        } else if (valid_mask != 0) {
                            uint32_t m = valid_mask;
                            while (m != 0) {
                                const int run_start = __builtin_ctz(m);
                                const uint32_t shifted = m >> run_start;
                                const int run_len = __builtin_ctz(~shifted);
                                asc_copy_ub2gm_align(
                                    layer_fetched_base +
                                        static_cast<int64_t>(run_start) * kNumEntriesPerToken * kNumHiddenBytes,
                                    slot_ub_data + static_cast<int64_t>(run_start) * kNumAlignedHiddenBytes,
                                    static_cast<uint16_t>(run_len), static_cast<uint32_t>(kNumHiddenBytes),
                                    static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
                                    static_cast<uint64_t>(kNumEntriesPerToken) * kNumHiddenBytes,
                                    static_cast<uint64_t>(kNumAlignedHiddenBytes));
                                m &= ~(((1u << run_len) - 1u) << run_start);
                            }
                        }
                        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, ev);

                        asc_sync_wait(PIPE_MTE2, PIPE_S, ev);
                        asc_sync_wait(PIPE_MTE3, PIPE_S, ev);
                        __ubuf__ sf_pack_t* const cur_sf_t = ub_sf_t[s];
                        if (valid_mask == full_mask) {
                            for (int b = 0; b < num_tokens; ++b) {
                                const auto ub_sf_b = reinterpret_cast<__ubuf__ const sf_pack_t*>(
                                    slot_ub_sf + static_cast<int64_t>(b) * kNumAlignedSFBytes);
                                engram_detail::transpose_sf_to_col<kNumSFPacks>(cur_sf_t, ub_sf_b, b);
                            }
                            asc_sync_notify(PIPE_S, PIPE_MTE2, ev);
                            asc_sync_notify(PIPE_S, PIPE_MTE3, ev);
                            asc_sync_wait(PIPE_S, PIPE_MTE3, ev);
                            asc_copy_ub2gm_align(sf_col_base, cur_sf_t, static_cast<uint16_t>(kNumSFPacks),
                                                 static_cast<uint32_t>(num_tokens * sizeof(sf_pack_t)),
                                                 static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
                                                 static_cast<uint64_t>(sf_hidden_stride * sizeof(sf_pack_t)),
                                                 static_cast<uint64_t>(64 * sizeof(sf_pack_t)));
                        } else if (valid_mask != 0) {
                            uint32_t m = valid_mask;
                            while (m != 0) {
                                const int b = __builtin_ctz(m);
                                const auto ub_sf_b = reinterpret_cast<__ubuf__ const sf_pack_t*>(
                                    slot_ub_sf + static_cast<int64_t>(b) * kNumAlignedSFBytes);
                                engram_detail::transpose_sf_to_col<kNumSFPacks>(cur_sf_t, ub_sf_b, b);
                                m &= (m - 1u);
                            }
                            asc_sync_notify(PIPE_S, PIPE_MTE2, ev);
                            asc_sync_notify(PIPE_S, PIPE_MTE3, ev);
                            asc_sync_wait(PIPE_S, PIPE_MTE3, ev);
                            uint32_t m2 = valid_mask;
                            while (m2 != 0) {
                                const int run_start = __builtin_ctz(m2);
                                const uint32_t shifted = m2 >> run_start;
                                const int run_len = __builtin_ctz(~shifted);
                                __ubuf__ sf_pack_t* src_ptr = cur_sf_t + run_start;
                                const bool use_scratch = ((run_start & 15) != 0);
                                if (use_scratch) {
                                    for (int p = 0; p < kNumSFPacks; ++p) {
                                        for (int k = 0; k < run_len; ++k)
                                            ub_sf_out[p * 64 + k] = cur_sf_t[p * 64 + run_start + k];
                                    }
                                    src_ptr = ub_sf_out;
                                    asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID5);
                                    asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID5);
                                }
                                asc_copy_ub2gm_align(sf_col_base + run_start, src_ptr,
                                                     static_cast<uint16_t>(kNumSFPacks),
                                                     static_cast<uint32_t>(run_len * sizeof(sf_pack_t)),
                                                     static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
                                                     static_cast<uint64_t>(sf_hidden_stride * sizeof(sf_pack_t)),
                                                     static_cast<uint64_t>(64 * sizeof(sf_pack_t)));
                                if (use_scratch) {
                                    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID5);
                                    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID5);
                                }
                                m2 &= ~(((1u << run_len) - 1u) << run_start);
                            }
                        } else {
                            asc_sync_notify(PIPE_S, PIPE_MTE2, ev);
                        }
                        asc_sync_notify(PIPE_MTE3, PIPE_S, ev);
                    }

                    asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
                    asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
                    asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);
                    asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID1);
                    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
                    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID1);
                    return;
                }

                // -----------------------------------------------------------------
                // Chunked double-buffered Col-SF path:
                // - T in (kBatch..64] (all cores) and (64..132] (when C >= kTotalColTasks)
                // -----------------------------------------------------------------
                const bool col_sf_small_t = (num_tokens > kBatch and num_tokens <= 64);
                const bool col_sf_decode_t =
                    (static_cast<int64_t>(kNumVecCores) >= kTotalColTasks) and (num_tokens > 64 and num_tokens <= 132);
                if (col_sf_small_t or col_sf_decode_t) {
                    const int64_t t_base = kTotalColTasks / kNumVecCores;
                    const int64_t t_rem = kTotalColTasks % kNumVecCores;
                    const int64_t my_tasks = t_base + (vec_core_idx < t_rem ? 1 : 0);
                    if (my_tasks == 0) return;
                    const int64_t my_task_start =
                        static_cast<int64_t>(vec_core_idx) * t_base + (vec_core_idx < t_rem ? vec_core_idx : t_rem);

#pragma unroll
                    for (int s = 0; s < kRingSlots; ++s) {
                        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(s));
                        asc_sync_notify(PIPE_S, PIPE_MTE2, static_cast<event_t>(s));
                    }
                    asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID4);
                    asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID5);
                    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
                    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID1);

                    const int64_t num_chunks = engram_detail::ceil_div_i64(num_tokens, kColTokChunk);
                    const int64_t batches_per_task = engram_detail::ceil_div_i64(num_tokens, kBatch);

                    auto issue_col_idx_chunk = [&](const int ib, const int layer_id,
                                                   const int64_t chunk_idx) __aicore__ {
                        const int64_t tok_off = chunk_idx * kColTokChunk;
                        const int cnt_tok = static_cast<int>(
                            math::min<int64_t>(kColTokChunk, static_cast<int64_t>(num_tokens) - tok_off));
                        const auto src =
                            indices + (static_cast<int64_t>(layer_id) * num_tokens + tok_off) * kNumEntriesPerToken;
                        const auto ev = static_cast<event_t>(4 + ib);
                        asc_sync_wait(PIPE_S, PIPE_MTE2, ev);
                        asc_copy_gm2ub_align(
                            reinterpret_cast<__ubuf__ uint8_t*>(ub_col_idx[ib]), reinterpret_cast<__gm__ uint8_t*>(src),
                            static_cast<uint32_t>(static_cast<int64_t>(cnt_tok) * kNumEntriesPerToken * sizeof(int)));
                        asc_sync_notify(PIPE_MTE2, PIPE_S, ev);
                    };

                    const int first_layer = static_cast<int>(my_task_start / kNumEntriesPerToken);
                    asc_copy_gm2ub_align(
                        reinterpret_cast<__ubuf__ uint8_t*>(ub_peers),
                        reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ uint64_t*>(scaleup_peer_ptrs)),
                        static_cast<uint32_t>(kNumScaleupRanks * sizeof(uint64_t)));
                    issue_col_idx_chunk(0, first_layer, 0);

                    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID4);
                    if constexpr (kPrecomputeAllLayerBases) {
                        engram_detail::init_layer_bases<0, kNumLayers, engram_layout_t>(
                            ub_peers, ub_storage_bases, ub_sf_bases, reinterpret_cast<int64_t>(storage),
                            reinterpret_cast<int64_t>(sf), barrier_addr, kNumScaleupRanks, kNumSFPacks);
                    }

                    int sf_buf = 0;
                    int loaded_single_chunk_layer = (num_chunks == 1) ? first_layer : -1;

                    for (int64_t ti = 0; ti < my_tasks; ++ti) {
                        const int64_t task_id = my_task_start + ti;
                        const int t_layer = static_cast<int>(task_id / kNumEntriesPerToken);
                        const int t_e = static_cast<int>(task_id - static_cast<int64_t>(t_layer) * kNumEntriesPerToken);
                        const int peer_off = t_layer * kNumScaleupRanks;

                        int64_t layer_storage_rel = 0;
                        int64_t layer_sf_rel = 0;
                        if constexpr (not kPrecomputeAllLayerBases) {
                            engram_detail::get_layer_rel_offsets<0, kNumLayers, engram_layout_t>(
                                t_layer, reinterpret_cast<int64_t>(storage), reinterpret_cast<int64_t>(sf),
                                barrier_addr, kNumSFPacks, layer_storage_rel, layer_sf_rel);
                        }

                        const bool reuse_single_chunk =
                            (num_chunks == 1) and (ti > 0) and (t_layer == loaded_single_chunk_layer);
                        const bool keep_single_chunk_next =
                            (num_chunks == 1) and (ti + 1 < my_tasks) and
                            (static_cast<int>((task_id + 1) / kNumEntriesPerToken) == t_layer);

                        if (ti > 0 and not reuse_single_chunk) {
                            issue_col_idx_chunk(0, t_layer, 0);
                            if (num_chunks == 1) loaded_single_chunk_layer = t_layer;
                        }
                        int64_t next_pref_chunk = 1;
                        if (num_chunks > 1) {
                            issue_col_idx_chunk(1, t_layer, 1);
                            next_pref_chunk = 2;
                        }
                        int cur_ib = 0;
                        int cur_chunk_tok_len = math::min(kColTokChunk, num_tokens);
                        int load_in_chunk = 0;
                        if (ti > 0 and not reuse_single_chunk) asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID4);

                        int load_t = 0;
                        int64_t load_b = 0;
                        auto issue_col_batch = [&](const uint8_t s) __aicore__ {
                            if (load_b >= batches_per_task) return;
                            const int cnt = math::min(kBatch, num_tokens - load_t);
                            const auto slot_ub_data = ub_data_ring + static_cast<int64_t>(s) * kSlotDataBytes;
                            const auto slot_ub_sf = ub_sf_ring + static_cast<int64_t>(s) * kSlotSFBytes;

                            asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(s));
                            asc_sync_wait(PIPE_S, PIPE_MTE2, static_cast<event_t>(s));
                            uint32_t valid_mask = 0;
                            const __ubuf__ int* idx_ptr =
                                ub_col_idx[cur_ib] + load_in_chunk * kNumEntriesPerToken + t_e;
                            for (int b = 0; b < cnt; ++b) {
                                const int global_idx = idx_ptr[b * kNumEntriesPerToken];
                                if (global_idx >= 0) {
                                    valid_mask |= (1u << b);
                                    int src_entry_idx = 0;
                                    const int src_rank_global =
                                        engram_detail::div_layer_entries<0, kNumLayers, engram_layout_t>(
                                            t_layer, global_idx, src_entry_idx);
                                    const int src_scaleup_rank_idx = src_rank_global - domain_start;
                                    if (static_cast<unsigned>(src_scaleup_rank_idx) >=
                                        static_cast<unsigned>(kNumScaleupRanks))
                                        engram_detail::record_error_and_trap(error_status, kErrInvalidCommMetadata);

                                    const uint64_t storage_base =
                                        kPrecomputeAllLayerBases
                                            ? ub_storage_bases[peer_off + src_scaleup_rank_idx]
                                            : static_cast<uint64_t>(
                                                  static_cast<int64_t>(ub_peers[src_scaleup_rank_idx]) +
                                                  layer_storage_rel);
                                    const auto remote_entry = reinterpret_cast<__gm__ uint8_t*>(
                                        storage_base + static_cast<uint64_t>(src_entry_idx) * kNumHiddenBytes);
                                    asc_copy_gm2ub_align(
                                        slot_ub_data + static_cast<int64_t>(b) * kNumAlignedHiddenBytes, remote_entry,
                                        1, static_cast<uint32_t>(kNumHiddenBytes), 0, 0, false,
                                        static_cast<uint8_t>(LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV), 0, 0);

                                    const uint64_t sf_base =
                                        kPrecomputeAllLayerBases
                                            ? ub_sf_bases[peer_off + src_scaleup_rank_idx]
                                            : static_cast<uint64_t>(
                                                  static_cast<int64_t>(ub_peers[src_scaleup_rank_idx]) + layer_sf_rel);
                                    const auto remote_sf = reinterpret_cast<__gm__ sf_pack_t*>(
                                        sf_base + static_cast<uint64_t>(src_entry_idx) * kNumSFBytes);
                                    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ sf_pack_t*>(
                                                             slot_ub_sf + static_cast<int64_t>(b) * kNumAlignedSFBytes),
                                                         remote_sf, static_cast<uint32_t>(kNumSFBytes));
                                }
                            }
                            ub_slot_valid_mask[s] = valid_mask;
                            asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(s));
                            asc_sync_notify(PIPE_MTE2, PIPE_S, static_cast<event_t>(s));
                            ++load_b;
                            load_t += cnt;
                            load_in_chunk += cnt;

                            if (load_in_chunk >= cur_chunk_tok_len) {
                                const int done_ib = cur_ib;
                                if (not keep_single_chunk_next)
                                    asc_sync_notify(PIPE_S, PIPE_MTE2, static_cast<event_t>(4 + done_ib));
                                if (next_pref_chunk < num_chunks) {
                                    issue_col_idx_chunk(done_ib, t_layer, next_pref_chunk);
                                    ++next_pref_chunk;
                                }
                                if (load_t < num_tokens) {
                                    cur_ib = done_ib ^ 1;
                                    cur_chunk_tok_len = math::min(kColTokChunk, num_tokens - load_t);
                                    load_in_chunk = 0;
                                    asc_sync_wait(PIPE_MTE2, PIPE_S, static_cast<event_t>(4 + cur_ib));
                                }
                            }
                        };

#pragma unroll
                        for (int s = 0; s < kRingSlots - 1; ++s) issue_col_batch(static_cast<uint8_t>(s));

                        uint8_t s = 0;
                        int store_t = 0;
                        int store_chunk_start = 0;
                        int store_in_chunk = 0;
                        int store_chunk_len = math::min(kColTokChunk, num_tokens);
                        uint64_t chunk_valid_mask = 0;

                        const auto layer_fetched_base = math::advance_ptr<__gm__ uint8_t>(
                            fetched, static_cast<int64_t>(t_layer) * kLayerFetchedStride +
                                         static_cast<int64_t>(t_e) * kNumHiddenBytes);
                        const auto sf_col_base = fetched_sf + static_cast<int64_t>(t_layer) * sf_layer_stride +
                                                 static_cast<int64_t>(t_e) * kNumSFPacks * sf_hidden_stride;

                        asc_sync_wait(PIPE_MTE3, PIPE_S, static_cast<event_t>(sf_buf));

                        for (int64_t bid = 0; bid < batches_per_task; ++bid) {
                            const uint8_t load_s = static_cast<uint8_t>((s + kRingSlots - 1) & (kRingSlots - 1));
                            issue_col_batch(load_s);

                            const int cnt = math::min(kBatch, num_tokens - store_t);
                            const uint32_t valid_mask = ub_slot_valid_mask[s];
                            const uint32_t full_mask = (1u << cnt) - 1u;
                            const auto slot_ub_data = ub_data_ring + static_cast<int64_t>(s) * kSlotDataBytes;
                            const auto slot_ub_sf = ub_sf_ring + static_cast<int64_t>(s) * kSlotSFBytes;

                            // 1) Flush data via strided 2D MTE3 (dense fast path skips bit-scan)
                            asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(s));
                            if (valid_mask == full_mask) {
                                asc_copy_ub2gm_align(layer_fetched_base + static_cast<int64_t>(store_t) *
                                                                              kNumEntriesPerToken * kNumHiddenBytes,
                                                     slot_ub_data, static_cast<uint16_t>(cnt),
                                                     static_cast<uint32_t>(kNumHiddenBytes),
                                                     static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
                                                     static_cast<uint64_t>(kNumEntriesPerToken) * kNumHiddenBytes,
                                                     static_cast<uint64_t>(kNumAlignedHiddenBytes));
                            } else if (valid_mask != 0) {
                                uint32_t m = valid_mask;
                                while (m != 0) {
                                    const int run_start = __builtin_ctz(m);
                                    const uint32_t shifted = m >> run_start;
                                    const int run_len = __builtin_ctz(~shifted);
                                    asc_copy_ub2gm_align(
                                        layer_fetched_base + static_cast<int64_t>(store_t + run_start) *
                                                                 kNumEntriesPerToken * kNumHiddenBytes,
                                        slot_ub_data + static_cast<int64_t>(run_start) * kNumAlignedHiddenBytes,
                                        static_cast<uint16_t>(run_len), static_cast<uint32_t>(kNumHiddenBytes),
                                        static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
                                        static_cast<uint64_t>(kNumEntriesPerToken) * kNumHiddenBytes,
                                        static_cast<uint64_t>(kNumAlignedHiddenBytes));
                                    m &= ~(((1u << run_len) - 1u) << run_start);
                                }
                            }
                            asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(s));

                            // 2) Transpose slot SF into ub_sf_t[sf_buf] (64b packed + dense fast path)
                            asc_sync_wait(PIPE_MTE2, PIPE_S, static_cast<event_t>(s));
                            if (valid_mask == full_mask) {
                                chunk_valid_mask |= (static_cast<uint64_t>(full_mask) << store_in_chunk);
                                __ubuf__ sf_pack_t* const cur_sf_t = ub_sf_t[sf_buf];
                                for (int b = 0; b < cnt; ++b) {
                                    const auto ub_sf_b = reinterpret_cast<__ubuf__ const sf_pack_t*>(
                                        slot_ub_sf + static_cast<int64_t>(b) * kNumAlignedSFBytes);
                                    engram_detail::transpose_sf_to_col<kNumSFPacks>(cur_sf_t, ub_sf_b,
                                                                                    store_in_chunk + b);
                                }
                            } else if (valid_mask != 0) {
                                chunk_valid_mask |= (static_cast<uint64_t>(valid_mask) << store_in_chunk);
                                __ubuf__ sf_pack_t* const cur_sf_t = ub_sf_t[sf_buf];
                                uint32_t m = valid_mask;
                                while (m != 0) {
                                    const int b = __builtin_ctz(m);
                                    const auto ub_sf_b = reinterpret_cast<__ubuf__ const sf_pack_t*>(
                                        slot_ub_sf + static_cast<int64_t>(b) * kNumAlignedSFBytes);
                                    engram_detail::transpose_sf_to_col<kNumSFPacks>(cur_sf_t, ub_sf_b,
                                                                                    store_in_chunk + b);
                                    m &= (m - 1u);
                                }
                            }
                            asc_sync_notify(PIPE_S, PIPE_MTE2, static_cast<event_t>(s));

                            s = static_cast<uint8_t>((s + 1) & (kRingSlots - 1));
                            store_t += cnt;
                            store_in_chunk += cnt;

                            // 3) Flush completed SF tile (dense chunk fast path + single S->MTE3 fence)
                            if (store_in_chunk >= store_chunk_len) {
                                const auto sf_ev = static_cast<event_t>(sf_buf);
                                __ubuf__ sf_pack_t* const cur_sf_t = ub_sf_t[sf_buf];
                                if (chunk_valid_mask != 0) {
                                    asc_sync_notify(PIPE_S, PIPE_MTE3, sf_ev);
                                    asc_sync_wait(PIPE_S, PIPE_MTE3, sf_ev);
                                    const uint64_t full_chunk_mask =
                                        (store_chunk_len == 64) ? ~0ULL : ((1ULL << store_chunk_len) - 1ULL);
                                    if (chunk_valid_mask == full_chunk_mask) {
                                        asc_copy_ub2gm_align(
                                            sf_col_base + store_chunk_start, cur_sf_t,
                                            static_cast<uint16_t>(kNumSFPacks),
                                            static_cast<uint32_t>(store_chunk_len * sizeof(sf_pack_t)),
                                            static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
                                            static_cast<uint64_t>(sf_hidden_stride * sizeof(sf_pack_t)),
                                            static_cast<uint64_t>(64 * sizeof(sf_pack_t)));
                                    } else {
                                        uint64_t m = chunk_valid_mask;
                                        while (m != 0) {
                                            const int run_start = __builtin_ctzll(m);
                                            const uint64_t shifted = m >> run_start;
                                            const int run_len = (shifted == ~0ULL) ? 64 : __builtin_ctzll(~shifted);
                                            __ubuf__ sf_pack_t* src_ptr = cur_sf_t + run_start;
                                            const bool use_scratch = ((run_start & 15) != 0);
                                            if (use_scratch) {
                                                for (int p = 0; p < kNumSFPacks; ++p) {
                                                    for (int k = 0; k < run_len; ++k)
                                                        ub_sf_out[p * 64 + k] = cur_sf_t[p * 64 + run_start + k];
                                                }
                                                src_ptr = ub_sf_out;
                                                asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID5);
                                                asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID5);
                                            }
                                            asc_copy_ub2gm_align(
                                                sf_col_base + store_chunk_start + run_start, src_ptr,
                                                static_cast<uint16_t>(kNumSFPacks),
                                                static_cast<uint32_t>(run_len * sizeof(sf_pack_t)),
                                                static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
                                                static_cast<uint64_t>(sf_hidden_stride * sizeof(sf_pack_t)),
                                                static_cast<uint64_t>(64 * sizeof(sf_pack_t)));
                                            if (use_scratch) {
                                                asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID5);
                                                asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID5);
                                            }
                                            if (run_len == 64)
                                                m = 0;
                                            else
                                                m &= ~(((1ULL << run_len) - 1ULL) << run_start);
                                        }
                                    }
                                }
                                asc_sync_notify(PIPE_MTE3, PIPE_S, sf_ev);

                                sf_buf ^= 1;
                                store_chunk_start = store_t;
                                store_in_chunk = 0;
                                store_chunk_len = math::min(kColTokChunk, num_tokens - store_t);
                                chunk_valid_mask = 0;
                                if (store_t < num_tokens)
                                    asc_sync_wait(PIPE_MTE3, PIPE_S, static_cast<event_t>(sf_buf));
                            }
                        }
                    }

#pragma unroll
                    for (int s = 0; s < kRingSlots; ++s) {
                        asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(s));
                        asc_sync_wait(PIPE_S, PIPE_MTE2, static_cast<event_t>(s));
                    }
                    asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID4);
                    asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID5);
                    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
                    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID1);
                    return;
                }
            }
        }

        // =========================================================================
        // High-throughput fetch path:
        // - Small regime (total_batches_per_layer < 2 * AIV or kBatch < 2):
        //   contiguous per-core partition so all AIV cores participate on tiny T.
        // - Medium/Large regime (total_batches_per_layer >= 2 * AIV, kBatch >= 2):
        //   adaptive cyclic tile striping + per-core tile/layer phase staggering +
        //   intra-batch load rotation. Eliminates tail-padding core imbalance and
        //   lockstep hotspot collisions (e.g. padded decode graphs) while preserving
        //   full kBatch MTE3 coalescing and UB idx prefetch.
        // =========================================================================
        const int64_t total_batches_per_layer = engram_detail::ceil_div_i64(num_entries, kBatch);
        constexpr int kCyclicPrefillTileBatches = (kIdxChunk >= 4 * kBatch) ? 4 : 1;
        const bool use_cyclic_tiles =
            (kBatch >= 2) and (kIdxChunk >= kBatch) and (total_batches_per_layer >= 2LL * kNumVecCores);

        if (use_cyclic_tiles) {
            const int tile_batches = (total_batches_per_layer >= 64LL * kNumVecCores) ? kCyclicPrefillTileBatches : 1;
            const int64_t tile_entries = static_cast<int64_t>(tile_batches) * kBatch;
            const int64_t num_tiles = engram_detail::ceil_div_i64(num_entries, tile_entries);
            if (vec_core_idx >= num_tiles) return;
            const int64_t my_tiles = (num_tiles - 1 - vec_core_idx) / kNumVecCores + 1;

            const int64_t last_tile_id = num_tiles - 1;
            const int64_t last_tile_len = num_entries - last_tile_id * tile_entries;
            const int64_t last_tile_batches = engram_detail::ceil_div_i64(last_tile_len, kBatch);
            const bool owns_last_tile = (vec_core_idx == static_cast<int>(last_tile_id % kNumVecCores));
            const int64_t batches_per_layer =
                (my_tiles - (owns_last_tile ? 1 : 0)) * tile_batches + (owns_last_tile ? last_tile_batches : 0);
            const int64_t total_batches = static_cast<int64_t>(kNumLayers) * batches_per_layer;
            const int64_t total_tile_steps = static_cast<int64_t>(kNumLayers) * my_tiles;

            const int64_t tile_phase = (static_cast<int64_t>(vec_core_idx) * my_tiles) / kNumVecCores;
            const int layer_phase = (kNumLayers > 1) ? (vec_core_idx % kNumLayers) : 0;
            const int intra_rot = vec_core_idx & 7;

            auto decode_tile_step = [&](const int64_t step, int& out_layer, int64_t& out_start,
                                        int& out_len) __aicore__ {
                const int64_t li = step / my_tiles;
                const int64_t ti = step - li * my_tiles;
                int layer = static_cast<int>(li) + layer_phase;
                if (layer >= kNumLayers) layer -= kNumLayers;
                int64_t k = ti + tile_phase;
                if (k >= my_tiles) k -= my_tiles;
                const int64_t tile_id = static_cast<int64_t>(vec_core_idx) + k * kNumVecCores;
                const int64_t start = tile_id * tile_entries;
                out_layer = layer;
                out_start = start;
                out_len = static_cast<int>(math::min<int64_t>(tile_entries, num_entries - start));
            };

            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub_peers),
                                 reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ uint64_t*>(scaleup_peer_ptrs)),
                                 static_cast<uint32_t>(kNumScaleupRanks * sizeof(uint64_t)));
            asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID2);

            auto issue_tile_idx = [&](const int buf_id, const int c_layer, const int64_t c_start,
                                      const int c_len) __aicore__ {
                const auto src_ptr = indices + static_cast<int64_t>(c_layer) * num_entries + c_start;
                asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub_indices[buf_id]),
                                     reinterpret_cast<__gm__ uint8_t*>(src_ptr),
                                     static_cast<uint32_t>(static_cast<int64_t>(c_len) * sizeof(int)));
                asc_sync_notify(PIPE_MTE2, PIPE_S, static_cast<event_t>(buf_id));
            };

            int cur_buf = 0;
            int cur_pos = 0;
            int cur_tile_layer = 0;
            int64_t cur_tile_start = 0;
            int cur_tile_len = 0;
            decode_tile_step(0, cur_tile_layer, cur_tile_start, cur_tile_len);
            issue_tile_idx(0, cur_tile_layer, cur_tile_start, cur_tile_len);

            int next_tile_layer = 0;
            int64_t next_tile_start = 0;
            int next_tile_len = 0;
            int64_t next_prefetch_step = 1;
            if (total_tile_steps > 1) {
                decode_tile_step(1, next_tile_layer, next_tile_start, next_tile_len);
                issue_tile_idx(1, next_tile_layer, next_tile_start, next_tile_len);
                next_prefetch_step = 2;
            }

            asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID2);
            if constexpr (kPrecomputeAllLayerBases) {
                engram_detail::init_layer_bases<0, kNumLayers, engram_layout_t>(
                    ub_peers, ub_storage_bases, ub_sf_bases, reinterpret_cast<int64_t>(storage),
                    reinterpret_cast<int64_t>(sf), barrier_addr, kNumScaleupRanks, kNumSFPacks);
            }

#pragma unroll
            for (int s = 0; s < kRingSlots; ++s) asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(s));

            asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);

            const bool sf_is_flat_row_major =
                (sf_hidden_stride == 1) and
                (sf_token_stride == static_cast<int64_t>(kNumEntriesPerToken) * kNumSFPacks);
            const int64_t sf_te_stride = static_cast<int64_t>(kNumSFPacks) * sf_hidden_stride;

            int slot_layer[kRingSlots];
            int64_t slot_entry_start[kRingSlots];
            int slot_cnt[kRingSlots];
            int64_t load_batch_idx = 0;
            int cached_rel_layer = -1;
            int64_t cur_layer_storage_rel = 0;
            int64_t cur_layer_sf_rel = 0;

            auto issue_cyclic_batch_load = [&](const uint8_t slot) __aicore__ {
                if (load_batch_idx >= total_batches) return;
                if (cur_pos == cur_tile_len) {
                    const int done_buf = cur_buf;
                    cur_buf = done_buf ^ 1;
                    cur_tile_layer = next_tile_layer;
                    cur_tile_start = next_tile_start;
                    cur_tile_len = next_tile_len;
                    cur_pos = 0;
                    if (next_prefetch_step < total_tile_steps) {
                        asc_sync_notify(PIPE_S, PIPE_MTE2, static_cast<event_t>(done_buf));
                        asc_sync_wait(PIPE_S, PIPE_MTE2, static_cast<event_t>(done_buf));
                        decode_tile_step(next_prefetch_step, next_tile_layer, next_tile_start, next_tile_len);
                        issue_tile_idx(done_buf, next_tile_layer, next_tile_start, next_tile_len);
                        ++next_prefetch_step;
                    }
                    asc_sync_wait(PIPE_MTE2, PIPE_S, static_cast<event_t>(cur_buf));
                }

                const int b_layer = cur_tile_layer;
                const int64_t b_entry_start = cur_tile_start + cur_pos;
                const int cnt = static_cast<int>(math::min<int64_t>(kBatch, cur_tile_len - cur_pos));
                const int sub_off = cur_pos;
                cur_pos += cnt;

                const int peer_off = b_layer * kNumScaleupRanks;
                if constexpr (not kPrecomputeAllLayerBases) {
                    if (b_layer != cached_rel_layer) {
                        engram_detail::get_layer_rel_offsets<0, kNumLayers, engram_layout_t>(
                            b_layer, reinterpret_cast<int64_t>(storage), reinterpret_cast<int64_t>(sf), barrier_addr,
                            kNumSFPacks, cur_layer_storage_rel, cur_layer_sf_rel);
                        cached_rel_layer = b_layer;
                    }
                }
                const auto slot_ub_data = ub_data_ring + static_cast<int64_t>(slot) * kSlotDataBytes;
                const auto slot_ub_sf = ub_sf_ring + static_cast<int64_t>(slot) * kSlotSFBytes;

                asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(slot));
                uint32_t valid_mask = 0;
                for (int bi = 0; bi < cnt; ++bi) {
                    const int b = (cnt == 8) ? ((bi + intra_rot) & 7) : bi;
                    const int global_idx = ub_indices[cur_buf][sub_off + b];
                    if (global_idx >= 0) {
                        valid_mask |= (1u << b);
                        int src_entry_idx = 0;
                        const int src_rank_global = engram_detail::div_layer_entries<0, kNumLayers, engram_layout_t>(
                            b_layer, global_idx, src_entry_idx);
                        const int src_scaleup_rank_idx = src_rank_global - domain_start;
                        if (static_cast<unsigned>(src_scaleup_rank_idx) >= static_cast<unsigned>(kNumScaleupRanks))
                            engram_detail::record_error_and_trap(error_status, kErrInvalidCommMetadata);

                        const uint64_t storage_base =
                            kPrecomputeAllLayerBases
                                ? ub_storage_bases[peer_off + src_scaleup_rank_idx]
                                : static_cast<uint64_t>(static_cast<int64_t>(ub_peers[src_scaleup_rank_idx]) +
                                                        cur_layer_storage_rel);
                        const auto remote_entry = reinterpret_cast<__gm__ uint8_t*>(
                            storage_base + static_cast<uint64_t>(src_entry_idx) * kNumHiddenBytes);
                        asc_copy_gm2ub_align(slot_ub_data + static_cast<int64_t>(b) * kNumAlignedHiddenBytes,
                                             remote_entry, 1, static_cast<uint32_t>(kNumHiddenBytes), 0, 0, false,
                                             static_cast<uint8_t>(LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV), 0, 0);

                        if constexpr (kNumSFPacks > 0) {
                            const uint64_t sf_base =
                                kPrecomputeAllLayerBases
                                    ? ub_sf_bases[peer_off + src_scaleup_rank_idx]
                                    : static_cast<uint64_t>(static_cast<int64_t>(ub_peers[src_scaleup_rank_idx]) +
                                                            cur_layer_sf_rel);
                            const auto remote_sf = reinterpret_cast<__gm__ sf_pack_t*>(
                                sf_base + static_cast<uint64_t>(src_entry_idx) * kNumSFBytes);
                            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ sf_pack_t*>(
                                                     slot_ub_sf + static_cast<int64_t>(b) * kNumAlignedSFBytes),
                                                 remote_sf, static_cast<uint32_t>(kNumSFBytes));
                        }
                    }
                }
                ub_slot_valid_mask[slot] = valid_mask;
                slot_layer[slot] = b_layer;
                slot_entry_start[slot] = b_entry_start;
                slot_cnt[slot] = cnt;
                asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(slot));
                ++load_batch_idx;
            };

#pragma unroll
            for (int s = 0; s < kRingSlots - 1; ++s) issue_cyclic_batch_load(static_cast<uint8_t>(s));

            uint8_t slot = 0;
            for (int64_t batch_id = 0; batch_id < total_batches; ++batch_id) {
                const uint8_t load_slot = kSlotsPow2 ? static_cast<uint8_t>((slot + kRingSlots - 1) & (kRingSlots - 1))
                                                     : static_cast<uint8_t>((slot + kRingSlots - 1) % kRingSlots);
                issue_cyclic_batch_load(load_slot);

                const int s_layer = slot_layer[slot];
                const int64_t base_entry_idx = slot_entry_start[slot];
                const int cnt = slot_cnt[slot];
                const uint32_t valid_mask = ub_slot_valid_mask[slot];
                const uint32_t full_mask = (1u << cnt) - 1u;
                const auto slot_ub_data = ub_data_ring + static_cast<int64_t>(slot) * kSlotDataBytes;
                const auto slot_ub_sf = ub_sf_ring + static_cast<int64_t>(slot) * kSlotSFBytes;
                const auto slot_fetched = math::advance_ptr<__gm__ uint8_t>(
                    fetched, static_cast<int64_t>(s_layer) * kLayerFetchedStride + base_entry_idx * kNumHiddenBytes);
                const auto layer_fetched_sf = fetched_sf + static_cast<int64_t>(s_layer) * sf_layer_stride;

                asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(slot));
                if (valid_mask == full_mask) {
                    asc_copy_ub2gm_align(slot_fetched, slot_ub_data,
                                         static_cast<uint32_t>(static_cast<int64_t>(cnt) * kNumHiddenBytes));
                    if constexpr (kNumSFPacks > 0) {
                        if (sf_is_flat_row_major) {
                            const auto sf_dst = layer_fetched_sf + base_entry_idx * kNumSFPacks;
                            asc_copy_ub2gm_align(sf_dst, reinterpret_cast<__ubuf__ sf_pack_t*>(slot_ub_sf),
                                                 static_cast<uint16_t>(cnt), static_cast<uint32_t>(kNumSFBytes),
                                                 static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
                                                 static_cast<uint64_t>(kNumSFBytes),
                                                 static_cast<uint64_t>(kNumAlignedSFBytes));
                        } else {
                            int t = static_cast<int>(base_entry_idx / kNumEntriesPerToken);
                            int te = static_cast<int>(base_entry_idx - static_cast<int64_t>(t) * kNumEntriesPerToken);
                            auto sf_dst = layer_fetched_sf + static_cast<int64_t>(t) * sf_token_stride +
                                          static_cast<int64_t>(te) * sf_te_stride;
                            for (int b = 0; b < cnt; ++b) {
                                const auto ub_sf_b = reinterpret_cast<__ubuf__ sf_pack_t*>(
                                    slot_ub_sf + static_cast<int64_t>(b) * kNumAlignedSFBytes);
                                engram_detail::copy_sf_entry_strided<kNumSFPacks>(sf_dst, ub_sf_b, sf_hidden_stride);
                                ++te;
                                if (te == kNumEntriesPerToken) {
                                    te = 0;
                                    ++t;
                                    sf_dst = layer_fetched_sf + static_cast<int64_t>(t) * sf_token_stride;
                                } else {
                                    sf_dst += sf_te_stride;
                                }
                            }
                        }
                    }
                } else if (valid_mask != 0) {
                    uint32_t m = valid_mask;
                    while (m != 0) {
                        const int run_start = __builtin_ctz(m);
                        const uint32_t shifted = m >> run_start;
                        const int run_len = __builtin_ctz(~shifted);

                        asc_copy_ub2gm_align(slot_fetched + static_cast<int64_t>(run_start) * kNumHiddenBytes,
                                             slot_ub_data + static_cast<int64_t>(run_start) * kNumAlignedHiddenBytes,
                                             static_cast<uint32_t>(static_cast<int64_t>(run_len) * kNumHiddenBytes));

                        if constexpr (kNumSFPacks > 0) {
                            if (sf_is_flat_row_major) {
                                const auto sf_dst = layer_fetched_sf + (base_entry_idx + run_start) * kNumSFPacks;
                                const auto ub_sf_run = reinterpret_cast<__ubuf__ sf_pack_t*>(
                                    slot_ub_sf + static_cast<int64_t>(run_start) * kNumAlignedSFBytes);
                                asc_copy_ub2gm_align(sf_dst, ub_sf_run, static_cast<uint16_t>(run_len),
                                                     static_cast<uint32_t>(kNumSFBytes),
                                                     static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
                                                     static_cast<uint64_t>(kNumSFBytes),
                                                     static_cast<uint64_t>(kNumAlignedSFBytes));
                            } else {
                                const int64_t run_entry = base_entry_idx + run_start;
                                int t = static_cast<int>(run_entry / kNumEntriesPerToken);
                                int te = static_cast<int>(run_entry - static_cast<int64_t>(t) * kNumEntriesPerToken);
                                auto sf_dst = layer_fetched_sf + static_cast<int64_t>(t) * sf_token_stride +
                                              static_cast<int64_t>(te) * sf_te_stride;
                                for (int b = run_start; b < run_start + run_len; ++b) {
                                    const auto ub_sf_b = reinterpret_cast<__ubuf__ sf_pack_t*>(
                                        slot_ub_sf + static_cast<int64_t>(b) * kNumAlignedSFBytes);
                                    engram_detail::copy_sf_entry_strided<kNumSFPacks>(sf_dst, ub_sf_b,
                                                                                      sf_hidden_stride);
                                    ++te;
                                    if (te == kNumEntriesPerToken) {
                                        te = 0;
                                        ++t;
                                        sf_dst = layer_fetched_sf + static_cast<int64_t>(t) * sf_token_stride;
                                    } else {
                                        sf_dst += sf_te_stride;
                                    }
                                }
                            }
                        }

                        m &= ~(((1u << run_len) - 1u) << run_start);
                    }
                }
                asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(slot));

                slot = kSlotsPow2 ? static_cast<uint8_t>((slot + 1) & (kRingSlots - 1))
                                  : static_cast<uint8_t>((slot + 1) % kRingSlots);
            }

#pragma unroll
            for (int s = 0; s < kRingSlots; ++s) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(s));
            return;
        }

        // =========================================================================
        // Small-T contiguous path (all AIV cores active when num_entries < 2*AIV*kBatch)
        // =========================================================================
        const int64_t base_count = num_entries / kNumVecCores;
        const int64_t rem_count = num_entries % kNumVecCores;
        const int64_t my_count = base_count + (vec_core_idx < rem_count ? 1 : 0);
        if (my_count == 0) return;
        const int64_t my_start =
            static_cast<int64_t>(vec_core_idx) * base_count + (vec_core_idx < rem_count ? vec_core_idx : rem_count);

        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub_peers),
                             reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ uint64_t*>(scaleup_peer_ptrs)),
                             static_cast<uint32_t>(kNumScaleupRanks * sizeof(uint64_t)));
        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID2);

        const int64_t chunks_per_layer = engram_detail::ceil_div_i64(my_count, kIdxChunk);
        const int64_t total_idx_chunks = static_cast<int64_t>(kNumLayers) * chunks_per_layer;

        auto issue_idx_chunk = [&](const int buf_id, const int64_t chunk_id) __aicore__ -> int {
            const int64_t c_layer = chunk_id / chunks_per_layer;
            const int64_t c_sub = chunk_id - c_layer * chunks_per_layer;
            const int64_t c_off = c_sub * kIdxChunk;
            const int cnt = static_cast<int>(math::min<int64_t>(kIdxChunk, my_count - c_off));
            const auto src_ptr = indices + c_layer * num_entries + my_start + c_off;
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub_indices[buf_id]),
                                 reinterpret_cast<__gm__ uint8_t*>(src_ptr),
                                 static_cast<uint32_t>(static_cast<int64_t>(cnt) * sizeof(int)));
            asc_sync_notify(PIPE_MTE2, PIPE_S, static_cast<event_t>(buf_id));
            return cnt;
        };

        int cur_buf = 0;
        int cur_pos = 0;
        int cur_len = issue_idx_chunk(0, 0);
        int next_len = 0;
        int64_t next_chunk_id = 1;
        if (total_idx_chunks > 1) {
            next_len = issue_idx_chunk(1, 1);
            next_chunk_id = 2;
        }

        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID2);
        if constexpr (kPrecomputeAllLayerBases) {
            engram_detail::init_layer_bases<0, kNumLayers, engram_layout_t>(
                ub_peers, ub_storage_bases, ub_sf_bases, reinterpret_cast<int64_t>(storage),
                reinterpret_cast<int64_t>(sf), barrier_addr, kNumScaleupRanks, kNumSFPacks);
        }

#pragma unroll
        for (int s = 0; s < kRingSlots; ++s) asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(s));

        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);

        auto next_global_idx = [&]() __aicore__ -> int {
            if (cur_pos == cur_len) {
                const int done_buf = cur_buf;
                if (next_chunk_id < total_idx_chunks) {
                    asc_sync_notify(PIPE_S, PIPE_MTE2, static_cast<event_t>(done_buf));
                    asc_sync_wait(PIPE_S, PIPE_MTE2, static_cast<event_t>(done_buf));
                    const int refill_len = issue_idx_chunk(done_buf, next_chunk_id);
                    ++next_chunk_id;
                    cur_buf = done_buf ^ 1;
                    cur_len = next_len;
                    next_len = refill_len;
                } else {
                    cur_buf = done_buf ^ 1;
                    cur_len = next_len;
                    next_len = 0;
                }
                cur_pos = 0;
                asc_sync_wait(PIPE_MTE2, PIPE_S, static_cast<event_t>(cur_buf));
            }
            return ub_indices[cur_buf][cur_pos++];
        };

        const int64_t batches_per_layer = engram_detail::ceil_div_i64(my_count, kBatch);
        const int64_t total_batches = static_cast<int64_t>(kNumLayers) * batches_per_layer;
        const auto fetched_base = math::advance_ptr<__gm__ uint8_t>(fetched, my_start * kNumHiddenBytes);
        const bool sf_is_flat_row_major =
            (sf_hidden_stride == 1) and (sf_token_stride == static_cast<int64_t>(kNumEntriesPerToken) * kNumSFPacks);

        int load_layer = 0;
        int64_t load_local_i = 0;
        int64_t load_batch_idx = 0;
        int cached_rel_layer = -1;
        int64_t cur_layer_storage_rel = 0;
        int64_t cur_layer_sf_rel = 0;

        auto issue_next_batch_load = [&](const uint8_t slot) __aicore__ {
            if (load_batch_idx >= total_batches) return;
            const int b_layer = load_layer;
            const int cnt = static_cast<int>(math::min<int64_t>(kBatch, my_count - load_local_i));
            const int peer_off = b_layer * kNumScaleupRanks;
            if constexpr (not kPrecomputeAllLayerBases) {
                if (b_layer != cached_rel_layer) {
                    engram_detail::get_layer_rel_offsets<0, kNumLayers, engram_layout_t>(
                        b_layer, reinterpret_cast<int64_t>(storage), reinterpret_cast<int64_t>(sf), barrier_addr,
                        kNumSFPacks, cur_layer_storage_rel, cur_layer_sf_rel);
                    cached_rel_layer = b_layer;
                }
            }
            const auto slot_ub_data = ub_data_ring + static_cast<int64_t>(slot) * kSlotDataBytes;
            const auto slot_ub_sf = ub_sf_ring + static_cast<int64_t>(slot) * kSlotSFBytes;

            asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(slot));
            uint32_t valid_mask = 0;
            for (int b = 0; b < cnt; ++b) {
                const int global_idx = next_global_idx();
                if (global_idx >= 0) {
                    valid_mask |= (1u << b);
                    int src_entry_idx = 0;
                    const int src_rank_global = engram_detail::div_layer_entries<0, kNumLayers, engram_layout_t>(
                        b_layer, global_idx, src_entry_idx);
                    const int src_scaleup_rank_idx = src_rank_global - domain_start;
                    if (static_cast<unsigned>(src_scaleup_rank_idx) >= static_cast<unsigned>(kNumScaleupRanks))
                        engram_detail::record_error_and_trap(error_status, kErrInvalidCommMetadata);

                    const uint64_t storage_base =
                        kPrecomputeAllLayerBases
                            ? ub_storage_bases[peer_off + src_scaleup_rank_idx]
                            : static_cast<uint64_t>(static_cast<int64_t>(ub_peers[src_scaleup_rank_idx]) +
                                                    cur_layer_storage_rel);
                    const auto remote_entry = reinterpret_cast<__gm__ uint8_t*>(
                        storage_base + static_cast<uint64_t>(src_entry_idx) * kNumHiddenBytes);
                    asc_copy_gm2ub_align(slot_ub_data + static_cast<int64_t>(b) * kNumAlignedHiddenBytes, remote_entry,
                                         1, static_cast<uint32_t>(kNumHiddenBytes), 0, 0, false,
                                         static_cast<uint8_t>(LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV), 0, 0);

                    if constexpr (kNumSFPacks > 0) {
                        const uint64_t sf_base =
                            kPrecomputeAllLayerBases
                                ? ub_sf_bases[peer_off + src_scaleup_rank_idx]
                                : static_cast<uint64_t>(static_cast<int64_t>(ub_peers[src_scaleup_rank_idx]) +
                                                        cur_layer_sf_rel);
                        const auto remote_sf = reinterpret_cast<__gm__ sf_pack_t*>(
                            sf_base + static_cast<uint64_t>(src_entry_idx) * kNumSFBytes);
                        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ sf_pack_t*>(
                                                 slot_ub_sf + static_cast<int64_t>(b) * kNumAlignedSFBytes),
                                             remote_sf, static_cast<uint32_t>(kNumSFBytes));
                    }
                }
            }
            ub_slot_valid_mask[slot] = valid_mask;
            asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(slot));

            ++load_batch_idx;
            load_local_i += cnt;
            if (load_local_i >= my_count) {
                load_local_i = 0;
                ++load_layer;
            }
        };

#pragma unroll
        for (int s = 0; s < kRingSlots - 1; ++s) issue_next_batch_load(static_cast<uint8_t>(s));

        // Precompute initial (tok, te) once per core -> ZERO inner-loop divisions in SF store!
        const int init_store_tok = static_cast<int>(my_start / kNumEntriesPerToken);
        const int init_store_te =
            static_cast<int>(my_start - static_cast<int64_t>(init_store_tok) * kNumEntriesPerToken);
        int store_tok = init_store_tok;
        int store_te = init_store_te;

        uint8_t slot = 0;
        int store_layer = 0;
        int64_t store_local_i = 0;
        const int64_t sf_te_stride = static_cast<int64_t>(kNumSFPacks) * sf_hidden_stride;

        for (int64_t batch_id = 0; batch_id < total_batches; ++batch_id) {
            const uint8_t load_slot = kSlotsPow2 ? static_cast<uint8_t>((slot + kRingSlots - 1) & (kRingSlots - 1))
                                                 : static_cast<uint8_t>((slot + kRingSlots - 1) % kRingSlots);
            issue_next_batch_load(load_slot);

            const int cnt = static_cast<int>(math::min<int64_t>(kBatch, my_count - store_local_i));
            const uint32_t valid_mask = ub_slot_valid_mask[slot];
            const uint32_t full_mask = (1u << cnt) - 1u;
            const auto slot_ub_data = ub_data_ring + static_cast<int64_t>(slot) * kSlotDataBytes;
            const auto slot_ub_sf = ub_sf_ring + static_cast<int64_t>(slot) * kSlotSFBytes;
            const auto slot_fetched = fetched_base + static_cast<int64_t>(store_layer) * kLayerFetchedStride +
                                      store_local_i * kNumHiddenBytes;
            const auto layer_fetched_sf = fetched_sf + static_cast<int64_t>(store_layer) * sf_layer_stride;
            const int64_t base_entry_idx = my_start + store_local_i;

            asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(slot));
            if (valid_mask == full_mask) {
                asc_copy_ub2gm_align(slot_fetched, slot_ub_data,
                                     static_cast<uint32_t>(static_cast<int64_t>(cnt) * kNumHiddenBytes));
                if constexpr (kNumSFPacks > 0) {
                    if (sf_is_flat_row_major) {
                        const auto sf_dst = layer_fetched_sf + base_entry_idx * kNumSFPacks;
                        asc_copy_ub2gm_align(sf_dst, reinterpret_cast<__ubuf__ sf_pack_t*>(slot_ub_sf),
                                             static_cast<uint16_t>(cnt), static_cast<uint32_t>(kNumSFBytes),
                                             static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
                                             static_cast<uint64_t>(kNumSFBytes),
                                             static_cast<uint64_t>(kNumAlignedSFBytes));
                    } else {
                        int t = store_tok;
                        int te = store_te;
                        auto sf_dst = layer_fetched_sf + static_cast<int64_t>(t) * sf_token_stride +
                                      static_cast<int64_t>(te) * sf_te_stride;
                        for (int b = 0; b < cnt; ++b) {
                            const auto ub_sf_b = reinterpret_cast<__ubuf__ sf_pack_t*>(
                                slot_ub_sf + static_cast<int64_t>(b) * kNumAlignedSFBytes);
                            engram_detail::copy_sf_entry_strided<kNumSFPacks>(sf_dst, ub_sf_b, sf_hidden_stride);
                            ++te;
                            if (te == kNumEntriesPerToken) {
                                te = 0;
                                ++t;
                                sf_dst = layer_fetched_sf + static_cast<int64_t>(t) * sf_token_stride;
                            } else {
                                sf_dst += sf_te_stride;
                            }
                        }
                    }
                }
            } else if (valid_mask != 0) {
                uint32_t m = valid_mask;
                while (m != 0) {
                    const int run_start = __builtin_ctz(m);
                    const uint32_t shifted = m >> run_start;
                    const int run_len = __builtin_ctz(~shifted);

                    asc_copy_ub2gm_align(slot_fetched + static_cast<int64_t>(run_start) * kNumHiddenBytes,
                                         slot_ub_data + static_cast<int64_t>(run_start) * kNumAlignedHiddenBytes,
                                         static_cast<uint32_t>(static_cast<int64_t>(run_len) * kNumHiddenBytes));

                    if constexpr (kNumSFPacks > 0) {
                        if (sf_is_flat_row_major) {
                            const auto sf_dst = layer_fetched_sf + (base_entry_idx + run_start) * kNumSFPacks;
                            const auto ub_sf_run = reinterpret_cast<__ubuf__ sf_pack_t*>(
                                slot_ub_sf + static_cast<int64_t>(run_start) * kNumAlignedSFBytes);
                            asc_copy_ub2gm_align(
                                sf_dst, ub_sf_run, static_cast<uint16_t>(run_len), static_cast<uint32_t>(kNumSFBytes),
                                static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
                                static_cast<uint64_t>(kNumSFBytes), static_cast<uint64_t>(kNumAlignedSFBytes));
                        } else {
                            int t = store_tok;
                            int te = store_te + run_start;
                            if constexpr (kNumEntriesPerToken >= kBatch) {
                                if (te >= kNumEntriesPerToken) {
                                    te -= kNumEntriesPerToken;
                                    ++t;
                                }
                            } else {
                                while (te >= kNumEntriesPerToken) {
                                    te -= kNumEntriesPerToken;
                                    ++t;
                                }
                            }
                            auto sf_dst = layer_fetched_sf + static_cast<int64_t>(t) * sf_token_stride +
                                          static_cast<int64_t>(te) * sf_te_stride;
                            for (int b = run_start; b < run_start + run_len; ++b) {
                                const auto ub_sf_b = reinterpret_cast<__ubuf__ sf_pack_t*>(
                                    slot_ub_sf + static_cast<int64_t>(b) * kNumAlignedSFBytes);
                                engram_detail::copy_sf_entry_strided<kNumSFPacks>(sf_dst, ub_sf_b, sf_hidden_stride);
                                ++te;
                                if (te == kNumEntriesPerToken) {
                                    te = 0;
                                    ++t;
                                    sf_dst = layer_fetched_sf + static_cast<int64_t>(t) * sf_token_stride;
                                } else {
                                    sf_dst += sf_te_stride;
                                }
                            }
                        }
                    }

                    m &= ~(((1u << run_len) - 1u) << run_start);
                }
            }
            asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(slot));

            slot = kSlotsPow2 ? static_cast<uint8_t>((slot + 1) & (kRingSlots - 1))
                              : static_cast<uint8_t>((slot + 1) % kRingSlots);
            store_local_i += cnt;
            if (store_local_i >= my_count) {
                store_local_i = 0;
                ++store_layer;
                store_tok = init_store_tok;
                store_te = init_store_te;
            } else if constexpr (kNumSFPacks > 0) {
                store_te += cnt;
                if constexpr (kNumEntriesPerToken >= kBatch) {
                    if (store_te >= kNumEntriesPerToken) {
                        store_te -= kNumEntriesPerToken;
                        ++store_tok;
                    }
                } else {
                    while (store_te >= kNumEntriesPerToken) {
                        store_te -= kNumEntriesPerToken;
                        ++store_tok;
                    }
                }
            }
        }

#pragma unroll
        for (int s = 0; s < kRingSlots; ++s) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(s));
    }  // else (!kUseMetadataFreeFallback)
}

}  // namespace deepep::engram
