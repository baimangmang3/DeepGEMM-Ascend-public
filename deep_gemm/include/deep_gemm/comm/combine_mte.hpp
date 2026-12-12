#pragma once

#include <cstdint>
#include <deep_gemm/common.hpp>

namespace deep_gemm::mega_moe::comm {

// Shared with CPU tests: 64-AIV MTE Combine ownership, UB layout, cross-block burst, and peer-scatter order.
constexpr uint32_t kCombineMetaCacheMaxBlocks = 64;
constexpr uint32_t kCombineMetaCacheFallbackBlocks = 16;
constexpr uint32_t kCombineMteOverlapMaxTokens = 256;
constexpr uint32_t kCombineMteReadyBatchMaxBlocks = 8;

__aicore__ constexpr uint32_t combine_mte_gcd(uint32_t a, uint32_t b) {
    while (b != 0) {
        const uint32_t r = a % b;
        a = b;
        b = r;
    }
    return a;
}

// Coprime stride inside a ready M-block burst or ready-block batch (inspired by TileXR MoeCombineMemory permStride).
__aicore__ constexpr uint32_t combine_mte_perm_stride(uint32_t count) {
    if (count <= 2)
        return 1;
    for (uint32_t stride = count / 2 + 1; stride < count; ++stride) {
        if (combine_mte_gcd(stride, count) == 1)
            return stride;
    }
    return 1;
}

__aicore__ constexpr uint32_t combine_mte_perm_start(uint32_t rank_idx, uint32_t block_idx, uint32_t count) {
    return count <= 1 ? 0 : (rank_idx + block_idx) % count;
}

// Bijective 64-AIV row ownership within an M-block (stride = kNumAIVs = 64).
// Flips AIV0/AIV1 half every block so:
//   - BS=32 (valid_m=32, 6 blocks): even blocks -> all 32 AIV0s (both domains), odd blocks -> all 32 AIV1s; all 64 AIVs send 3 rows each.
//   - BS>=64 (valid_m>=64): all 64 AIVs participate on every block, and every row owned by AIV1 still satisfies row % kNumAICores == core_idx.
__aicore__ constexpr uint32_t combine_mte_64aiv_first_row(uint32_t core_idx, uint32_t subblock_idx, uint32_t pool_block_idx) {
    return ((subblock_idx ^ (pool_block_idx & 1u)) * kNumAICores) + core_idx;
}

// Rank-staggered block index inside a contiguous ready batch [0, ready_count).
__aicore__ constexpr uint32_t combine_mte_ready_block_offset(uint32_t rank_idx, uint32_t ready_count, uint32_t step) {
    if (ready_count <= 1)
        return 0;
    const uint32_t start = rank_idx % ready_count;
    const uint32_t stride = combine_mte_perm_stride(ready_count);
    return (start + step * stride) % ready_count;
}

// Reserve an aligned UB table for logical-block src_metadata only when enough UB remains for push stages.
__aicore__ constexpr uint32_t combine_mte_meta_cache_blocks(uint32_t avail_ub_bytes, uint32_t row_bytes,
                                                            uint32_t min_push_stages, uint32_t max_owned_rows_per_block) {
    const uint32_t min_push_bytes = min_push_stages * row_bytes;
    const uint32_t max_cache_bytes = aligned(kCombineMetaCacheMaxBlocks * max_owned_rows_per_block * static_cast<uint32_t>(sizeof(uint32_t)),
                                             kDataBlockBytes);
    if (avail_ub_bytes >= min_push_bytes + max_cache_bytes)
        return kCombineMetaCacheMaxBlocks;
    const uint32_t fallback_cache_bytes = aligned(kCombineMetaCacheFallbackBlocks * max_owned_rows_per_block * static_cast<uint32_t>(sizeof(uint32_t)),
                                                  kDataBlockBytes);
    if (avail_ub_bytes >= min_push_bytes + fallback_cache_bytes)
        return kCombineMetaCacheFallbackBlocks;
    return 0;
}

__aicore__ constexpr uint32_t combine_mte_push_stages(uint32_t avail_ub_bytes, uint32_t row_bytes,
                                                      uint32_t meta_cache_bytes, uint32_t max_push_stages) {
    if (avail_ub_bytes <= meta_cache_bytes or row_bytes == 0)
        return 0;
    const uint32_t stages = (avail_ub_bytes - meta_cache_bytes) / row_bytes;
    return stages < max_push_stages ? stages : max_push_stages;
}

__aicore__ constexpr uint32_t combine_mte_burst_rows(uint32_t first_row, uint32_t valid_m,
                                                     uint32_t row_stride, uint32_t max_burst_rows) {
    if (first_row >= valid_m or row_stride == 0 or max_burst_rows == 0)
        return 0;
    const uint32_t owned = (valid_m - first_row + row_stride - 1) / row_stride;
    return owned < max_burst_rows ? owned : max_burst_rows;
}

struct CombineMteAiv0Layout {
    uint32_t push_base = 0;
    uint32_t push_stages = 0;
    uint32_t meta_addr = 0;
    uint32_t meta_blocks = 0;
    uint32_t offsets_addr = 0;
    bool overlap_reduce = false;
};

// Compute disjoint UB layout for AIV0 Combine push:
// When can_overlap_reduce is true and [overlap_end_addr .. ub_bytes) fits >= min_push_stages + meta + offsets,
// place all AIV0 Combine buffers above overlap_end_addr so AIV0 enters combine_reduce without waiting for kCommDone.
__aicore__ constexpr CombineMteAiv0Layout combine_mte_aiv0_layout(
    uint32_t ub_bytes, uint32_t row_bytes, uint32_t block_meta_bytes, uint32_t offsets_bytes,
    uint32_t overlap_end_addr, bool can_overlap_reduce, uint32_t min_push_stages, uint32_t max_push_stages) {
    const uint32_t aligned_offsets = aligned(offsets_bytes, kDataBlockBytes);
    const uint32_t aligned_block_meta = aligned(block_meta_bytes, kDataBlockBytes);
    const uint32_t offsets_addr = ub_bytes - aligned_offsets;
    const uint32_t max_meta_bytes = kCombineMteReadyBatchMaxBlocks * aligned_block_meta;

    if (can_overlap_reduce and overlap_end_addr < offsets_addr) {
        const uint32_t hi_base = aligned(overlap_end_addr, kDataBlockBytes);
        if (hi_base + max_meta_bytes + min_push_stages * row_bytes <= offsets_addr) {
            const uint32_t meta_addr = offsets_addr - max_meta_bytes;
            const uint32_t avail = meta_addr - hi_base;
            const uint32_t stages = avail / row_bytes;
            return {
                hi_base,
                stages < max_push_stages ? stages : max_push_stages,
                meta_addr,
                kCombineMteReadyBatchMaxBlocks,
                offsets_addr,
                true,
            };
        }
        // Fallback inside high UB with 1-block metadata buffer if tighter hidden size
        if (hi_base + aligned_block_meta + min_push_stages * row_bytes <= offsets_addr) {
            const uint32_t meta_addr = offsets_addr - aligned_block_meta;
            const uint32_t avail = meta_addr - hi_base;
            const uint32_t stages = avail / row_bytes;
            return {
                hi_base,
                stages < max_push_stages ? stages : max_push_stages,
                meta_addr,
                1u,
                offsets_addr,
                true,
            };
        }
    }

    // Full-UB fallback (drains kCommDone before entering combine_reduce)
    const uint32_t meta_blocks = (max_meta_bytes + min_push_stages * row_bytes <= offsets_addr)
        ? kCombineMteReadyBatchMaxBlocks : 1u;
    const uint32_t meta_addr = offsets_addr - meta_blocks * aligned_block_meta;
    const uint32_t stages = (row_bytes > 0 and meta_addr > 0) ? (meta_addr / row_bytes) : 0u;
    return {
        0u,
        stages < max_push_stages ? stages : max_push_stages,
        meta_addr,
        meta_blocks,
        offsets_addr,
        false,
    };
}

} // namespace deep_gemm::mega_moe::comm
