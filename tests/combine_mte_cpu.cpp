#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

#include <deep_gemm/comm/combine_mte.hpp>

using namespace deep_gemm;
using namespace deep_gemm::mega_moe::comm;

static void test_perm_bijection() {
    for (uint32_t count = 1; count <= 32; ++count) {
        const uint32_t stride = combine_mte_perm_stride(count);
        assert(combine_mte_gcd(stride, count) == 1);
        for (uint32_t rank = 0; rank < 64; ++rank) {
            for (uint32_t blk = 0; blk < 6; ++blk) {
                std::vector<uint8_t> seen(count, 0);
                uint32_t idx = combine_mte_perm_start(rank, blk, count);
                assert(idx < count);
                for (uint32_t step = 0; step < count; ++step) {
                    assert(seen[idx] == 0);
                    seen[idx] = 1;
                    idx += stride;
                    if (idx >= count)
                        idx -= count;
                }
                for (uint32_t i = 0; i < count; ++i)
                    assert(seen[i] == 1);
            }
        }
    }
}

static void test_ready_block_batch_bijection() {
    for (uint32_t count = 1; count <= kCombineMteReadyBatchMaxBlocks; ++count) {
        for (uint32_t rank = 0; rank < 64; ++rank) {
            std::vector<uint8_t> seen(count, 0);
            for (uint32_t step = 0; step < count; ++step) {
                const uint32_t rel = combine_mte_ready_block_offset(rank, count, step);
                assert(rel < count);
                assert(seen[rel] == 0);
                seen[rel] = 1;
            }
            for (uint32_t i = 0; i < count; ++i)
                assert(seen[i] == 1);
            assert(combine_mte_ready_block_offset(rank, count, 0) == rank % count);
        }
    }
}

static void test_64aiv_bijection_and_balance() {
    const uint32_t valid_ms[] = {1, 7, 17, 31, 32, 33, 63, 64, 65, 127, 128, 200, 255, 256};
    for (uint32_t valid_m : valid_ms) {
        for (uint32_t blk = 0; blk < 16; ++blk) {
            std::vector<uint8_t> seen(valid_m, 0);
            for (uint32_t core = 0; core < kNumAICores; ++core) {
                for (uint32_t sub = 0; sub < 2; ++sub) {
                    const uint32_t first = combine_mte_64aiv_first_row(core, sub, blk);
                    assert(first < kNumAIVs);
                    assert(first % kNumAICores == core);
                    const uint32_t rows = combine_mte_burst_rows(first, valid_m, kNumAIVs, 256 / kNumAIVs);
                    const uint32_t stride = combine_mte_perm_stride(rows);
                    uint32_t perm = combine_mte_perm_start(core + sub, blk, rows);
                    for (uint32_t k = 0; k < rows; ++k) {
                        const uint32_t r = first + perm * kNumAIVs;
                        assert(r < valid_m);
                        assert(r % kNumAICores == core);
                        assert(seen[r] == 0);
                        seen[r] = 1;
                        perm += stride;
                        if (perm >= rows)
                            perm -= rows;
                    }
                }
            }
            for (uint32_t r = 0; r < valid_m; ++r)
                assert(seen[r] == 1);
        }
    }

    // Verify exact uniform 64-AIV balance for EP64 balanced shapes (6 experts/rank -> 6 M-blocks)
    const uint32_t batch_sizes[] = {32, 64, 128, 256};
    for (uint32_t bs : batch_sizes) {
        uint32_t counts[kNumAIVs]{};
        for (uint32_t blk = 0; blk < 6; ++blk) {
            for (uint32_t core = 0; core < kNumAICores; ++core) {
                for (uint32_t sub = 0; sub < 2; ++sub) {
                    const uint32_t first = combine_mte_64aiv_first_row(core, sub, blk);
                    const uint32_t rows = combine_mte_burst_rows(first, bs, kNumAIVs, 256 / kNumAIVs);
                    counts[2 * core + sub] += rows;
                }
            }
        }
        const uint32_t expected_per_aiv = (bs * 6) / kNumAIVs;
        for (uint32_t aiv = 0; aiv < kNumAIVs; ++aiv)
            assert(counts[aiv] == expected_per_aiv);
    }
}

static void test_ub_sizing_h5120() {
    // AIV1 UB for H=5120, BF16, num_ranks=64, BLOCK_M=256, kNumAICores=32
    constexpr uint32_t kAccum = 2 * 128 * 256 * 2;
    constexpr uint32_t kRouteW = 128 * 4;
    constexpr uint32_t kOutSF = 2 * 2 * 128 * 2;
    constexpr uint32_t kPullTok = 3 * 5120;
    constexpr uint32_t kPullSF = 3 * aligned((5120 / 64) * 2u, 32u);
    constexpr uint32_t kOffsets = aligned(kAccum + kRouteW + kOutSF + kPullTok + kPullSF, 32u);
    constexpr uint32_t kProgressDelta = aligned(kOffsets + 64 * 8u, 32u);
    constexpr uint32_t kPushBase = kProgressDelta + 32u;
    constexpr uint32_t kRowBytes = 5120 * 2u;
    constexpr uint32_t kAvail = UBSizeBytes - kPushBase;
    constexpr uint32_t kMaxOwned = 256 / kNumAICores;

    constexpr uint32_t kCacheBlocks = combine_mte_meta_cache_blocks(kAvail, kRowBytes, 3, kMaxOwned);
    static_assert(kCacheBlocks == kCombineMetaCacheMaxBlocks);
    constexpr uint32_t kCacheBytes = aligned(kCacheBlocks * kMaxOwned * 4u, kDataBlockBytes);
    static_assert(kCacheBytes == 2048u);
    constexpr uint32_t kStages = combine_mte_push_stages(kAvail, kRowBytes, kCacheBytes, 32);
    static_assert(kStages == 10u);
    static_assert(kPushBase + kStages * kRowBytes + kCacheBytes <= UBSizeBytes);

    // Low-UB sentinel reduce overlap budget on AIV1: 4 KiB header + 2 * 70 KiB = 144 KiB <= ub_progress_delta.addr
    constexpr uint32_t kSentinelBase = 512 + 16 * (aligned(6 * 4u, 32u) + 6 * 32u);
    static_assert(kSentinelBase == 4096u);
    constexpr uint32_t kTwoReduceStages = 2 * 7 * kRowBytes;
    static_assert(kSentinelBase + kTwoReduceStages <= kProgressDelta);

    // AIV0 UB layout for H=5120, BF16, num_ranks=64 (overlap enabled)
    constexpr uint32_t kAiv0OverlapEnd = aligned(kSentinelBase + kTwoReduceStages, kDataBlockBytes);
    static_assert(kAiv0OverlapEnd == 147456u);
    constexpr auto kAiv0 = combine_mte_aiv0_layout(
        UBSizeBytes, kRowBytes, 256 * 4u, 64 * 8u, kAiv0OverlapEnd, true, 3, 32);
    static_assert(kAiv0.overlap_reduce);
    static_assert(kAiv0.push_base == kAiv0OverlapEnd);
    static_assert(kAiv0.meta_blocks == kCombineMteReadyBatchMaxBlocks);
    static_assert(kAiv0.push_stages == 10u);
    static_assert(kAiv0.push_base + kAiv0.push_stages * kRowBytes <= kAiv0.meta_addr);
    static_assert(kAiv0.meta_addr + kAiv0.meta_blocks * 1024u <= kAiv0.offsets_addr);
    static_assert(kAiv0.offsets_addr + 512u <= UBSizeBytes);

    // AIV0 non-overlap layout (e.g. RMSNorm or timer=1)
    constexpr auto kAiv0Full = combine_mte_aiv0_layout(
        UBSizeBytes, kRowBytes, 256 * 4u, 64 * 8u, UBSizeBytes, false, 3, 32);
    static_assert(!kAiv0Full.overlap_reduce);
    static_assert(kAiv0Full.push_base == 0u);
    static_assert(kAiv0Full.meta_blocks == kCombineMteReadyBatchMaxBlocks);
    static_assert(kAiv0Full.push_stages == 24u);
    static_assert(kAiv0Full.push_base + kAiv0Full.push_stages * kRowBytes <= kAiv0Full.meta_addr);

    // H=7168, BF16: fits full 8-block metadata + 3 push stages above 2 reduce stages
    constexpr uint32_t kH7168Row = 7168 * 2u;
    constexpr uint32_t kH7168OverlapEnd = aligned(kSentinelBase + 2 * 7 * kH7168Row, kDataBlockBytes);
    constexpr auto kAiv0H7168 = combine_mte_aiv0_layout(
        UBSizeBytes, kH7168Row, 256 * 4u, 64 * 8u, kH7168OverlapEnd, true, 3, 32);
    static_assert(kAiv0H7168.overlap_reduce);
    static_assert(kAiv0H7168.push_base == kH7168OverlapEnd);
    static_assert(kAiv0H7168.meta_blocks == kCombineMteReadyBatchMaxBlocks);
    static_assert(kAiv0H7168.push_stages == 3u);
    static_assert(kAiv0H7168.push_base + kAiv0H7168.push_stages * kH7168Row <= kAiv0H7168.meta_addr);

    // Mid-tight UB: 8-block meta doesn't fit with 3 stages, falls back to 1-block meta while preserving overlap
    constexpr auto kAiv0Meta1 = combine_mte_aiv0_layout(
        UBSizeBytes, kH7168Row, 256 * 4u, 64 * 8u, 212000u, true, 3, 32);
    static_assert(kAiv0Meta1.overlap_reduce);
    static_assert(kAiv0Meta1.meta_blocks == 1u);
    static_assert(kAiv0Meta1.push_stages == 3u);
    static_assert(kAiv0Meta1.push_base + kAiv0Meta1.push_stages * kH7168Row <= kAiv0Meta1.meta_addr);

    // Very tight UB (H=8192, BF16): overlap doesn't fit >= 3 push stages -> falls back to full UB
    constexpr uint32_t kH8192Row = 8192 * 2u;
    constexpr uint32_t kH8192OverlapEnd = aligned(kSentinelBase + 2 * 7 * kH8192Row, kDataBlockBytes);
    constexpr auto kAiv0H8192 = combine_mte_aiv0_layout(
        UBSizeBytes, kH8192Row, 256 * 4u, 64 * 8u, kH8192OverlapEnd, true, 3, 32);
    static_assert(!kAiv0H8192.overlap_reduce);
    static_assert(kAiv0H8192.push_base == 0u);
    static_assert(kAiv0H8192.push_stages >= 3u);
    static_assert(kAiv0H8192.push_base + kAiv0H8192.push_stages * kH8192Row <= kAiv0H8192.meta_addr);

    // Tight AIV1 UB fallback still keeps >= 3 push stages
    static_assert(combine_mte_meta_cache_blocks(3 * kRowBytes + 512, kRowBytes, 3, kMaxOwned) == kCombineMetaCacheFallbackBlocks);
    static_assert(combine_mte_meta_cache_blocks(3 * kRowBytes, kRowBytes, 3, kMaxOwned) == 0u);
}

static void test_burst_rows() {
    assert(combine_mte_burst_rows(0, 32, 32, 10) == 1);
    assert(combine_mte_burst_rows(31, 32, 32, 10) == 1);
    assert(combine_mte_burst_rows(32, 32, 32, 10) == 0);
    assert(combine_mte_burst_rows(0, 128, 32, 10) == 4);
    assert(combine_mte_burst_rows(0, 256, 32, 10) == 8);
    assert(combine_mte_burst_rows(0, 256, 32, 3) == 3);
    assert(combine_mte_burst_rows(0, 256, 64, 4) == 4);
    assert(combine_mte_burst_rows(32, 64, 64, 4) == 1);
    assert(combine_mte_burst_rows(32, 32, 64, 4) == 0);
}

int main() {
    test_perm_bijection();
    test_ready_block_batch_bijection();
    test_64aiv_bijection_and_balance();
    test_ub_sizing_h5120();
    test_burst_rows();
    std::printf("combine_mte_cpu: PASS\n");
    return 0;
}
