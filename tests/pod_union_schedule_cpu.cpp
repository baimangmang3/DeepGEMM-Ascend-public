#include <deep_gemm/scheduler/mega_moe.hpp>
#include <deep_gemm/dispatch_pair.hpp>
#include <deep_gemm/comm/combine_qp_layout.hpp>

#include <algorithm>
#include <array>
#include <numeric>
#include <cassert>
#include <vector>

namespace layout = deep_gemm::mega_moe::layout;
namespace sched = deep_gemm::mega_moe::sched;
using deep_gemm::kNumAICores;

constexpr layout::Config kConfig{64, 384, 1, 2304, 6, 5120, 2304, layout::PodUnionSync::kV3};
constexpr layout::Config kV2Config{64, 384, 1, 2304, 6, 5120, 2304, layout::PodUnionSync::kV2};
constexpr layout::Workspace kWorkspace{kConfig};
constexpr layout::Workspace kV2Workspace{kV2Config};
constexpr layout::Workspace kV4Workspace{{64, 384, 1, 2304, 6, 5120, 2304, layout::PodUnionSync::kV4}};
constexpr layout::Workspace kV5Workspace{{64, 384, 1, 2304, 6, 5120, 2304, layout::PodUnionSync::kV5}};
static_assert(kV5Workspace.progress.blocks.offset == kV4Workspace.progress.blocks.offset);
constexpr layout::Workspace kDefaultWorkspace{{64, 384, 1, 2304, 6, 5120, 2304}};
// The target and speculative draft share one registered allocation in EP64 decode.
template <bool NativeA4>
constexpr bool check_shared_combine_layout() {
    constexpr layout::Workspace target{{64, 384, 1, 1024, 6, 5120, 2304, layout::PodUnionSync::kOff, NativeA4}};
    constexpr layout::Workspace draft{{64, 128, 1, 1024, 3, 5120, 2304, layout::PodUnionSync::kOff, NativeA4},
                                      target.num_max_progress_blocks, target.combine_geometry};
    constexpr auto combine_end = target.combine_input.offset + 2 * target.combine_bank_elems * sizeof(uint16_t);
    static_assert(draft.combine_input.offset == target.combine_input.offset);
    static_assert(draft.combine_bank_elems == target.combine_bank_elems);
    static_assert(draft.input.acts.data.offset >= combine_end && draft.shared_output.offset >= combine_end);
    static_assert(target.input.acts.data.offset >= combine_end && target.shared_output.offset >= combine_end);
    static_assert(draft.x_A4.offset >= combine_end && draft.x_A4_sf.offset >= combine_end);
    static_assert(target.x_A4.offset >= combine_end && target.x_A4_sf.offset >= combine_end);
    return draft.num_aligned_bytes <= target.num_aligned_bytes;
}
static_assert(check_shared_combine_layout<false>());
static_assert(check_shared_combine_layout<true>());

constexpr layout::Workspace kEP32Workspace{
    {32, 192, 1, 2304, 6, 5120, 2304, layout::PodUnionSync::kV3}};
static_assert(kV2Workspace.num_max_progress_blocks == kWorkspace.num_max_progress_blocks);
static_assert(kV2Workspace.pod_phase0_blocks.offset == kWorkspace.pod_phase0_blocks.offset);
static_assert(kV2Workspace.progress.blocks.offset == kV2Workspace.pod_phase0_drained.offset);
static_assert(kWorkspace.progress.blocks.offset == kWorkspace.pod_phase0_drained.offset + deep_gemm::kL2SectorBytes);
constexpr uint32_t kLocalExperts = kConfig.num_experts / kConfig.num_ranks;

template <const auto& kTestWorkspace>
static void test_source_groups(uint32_t rank, bool empty_own_group) {
    constexpr auto& config = kTestWorkspace.config;
    constexpr uint32_t kGroupRanks = config.get_pod_union_group_ranks();
    // The cursor needs only the source prefix region, not the full payload allocation.
    std::vector<uint8_t> gm(kTestWorkspace.expert_src_m_stride.offset);
    std::array<std::array<uint32_t, kLocalExperts>, 2> rows{{
        {0, 259, 0, 9, 768, 0}, {17, 0, 257, 12, 0, 8}
    }};
    const uint32_t own_group = rank / kGroupRanks;
    if (empty_own_group)
        rows[own_group].fill(0);
    for (uint32_t expert = 0; expert < kLocalExperts; ++expert) {
        auto* prefix = kTestWorkspace.expert_src_m_end.get_ptr(gm.data(), expert * config.src_m_end_gm_stride);
        for (uint32_t source = 0; source < config.num_ranks; ++source) {
            const uint32_t group = source / kGroupRanks;
            prefix[source] = group == 0 ? rows[0][expert] : rows[0][expert] + rows[1][expert];
        }
    }

    sched::ExpertCursor<kTestWorkspace, true> cursor{.rank_idx = rank};
    uint32_t block = 0;
    for (uint32_t phase = 0; phase < 2; ++phase) {
        const uint32_t group = own_group ^ phase;
        for (uint32_t expert = 0; expert < kLocalExperts; ++expert) {
            uint32_t seen_rows = 0;
            for (uint32_t i = 0; i < kConfig.get_routed_m_blocks<true>(rows[group][expert]); ++i) {
                uint32_t begin;
                const uint32_t n = cursor.advance_to(gm.data(), block++, &begin);
                assert(cursor.local_expert_idx == expert);
                assert(cursor.expert_visit == phase * kLocalExperts + expert);
                assert(cursor.first_src_rank == group * kGroupRanks);
                assert(cursor.src_m_begin == (group == 0 ? 0 : rows[0][expert]));
                assert(begin == seen_rows && n > 0 && n <= layout::BLOCK_M);
                seen_rows += n;
            }
            assert(seen_rows == rows[group][expert]);
        }
    }
}

template <const auto& kTestWorkspace = kWorkspace>
static void test_task_order(uint32_t phase0, uint32_t total, uint8_t* buffer = nullptr) {
    constexpr uint32_t kSharedTokens = 1024;
    constexpr uint32_t kSharedBlocks = kSharedTokens / layout::BLOCK_M;
    const std::array<uint32_t, 4> widths{
        kConfig.get_num_linear1_n_blocks(), kConfig.get_num_linear2_n_blocks(),
        kConfig.get_num_shared_linear1_n_blocks(), kConfig.get_num_linear2_n_blocks()};
    std::array<std::vector<int>, 4> seen;
    for (size_t i = 0; i < seen.size(); ++i)
        seen[i].resize(widths[i] * (i < 2 ? total : kSharedBlocks));

    for (uint32_t core = 0; core < kNumAICores; ++core) {
        sched::LinearTaskState state;
        bool saw_phase1 = false;
        bool saw_shared_l2 = false;
        while (true) {
            sched::BlockPhase phase;
            const uint32_t task = sched::take_linear_task<kTestWorkspace, true>(kSharedTokens, total, state, core, phase, true, phase0, buffer);
            if (phase == sched::BlockPhase::kDone)
                break;
            assert(phase != sched::BlockPhase::kNone);
            const uint32_t i = static_cast<uint32_t>(phase) - 1;
            assert(task < seen[i].size());
            ++seen[i][task];
            if (i < 2) {
                assert(!saw_shared_l2);
                const uint32_t block = task / widths[i];
                assert(!saw_phase1 || block >= phase0);
                saw_phase1 |= block >= phase0;
            } else if (phase == sched::BlockPhase::kSharedLinear2) {
                saw_shared_l2 = true;
            }
        }
    }
    for (const auto& tasks : seen)
        for (int count : tasks)
            assert(count == 1);
}

static void test_completion_windows() {
    const uint32_t ring = kConfig.get_num_ring_blocks();
    assert(ring == 48);
    for (const uint32_t phase0 : {0u, 7u, 27u, 49u, 66u, 96u}) {
        constexpr uint32_t total = 96;
        for (uint32_t block = 0; block < total; ++block) {
            const uint32_t end = kConfig.get_combine_window_end<true>(block, total, phase0);
            assert(block < end && end <= total);
            assert(block >= phase0 || end <= phase0);
            assert(end - block <= layout::kNumCompletionMBlocks);
            assert(kConfig.get_combine_window_end<true>(end - 1, total, phase0) == end);
            if (block + ring < total)
                assert(end <= block + ring);
        }
    }
    assert(kConfig.get_combine_window_end<true>(26, 54, 27) == 27);
    assert(kConfig.get_combine_window_end<true>(27, 54, 27) == 32);
}

static void test_v4_original_block_sizes(uint32_t bs, bool skew, uint32_t rank) {
    const auto size = [](const auto& workspace) { return workspace.expert_src_m_stride.offset; };
    std::vector<uint8_t> gm(size(kV4Workspace)), baseline(size(kDefaultWorkspace));
    std::vector<uint32_t> expected;
    for (uint32_t expert = 0; expert < kLocalExperts; ++expert) {
        const uint32_t total = skew ? (expert * 331u + 119u) % 1400u : bs;
        const uint32_t own_rows = skew ? (expert * 239u + 11u) % (total + 1u) : total / 2;
        for (uint32_t source = 0; source < 64; ++source) {
            const uint32_t prefix = source < 32 ? (rank < 32 ? own_rows : total - own_rows) : total;
            *kV4Workspace.expert_src_m_end.get_ptr(gm.data(), expert * kConfig.src_m_end_gm_stride + source) = prefix;
            *kDefaultWorkspace.expert_src_m_end.get_ptr(baseline.data(), expert * kConfig.src_m_end_gm_stride + source) = prefix;
        }
        const uint32_t blocks = kConfig.get_routed_m_blocks<true>(total);
        for (uint32_t block = 0; block < blocks; ++block) {
            const uint32_t first = expert & 1;
            const uint32_t begin = layout::get_expert_block_rows(total, blocks, block).begin;
            const uint32_t end = layout::get_expert_block_rows(total, blocks, block).end;
            if (not skew)
                expected.push_back(bs < 512 ? layout::kPodUnionMixed : first ^ (block >= blocks / 2));
            else
                expected.push_back(layout::get_pod_union_traffic({begin, end}, first ? total - own_rows : own_rows, first));
        }
    }

    sched::ExpertCursor<kV4Workspace, true> v4{.rank_idx = rank};
    sched::ExpertCursor<kDefaultWorkspace, true> original{.rank_idx = rank};
    for (uint32_t block = 0; block < expected.size(); ++block) {
        uint32_t start, original_start;
        const uint32_t n = v4.advance_to(gm.data(), block, &start);
        assert(n == original.advance_to(baseline.data(), block, &original_start));
        assert(start == original_start && v4.local_expert_idx == original.local_expert_idx);
        const auto own = sched::get_pod_v4_rows(gm.data(), v4, start, n, 0);
        const auto cross = sched::get_pod_v4_rows(gm.data(), v4, start, n, 1);
        assert(own.end - own.begin + cross.end - cross.begin == n);
        assert(std::min(own.end, cross.end) <= std::max(own.begin, cross.begin));
        assert(own.first_src_rank == (rank / 32) * 32 && cross.first_src_rank == (own.first_src_rank ^ 32));
        const auto& low = rank < 32 ? own : cross;
        const auto& high = rank < 32 ? cross : own;
        assert(low.dst_begin(n) == 0);
        assert(high.begin == high.end || high.dst_begin(n) == low.end - low.begin);
        assert(expected[block] == (own.end == own.begin ? 1u : (cross.end == cross.begin ? 0u : layout::kPodUnionMixed)));
    }

    uint32_t end = 0;
    while (end < expected.size()) {
        const uint32_t begin = end++, traffic = expected[begin];
        while (end < expected.size() && expected[end] == traffic &&
               (traffic != layout::kPodUnionMixed || end - begin < layout::kNumCompletionMBlocks))
            ++end;
        for (uint32_t block = begin; block < end; ++block)
            *kV4Workspace.pod_v4_segments.get_ptr(gm.data(), block) = (traffic << 24) | end;
        for (uint32_t block = begin; block < end; ++block) {
            const uint32_t window_end = sched::combine_window_end<kV4Workspace, true>(
                gm.data(), block, expected.size(), 0);
            assert(window_end > block && window_end <= end);
            assert((sched::combine_window_end<kV4Workspace, true>(
                gm.data(), window_end - 1, expected.size(), 0) == window_end));
        }
    }
    test_task_order<kV4Workspace>(0, expected.size(), gm.data());
}

static void test_v5_lag() {
    constexpr uint32_t split = 12, total = 24;
    std::vector<uint8_t> gm(kV5Workspace.expert_src_m_stride.offset);
    *kV5Workspace.pod_v4_schedule_ready.get_ptr(gm.data()) = layout::kPodLagSchedule;
    for (uint32_t expert = 0; expert < kLocalExperts; ++expert) {
        auto* prefix = kV5Workspace.expert_src_m_end.get_ptr(gm.data(), expert * kConfig.src_m_end_gm_stride);
        for (uint32_t src = 0; src < kConfig.num_ranks; ++src)
            prefix[src] = (src + 1) * 16;
    }
    for (uint32_t block = 0; block < total; ++block)
        *kV5Workspace.pod_v4_segments.get_ptr(gm.data(), block) = block < split ? split : (1u << 24) | total;

    for (uint32_t rank : {0u, 32u}) {
        sched::ExpertCursor<kV5Workspace, true> cursor{.rank_idx = rank};
        for (uint32_t block = 0; block < total; ++block) {
            assert(cursor.advance_to(gm.data(), block) == layout::BLOCK_M);
            assert(cursor.local_expert_idx == block / 2 % kLocalExperts);
            assert(cursor.first_src_rank == ((rank / 32) ^ (block / split)) * 32);
        }
    }
    test_task_order<kV5Workspace>(split, total, gm.data());

    using layout::PodLagPhase;
    const std::array<std::array<uint32_t, 2>, 4> expected{{{split, split}, {total, 0}, {total, split}, {total, total}}};
    for (uint32_t phase = 0; phase < expected.size(); ++phase) {
        const auto limits = layout::get_pod_lag_limits(static_cast<PodLagPhase>(phase), split, total);
        assert(limits.pull == expected[phase][0] && limits.push == expected[phase][1]);
    }
}

// Reference: collect exactly the old per-core pull sequence and sort only
// that block's source rows. The compact destination must be its sorted index.
static void check_dispatch_rows(uint32_t count, uint32_t stride, uint32_t first,
                                uint32_t rows, uint32_t base = 0) {
    deep_gemm::mega_moe::DispatchDestination dst;
    dst.init(base, rows, first, count, stride);
    std::vector<uint32_t> expected, actual(rows, UINT32_MAX);
    for (uint32_t core = 0; core < kNumAICores; ++core) {
        uint32_t src = static_cast<uint64_t>(first + core) * stride % count;
        const uint32_t step = kNumAICores * stride % count;
        for (uint32_t i = core; i < rows; i += kNumAICores) {
            expected.push_back(src);
            const uint32_t out = dst.row(src, count, stride);
            assert(out >= base && out < base + rows && actual[out - base] == UINT32_MAX);
            actual[out - base] = src;
            src = (src + step) % count;
        }
    }
    std::sort(expected.begin(), expected.end());
    assert(actual == expected);
}

static void test_dispatch_rows() {
    for (uint32_t count : {1u, 32u, 64u, 128u, 255u, 256u, 257u, 511u, 512u, 777u, 1024u, 4095u}) {
        const uint32_t blocks = kConfig.get_routed_m_blocks<true>(count);
        for (uint32_t peers : {1u, 3u, 8u, 17u, 32u, 64u}) {
            uint32_t stride = peers == 1 ? 1 : (count + peers - 1) / peers;
            while (std::gcd(stride, count) != 1) ++stride;
            for (uint32_t block = 0; block < blocks; ++block) {
                const auto rows = layout::get_expert_block_rows(count, blocks, block);
                check_dispatch_rows(count, stride, rows.begin, rows.end - rows.begin);
            }
        }
    }
    // Mixed POD passes may occupy either end of a block.
    for (uint32_t rows = 1; rows <= layout::BLOCK_M; ++rows) {
        check_dispatch_rows(1031, 33, 275, rows, layout::BLOCK_M - rows);
        check_dispatch_rows(1031, 33, 1031 - rows, rows);
    }
    check_dispatch_rows(layout::kCountValueMask, 8388608, layout::kCountValueMask - 256, 256);
}

// Check the sender against slots produced by the actual dispatch mapping.
template <uint32_t width>
static void check_return_batches(uint32_t base, const std::vector<uint32_t>& ranks,
                                 const std::vector<uint32_t>& slots, const std::vector<uint32_t>& packets) {
    using namespace deep_gemm::urma;
    const uint32_t end = base + ranks.size();
    std::vector<uint32_t> visits(ranks.size());
    uint32_t expected = 0, writes = 0;
    for (uint32_t i = 0, j; i < ranks.size(); i = j) {
        j = i + 1;
        while (j < ranks.size() && ranks[j] == ranks[i]) ++j;
        expected += (j - i + width - 1) / width;
        for (uint32_t k = i; k < j; ++k)
            assert(packets[k] == ((k-i) % width == 0 ? std::min(width, j-k) : 0u));
    }
    for (uint32_t core = 0; core < kNumAICores; ++core) {
        for (uint32_t row = first_push_row<width>(base, core); row < end;) {
            assert((row / width) % kNumAICores == core);
            const uint32_t i = row - base, n = packets[i];
            if (n) ++writes;
            for (uint32_t k = 0; k < n; ++k) {
                assert(row + k < end && ranks[i] == ranks[i+k] && slots[i+k] == slots[i] + k);
                assert(++visits[i+k] == 1);
            }
            row = next_push_row<width>(row, n ? n : 1u);
        }
    }
    assert(writes == expected && std::count(visits.begin(), visits.end(), 1u) == ranks.size());
    std::fill(visits.begin(), visits.end(), 0);
    for (uint32_t core = 0; core < kNumAICores; ++core)
        for (uint32_t row = first_push_row<width>(base, core); row < end; row = next_push_row<width>(row, 1))
            assert(++visits[row-base] == 1);
    assert(std::count(visits.begin(), visits.end(), 1u) == ranks.size());
}

// The reference counts peer visits by enumeration, without floor sums.
// Reverse metadata needs the same producer block for every (peer, slot).
template <uint32_t width = layout::kReturnBatch>
static void check_global_slots(std::vector<uint32_t> sizes, uint32_t split = 0) {
    using namespace deep_gemm::mega_moe;
    auto ends = sizes;
    std::partial_sum(sizes.begin(), sizes.end(), ends.begin());
    const uint32_t count = ends.back();
    const uint32_t peers = std::count_if(sizes.begin(), sizes.end(), [](auto n) { return n != 0; });
    uint32_t stride = peers == 1 ? 1 : (count + peers - 1) / peers;
    while (std::gcd(stride, count) != 1) ++stride;
    std::vector<uint32_t> seen(sizes.size()), visits(sizes.size()), producer(count, UINT32_MAX);
    const auto blocks = kDefaultWorkspace.config.get_routed_m_blocks<true>(count);
    for (uint32_t b = 0; b < blocks; ++b) {
        auto range = layout::get_expert_block_rows(count, blocks, b);
        if (split) range = b == 0 ? layout::ExpertBlockRows{0, split} : layout::ExpertBlockRows{split, count};
        const uint32_t rows = range.end - range.begin;
        const uint32_t base = split && b == 0 ? layout::BLOCK_M - rows : 0;
        DispatchDestination map;
        map.init(base, rows, range.begin, count, stride);
        std::vector<uint32_t> ranks(rows, UINT32_MAX), slots(rows), packets(rows);
        for (uint32_t m = range.begin; m < range.end; ++m) {
            const uint32_t src = static_cast<uint64_t>(m) * stride % count;
            const uint32_t rank = std::upper_bound(ends.begin(), ends.end(), src) - ends.begin();
            const uint32_t begin = ends[rank] - sizes[rank];
            const uint32_t dst = map.row(src, count, stride);
            assert(dst >= base && dst < base + rows && ranks[dst - base] == UINT32_MAX);
            ranks[dst - base] = rank;
            uint32_t first_dst;
            slots[dst - base] = map.slot(dst, begin, ends[rank], count, stride, &first_dst);
            const auto peer_end = map.row(ends[rank], count, stride);
            assert(first_dst <= dst && dst < peer_end && peer_end <= base + rows);
            assert(first_dst == map.row(begin, count, stride));
            packets[dst - base] = layout::return_batch_rows<width>(dst - first_dst, peer_end - dst);
            const uint32_t rev = dispatch_peer_prefix(m, count, stride, begin, ends[rank]);
            assert(rev == visits[rank]++);
            producer[begin + rev] = b;
            if (m >= range.begin + kNumAICores) {
                const uint32_t prev = static_cast<uint64_t>(m - kNumAICores) * stride % count;
                if (prev >= begin && prev < ends[rank]) {
                    const auto prev_dst = map.row(prev, count, stride);
                    assert(slots[prev_dst - base] + dst - prev_dst == slots[dst - base]);
                }
            }
        }
        assert(std::is_sorted(ranks.begin(), ranks.end()));
        check_return_batches<width>(base, ranks, slots, packets);
        // Replay the independent expert-0 weight cursor from the EP64 slot table.
        // The reference above uses source prefixes and visits rows in a different order.
        if (sizes.size() == layout::kPacketRanks && !split) {
            DispatchDestination pending;
            pending.init(0, rows, range.begin, count, stride);
            std::vector<bool> written(rows);
            for (uint32_t core = 0; core < kNumAICores; ++core) {
                uint32_t src = uint64_t{range.begin + core} * stride % count;
                for (uint32_t m = core; m < rows; m += kNumAICores) {
                    const uint32_t rank = std::upper_bound(ends.begin(), ends.end(), src) - ends.begin();
                    const uint32_t ordinal = src - (ends[rank] - sizes[rank]);
                    const layout::SourceSlot entry{layout::source_slot_word<true>(rank, ordinal, sizes[rank])};
                    const uint32_t begin = src - entry.ordinal();
                    const uint32_t dst = pending.row(src, count, stride);
                    const uint32_t slot = pending.slot(dst, begin, begin + entry.count(), count, stride);
                    assert(!written.at(dst) && ranks.at(dst) == entry.rank() && slots.at(dst) == slot);
                    written[dst] = true;
                    src = (src + kNumAICores * stride) % count;
                }
            }
            assert(std::count(written.begin(), written.end(), true) == rows);
        }
        for (uint32_t i = 0; i < rows; ++i) {
            const auto r = ranks[i];
            assert(slots[i] == seen[r]++ && slots[i] < sizes[r]);
            assert(producer[ends[r] - sizes[r] + slots[i]] == b);
        }
    }
    assert(seen == sizes && visits == sizes);
}

static void test_global_slots() {
    constexpr auto packed = layout::pack_return_route(4095, 4096 * 32 - 1);
    static_assert(layout::return_token(packed) == 4095);
    static_assert((packed & layout::kCompactRoute) != 0);
    static_assert(((packed >> layout::kReturnTokenBits) & layout::kReturnRowMask) == layout::kReturnRowMask);
    static_assert((packed & layout::kRecordArrivalBit) == 0);
    for (uint32_t ep : {8u, 32u, 64u}) {
        for (uint32_t n : {1u, 4u, 8u, 16u, 64u, 128u})
            check_global_slots(std::vector<uint32_t>(ep, n));
    }
    std::vector<uint32_t> skew(64);
    skew[0] = 1;
    skew[31] = 257;
    skew[32] = 33;
    skew[63] = layout::kPacketMaxTokens;
    check_global_slots(skew);
    check_global_slots({0, 0, 777, 0});
    check_global_slots({0, 1, 0, 256, 0});
    check_global_slots({17, 0, 2, 700, 1, 0, 313, 29});
    for (uint32_t bs : {0u, 32u, 64u, 127u, 513u, 1024u})
        assert(layout::return_batch_width(bs) == 1);
    for (uint32_t bs : {128u, 192u, 256u, 511u, 512u})
        assert(layout::return_batch_width(bs) == 4);
    for (uint32_t split = 65; split <= 256; ++split) {
        check_global_slots({0, 17, 183, 0, 1, 120}, split);
    }
    // Large prefixes require 64-bit floor sums even though each slot fits in 24 bits.
    constexpr auto n = layout::kCountValueMask;
    assert(deep_gemm::mega_moe::dispatch_peer_prefix(n, n, 8388608, 97, n - 31) == n - 128);
}

// The inactive bank belongs to the preceding launch. A smaller BS must not
// leave stale payloads in compact rows between TopK-major capacity strides.
static void test_return_bank_reset() {
    constexpr uint32_t capacity = 1024, topk = 6;
    constexpr layout::CombineGeometry reserve{topk, capacity, 5120};
    // A small consumer honors the previous producer's high word. Other
    // views can still use the conservative low word after a pitch change.
    static_assert(reserve.retired_extent(128, 256, 5120, true, true) == (uint64_t{128 * topk} << 32 | capacity));
    static_assert(reserve.retired_extent(64, 256, 5120, false, true) == (uint64_t{256 * topk} << 32 | capacity));
    static_assert(reserve.retired_extent(0, 256, 5120, false, true) == 0);
    static_assert(reserve.retired_extent(256, capacity, 5120, true, false) == (256u | layout::kPackedReturnBank));
    static_assert(reserve.retired_tokens(128, 512, 5120, true) == capacity);
    static_assert(reserve.retired_tokens(256, capacity, 4096, true) == capacity);
    static_assert(reserve.retired_tokens(0, 512, 5120, true) == 0);
    static_assert(reserve.retired_tokens(128, capacity, 5120, true) == (128u | layout::kPackedReturnBank));
    for (uint32_t tokens : {0u, 1u, 32u, 257u, capacity}) {
        for (bool packed : {false, true}) {
            const uint32_t retired = reserve.retired_tokens(tokens, capacity, 5120, packed);
            std::vector<uint32_t> resets(capacity * topk);
            for (uint32_t slot = 0; slot < topk; ++slot)
                for (uint32_t t = 0; t < tokens; ++t)
                    ++resets.at(layout::reset_row(retired, capacity, slot, t));
            for (uint32_t i = 0; i < resets.size(); ++i)
                assert(resets[i] == (packed ? i < tokens * topk : i % capacity < tokens));
        }
    }
}

constexpr layout::Workspace kFlash{{64, 384, 1, 512, 6, 5120, 2048}};
static_assert(kFlash.config.supports_flash_wave(64) && kFlash.config.supports_flash_wave(256) &&
              kFlash.config.supports_flash_wave(512));
static_assert(!kFlash.config.supports_flash_wave(0) && !kFlash.config.supports_flash_wave(16) &&
              !kFlash.config.supports_flash_wave(32) && !kFlash.config.supports_flash_wave(128));
static_assert(!layout::Config{64, 384, 1, 512, 6, 5120, 2304}.supports_flash_wave(64));
static_assert(!layout::Config{64, 448, 1, 512, 6, 5120, 2048}.supports_flash_wave(64));
static_assert(!layout::Config{64, 384, 1, 64, 6, 5120, 2048}.supports_flash_wave(256));
static_assert(!layout::Config{64, 384, 1, 1024, 6, 5120, 2048}.supports_flash_wave(64));

static void test_flash_wave() {
    using Phase = sched::BlockPhase;
    for (uint32_t blocks : {0u, 1u, 2u, 3u, 6u, 13u}) {
        for (uint32_t tokens : {64u, 256u, 512u}) {
            for (uint32_t core = 0; core < kNumAICores; ++core) {
                sched::LinearTaskState original{}, remapped{};
                Phase p{}, q{};
                const auto lane = core % 16;
                const auto peer = lane == 2 || lane == 3 ? core + 6 :
                                  lane == 8 || lane == 9 ? core - 6 : core;
                do {
                    auto snapshot = original;
                    const auto a = sched::take_linear_task<kFlash, true, false>(tokens, blocks, original, core, p);
                    const auto b = sched::take_linear_task<kFlash, true, true>(tokens, blocks, remapped, core, q);
                    assert(p == q);
                    if (p == Phase::kLinear1 && snapshot.task_base[0] == 0 && blocks >= 2) {
                        Phase other{};
                        const auto expected = sched::take_linear_task<kFlash, true, false>(tokens, blocks, snapshot, peer, other);
                        assert(other == p && b == expected);
                    } else {
                        assert(a == b);
                    }
                } while (p != Phase::kDone);
            }
        }
    }
}

int main() {
    test_flash_wave();
    test_return_bank_reset();
    test_global_slots();
    test_dispatch_rows();
    test_v5_lag();
    for (uint32_t rank : {0u, 31u, 32u, 63u}) {
        test_source_groups<kWorkspace>(rank, false);
        test_source_groups<kWorkspace>(rank, true);
    }
    for (uint32_t rank : {0u, 15u, 16u, 31u}) {
        test_source_groups<kEP32Workspace>(rank, false);
        test_source_groups<kEP32Workspace>(rank, true);
    }
    for (const auto& [phase0, total] : {std::array{0u, 0u}, std::array{0u, 7u}, std::array{7u, 7u},
                                       std::array{1u, 2u}, std::array{12u, 24u}, std::array{27u, 54u}}) {
        test_task_order(phase0, total);
    }
    test_completion_windows();
    for (uint32_t rank : {3u, 35u}) {
        for (uint32_t bs : {32u, 256u, 512u, 1024u})
            test_v4_original_block_sizes(bs, false, rank);
        test_v4_original_block_sizes(0, true, rank);
    }
}
