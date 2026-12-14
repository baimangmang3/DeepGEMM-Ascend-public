#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/layout/mega_moe.hpp>

namespace deep_gemm::mega_moe::sched {

// kNone means no current task; kDone means the schedule is exhausted
enum class BlockPhase : uint32_t {kNone, kLinear1, kLinear2, kSharedLinear1, kSharedLinear2, kDone};

struct LinearTaskState {
    uint32_t task_base[static_cast<uint32_t>(BlockPhase::kDone) - 1]{};  // BlockPhase order: routed Linear1/2, then shared Linear1/2
    bool phase1 = false;
    uint32_t segment_begin = 0, segment_end = 0;
};

// Map logical M-blocks to nonempty local experts
template <const auto& kWorkspace, bool kLowLatency>
struct ExpertCursor {
    uint32_t pool_block_end = 0;  // Exclusive M-block end
    uint32_t rank_idx = 0;
    uint32_t expert_visit = ~uint32_t{0};  // First increment wraps to expert 0
    uint32_t local_expert_idx = 0;
    uint32_t first_src_rank = 0;
    uint32_t src_m_begin = 0;
    uint32_t num_expert_tokens = 0;
    uint32_t num_expert_m_blocks = 0;
    bool phase_major = kWorkspace.config.pod_union_phases;

    // Advance the expert cursor and balance its M fracs between M-blocks
    // Return valid rows and optionally write the expert-relative M start
    __aicore__ uint32_t advance_to(__gm__ uint8_t* buffer, uint32_t pool_block_idx, uint32_t* expert_m_begin = nullptr, bool check_metadata = false) {
        constexpr auto& kConfig = kWorkspace.config;
        constexpr uint32_t kNumLocalExperts = kConfig.num_experts / kConfig.num_ranks;
        if constexpr (kConfig.pod_union_sync == layout::PodUnionSync::kV5) {
            if (expert_visit == ~uint32_t{0})
                phase_major = asc_load_dev(kWorkspace.pod_v4_schedule_ready.get_ptr(buffer)) == layout::kPodLagSchedule;
        }
        while (pool_block_idx >= pool_block_end) {
            const uint32_t next_visit = expert_visit + 1u;
            const uint32_t next_expert = phase_major ? next_visit % kNumLocalExperts : next_visit;
            // Zero means pending when checking metadata; real M-blocks always have valid rows.
            if (check_metadata and (next_expert >= kNumLocalExperts or asc_load_dev(kWorkspace.progress.metadata_ready.get_ptr(buffer, next_expert % kNumAICores)) == 0))
                return 0;
            if (check_metadata)
                asc_sync_data_barrier(DSB_DDR);
            expert_visit = next_visit;
            local_expert_idx = next_expert;
            const auto src_m_end_ptr = kWorkspace.expert_src_m_end.get_ptr(buffer, local_expert_idx * kConfig.src_m_end_gm_stride);
            uint32_t last_src_rank = kConfig.num_ranks - 1;
            if (phase_major) {
                constexpr uint32_t kGroupRanks = kConfig.get_pod_union_group_ranks();
                const uint32_t source_group = (rank_idx / kGroupRanks) ^ (expert_visit / kNumLocalExperts);
                first_src_rank = source_group * kGroupRanks;
                last_src_rank = first_src_rank + kGroupRanks - 1;
                src_m_begin = first_src_rank ? asc_load_dev(src_m_end_ptr + first_src_rank - 1) & layout::kCountValueMask : 0;
            }
            if constexpr (kLowLatency && kConfig.compact_experts()) {
                // During early Dispatch other experts may still be publishing.
                // Only cache the descriptors after the full metadata fence.
                if (expert_m_begin != nullptr && check_metadata)
                    num_expert_tokens = asc_load_dev(src_m_end_ptr + last_src_rank) & layout::kCountValueMask;
                else
                    num_expert_tokens = kWorkspace.expert_src_m_stride.get_ptr(buffer)[local_expert_idx] >> 16;
            } else {
                num_expert_tokens = (asc_load_dev(src_m_end_ptr + last_src_rank) & layout::kCountValueMask) - src_m_begin;
            }
            num_expert_m_blocks = kConfig.template get_routed_m_blocks<kLowLatency>(num_expert_tokens);
            pool_block_end += num_expert_m_blocks;
        }
        const uint32_t expert_m_block_idx = pool_block_idx + num_expert_m_blocks - pool_block_end;
        const auto rows = layout::get_expert_block_rows(num_expert_tokens, num_expert_m_blocks, expert_m_block_idx);
        if (expert_m_begin != nullptr)
            *expert_m_begin = rows.begin;
        return rows.end - rows.begin;
    }
};

struct PodV4Rows {
    uint32_t begin, end;  // 当前 block 内的行区间
    uint32_t expert_group_begin, group_tokens;
    uint32_t first_src_rank, src_prefix;
};

template <const auto& kWorkspace, bool kLowLatency>
__aicore__ inline PodV4Rows get_pod_v4_rows(__gm__ uint8_t* buffer, const ExpertCursor<kWorkspace, kLowLatency>& expert,
                                           uint32_t block_begin, uint32_t valid_m, uint32_t group) {
    constexpr auto& config = kWorkspace.config;
    constexpr uint32_t kGroupRanks = config.get_pod_union_group_ranks();
    const uint32_t physical_group = (expert.rank_idx / kGroupRanks) ^ group;
    const auto prefix = kWorkspace.expert_src_m_end.get_ptr(buffer, expert.local_expert_idx * config.src_m_end_gm_stride);
    const uint32_t lower_group_tokens = asc_load_dev(prefix + kGroupRanks - 1);
    const uint32_t group_tokens = physical_group == 0 ? lower_group_tokens : expert.num_expert_tokens - lower_group_tokens;
    const uint32_t group_begin = group == (expert.local_expert_idx & 1) ? 0 : expert.num_expert_tokens - group_tokens;
    const uint32_t begin = block_begin > group_begin ? block_begin : group_begin;
    const uint32_t end = min(block_begin + valid_m, group_begin + group_tokens);
    return {begin < end ? begin - block_begin : 0, begin < end ? end - block_begin : 0,
            group_begin, group_tokens, physical_group * kGroupRanks, physical_group == 0 ? 0 : lower_group_tokens};
}

__aicore__ inline uint32_t get_owner_first_row(uint32_t begin, uint32_t core_idx) {
    return begin <= core_idx ? core_idx : core_idx + ceil_div(begin - core_idx, kNumAICores) * kNumAICores;
}

template <const auto& kWorkspace, bool kLowLatency>
__aicore__ inline uint32_t combine_window_end(__gm__ uint8_t* buffer, uint32_t block, uint32_t total, uint32_t phase0) {
    constexpr auto& config = kWorkspace.config;
    if constexpr (config.pod_union_fixed_m) {
        const uint32_t segment = asc_load_dev(kWorkspace.pod_v4_segments.get_ptr(buffer, block));
        const uint32_t end = segment & layout::kCountValueMask;
        return segment >> 24 == layout::kPodUnionMixed ? end : min(end, aligned(block + 1, layout::kNumCompletionMBlocks));
    } else {
        return config.template get_combine_window_end<kLowLatency>(block, total, phase0);
    }
}

// Replay the same routed task order on AIC and AIVs
// Set block_phase to kNone when routed metadata is pending, or kDone when all tasks are exhausted
template <const auto& kWorkspace, bool kLowLatency>
__aicore__ inline uint32_t take_linear_task(uint32_t num_shared_tokens, uint32_t num_routed_m_blocks,
                                            LinearTaskState& state, uint32_t core_idx,
                                            BlockPhase& block_phase, bool metadata_ready = true,
                                            uint32_t phase0_blocks = 0, __gm__ uint8_t* buffer = nullptr) {
    constexpr auto& kConfig = kWorkspace.config;
    constexpr uint32_t num_local_n_blocks[]{
        kConfig.get_num_linear1_n_blocks() / kNumLocalityDomains,
        kConfig.get_num_linear2_n_blocks() / kNumLocalityDomains,
        kConfig.get_num_shared_linear1_n_blocks() / kNumLocalityDomains,
        kConfig.get_num_linear2_n_blocks() / kNumLocalityDomains};
    const uint32_t num_shared_m_blocks = kConfig.num_shared_experts > 0 ? ceil_div(num_shared_tokens, layout::BLOCK_M) : 0;
    auto& [l1_base, l2_base, shared_l1_base, shared_l2_base] = state.task_base;
    const uint32_t domain_idx = core_idx / kNumAICoresPerDomain;
    const uint32_t local_core_idx = core_idx % kNumAICoresPerDomain;

    while (true) {
        if constexpr (kConfig.pod_union_fixed_m) {
            if (metadata_ready and state.segment_begin == state.segment_end and state.segment_begin < num_routed_m_blocks)
                state.segment_end = asc_load_dev(kWorkspace.pod_v4_segments.get_ptr(buffer, state.segment_begin)) & layout::kCountValueMask;
        }
        const uint32_t routed_begin = kConfig.pod_union_fixed_m ? state.segment_begin :
            (kConfig.pod_union_phases and state.phase1 ? phase0_blocks : 0);
        const uint32_t routed_end = kConfig.pod_union_fixed_m ? state.segment_end :
            (kConfig.pod_union_phases and not state.phase1 ? phase0_blocks : num_routed_m_blocks);
        const uint32_t num_tasks[]{
            (routed_end - routed_begin) * num_local_n_blocks[0],
            (routed_end - routed_begin) * num_local_n_blocks[1],
            num_shared_m_blocks * num_local_n_blocks[2],
            num_shared_m_blocks * num_local_n_blocks[3]};
        const auto& [num_l1_tasks, num_l2_tasks, num_shared_l1_tasks, num_shared_l2_tasks] = num_tasks;
        const bool routed_done = l1_base >= num_l1_tasks and l2_base >= num_l2_tasks;
        if constexpr (kConfig.pod_union_fixed_m) {
            if (metadata_ready and routed_done and shared_l1_base >= num_shared_l1_tasks and routed_end < num_routed_m_blocks) {
                l1_base = l2_base = 0;
                state.segment_begin = routed_end;
                continue;
            }
        }
        if constexpr (kConfig.pod_union_phases) {
            // 按相位重新铺满 N 方向的发射波，不能跳过上一相位最后一个不满的 wave。
            if (metadata_ready and not state.phase1 and routed_done and shared_l1_base >= num_shared_l1_tasks) {
                l1_base = l2_base = 0;
                state.phase1 = true;
                continue;
            }
        }
        // Keep Linear2 overlapped with later Linear1 waves on multi-wave batches.
        const bool issue_all_linear1 = kLowLatency && kConfig.ep8_one_wave() && kConfig.num_shared_experts == 1 &&
            num_routed_m_blocks <= kConfig.get_num_ring_blocks();
        BlockPhase phase;
        if (shared_l1_base < num_shared_l1_tasks) {
            phase = BlockPhase::kSharedLinear1;
        } else if (metadata_ready and shared_l2_base < num_shared_l2_tasks and (not kLowLatency or routed_done)) {
            phase = BlockPhase::kSharedLinear2;
        } else {
            block_phase = metadata_ready ? BlockPhase::kDone : BlockPhase::kNone;
            if (not metadata_ready or routed_done)
                return ~uint32_t{0};

            // Prepare the next Linear2 wave with Linear1 lookahead
            bool is_linear1 = l2_base >= num_l2_tasks;
            if (not is_linear1 and l1_base < num_l1_tasks) {
                const uint32_t required_linear1_task_end = ceil_div(min(l2_base + kNumAICoresPerDomain, num_l2_tasks),
                    num_local_n_blocks[1]) * num_local_n_blocks[0];
                is_linear1 = l1_base < required_linear1_task_end + (kLowLatency ? 2 * num_local_n_blocks[0] : kNumAICoresPerDomain);
            }
            // The last short wave of Linear1 gates the last Linear2 task on
            // many cores. Issue it first while all routed inputs fit the ring.
            if (issue_all_linear1)
                is_linear1 = l1_base < num_l1_tasks;
            if constexpr (kLowLatency && kConfig.a8w4_ep8() && !kConfig.ep8_one_wave() &&
                          kConfig.num_shared_experts == 1 && num_local_n_blocks[0] <= 2 * kNumAICoresPerDomain) {
                if (num_shared_m_blocks == 1 && num_routed_m_blocks <= kConfig.get_num_ring_blocks()) {
                    // Advance only tiles from the first routed M block. Two
                    // waves have issued all their GMM1 dependencies. The half
                    // tile absorbs a wider lead than a full M tile on EP8.
#if DEEP_GEMM_EP8_SHORT_REDUCE && DEEP_GEMM_COMBINE_URMA
                    constexpr uint32_t kEarlyLanes = num_local_n_blocks[1] < 6 ? num_local_n_blocks[1] : 6u;
#else
                    constexpr uint32_t kEarlyLanes = 1u;
#endif
                    const uint32_t origin = (num_shared_l1_tasks + num_l1_tasks) % kNumAICoresPerDomain;
                    const uint32_t lane = (local_core_idx + kNumAICoresPerDomain - origin) % kNumAICoresPerDomain;
                    if (lane < kEarlyLanes && l2_base == 0 && l1_base == 2 * kNumAICoresPerDomain)
                        is_linear1 = false;
#if DEEP_GEMM_MAPPED_EP8
                    // Lanes outside the first GMM2 block can finish the GMM1
                    // tail early and release the last block's SwiGLU sooner.
                    if (lane >= num_local_n_blocks[1])
                        is_linear1 = l1_base < num_l1_tasks;
#endif
                }
            }
            phase = is_linear1 ? BlockPhase::kLinear1 : BlockPhase::kLinear2;
        }

        // Partition N-blocks across locality domains; distribute each domain's tasks cyclically.
        // Start shared Linear2 on the cores left free by the partial Linear1 wave.
        const uint32_t phase_offsets[]{num_shared_l1_tasks, num_shared_l1_tasks + num_l1_tasks, 0,
            issue_all_linear1 ? num_shared_l1_tasks + num_l1_tasks : num_shared_l1_tasks + num_l1_tasks + num_l2_tasks};
        const uint32_t phase_idx = static_cast<uint32_t>(phase) - 1;
        const uint32_t local_task_idx = state.task_base[phase_idx] +
            (local_core_idx + kNumAICoresPerDomain - phase_offsets[phase_idx] % kNumAICoresPerDomain) % kNumAICoresPerDomain;
        state.task_base[phase_idx] += kNumAICoresPerDomain;
        if (local_task_idx < num_tasks[phase_idx]) {
            block_phase = phase;
            const uint32_t local_n = num_local_n_blocks[phase_idx];
            const uint32_t pool_block_idx = local_task_idx / local_n + (phase_idx < 2 ? routed_begin : 0);
            const uint32_t n_block_idx = domain_idx * local_n + local_task_idx % local_n;
            return pool_block_idx * (local_n * kNumLocalityDomains) + n_block_idx;
        }
    }
}

} // namespace deep_gemm::mega_moe::sched
