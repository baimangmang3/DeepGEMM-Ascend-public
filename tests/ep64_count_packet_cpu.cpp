// c++ -std=c++20 -Ideep_gemm/include tests/ep64_count_packet_cpu.cpp
#include <deep_gemm/layout/mega_moe.hpp>

namespace layout = deep_gemm::mega_moe::layout;

constexpr layout::Workspace target{{64, 384, 1, 1024, 6, 5120, 2304}};
static_assert(target.config.get_num_linear1_n_blocks() == 18);
static_assert(target.config.get_num_linear2_n_blocks() == 20);
static_assert(target.config.get_num_shared_linear1_n_blocks() == 18);
constexpr layout::Workspace draft{{64, 128, 1, 32, 3, 5120, 2304},
                                   target.num_max_progress_blocks, target.combine_geometry};
static_assert(target.first_packets.offset == draft.first_packets.offset);
static_assert(target.combine_input.offset == draft.combine_input.offset);
static_assert(target.first_packets.offset >= target.fast_src_metadata.offset +
                                             2 * layout::kFastSrcMetadataBankElems * sizeof(uint64_t));

constexpr bool disjoint_packets() {
    uint64_t end = target.first_packets.offset;
    for (uint32_t bank = 0; bank < 2; ++bank) {
        for (uint32_t src = 0; src < 64; ++src) {
            const auto offset = target.first_packets.offset +
                                layout::first_packet_idx(bank, src) * sizeof(uint32_t);
            if (offset < end || offset % deep_gemm::kL2SectorBytes != 0)
                return false;
            end = offset + (1 + target.config.num_max_tokens_per_rank) * sizeof(uint32_t);
        }
    }
    return end <= target.routed_m_block_count.offset;
}
static_assert(disjoint_packets());

constexpr bool slot_capacity(uint32_t bs) {
    const layout::Workspace w{{64, 384, 1, bs, 6, 5120, 2304}};
    const auto& c = w.config;
    const uint64_t slots = 6ull * c.num_ranks * c.num_src_slots_per_expert;
    return slots == c.num_src_indices && c.num_src_slots_per_expert < 65536 &&
           w.expert_token_topk_idx.offset + slots * sizeof(uint32_t) <= w.input.acts.data.offset;
}
static_assert(slot_capacity(32) && slot_capacity(64) && slot_capacity(128) && slot_capacity(256));
static_assert(slot_capacity(512) && slot_capacity(1024));

constexpr layout::SourceSlot largest{layout::source_slot_word<true>(63, 1023, 1024)};
static_assert(largest.rank() == 63 && largest.ordinal() == 1023 && largest.count() == 1024);
static_assert(layout::source_slot_word<false>(63, 1023, 1024) == ((63u << 16) | 1023u));

int main() {}
