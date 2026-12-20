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

constexpr bool slot_capacity(uint32_t bs, uint32_t experts = 384, uint32_t topk = 6,
                             uint32_t shared = 1, uint32_t h = 5120, uint32_t i = 2304) {
    const layout::Workspace w{{64, experts, shared, bs, topk, h, i}};
    const auto& c = w.config;
    const uint64_t slots = uint64_t{experts / c.num_ranks} * c.num_ranks * c.num_src_slots_per_expert;
    if (!c.supports_slot_table()) return false;
    return slots == c.num_src_indices && c.num_src_slots_per_expert < 65536 &&
           w.expert_token_topk_idx.offset + slots * sizeof(uint32_t) <= w.input.acts.data.offset;
}
static_assert(slot_capacity(32) && slot_capacity(64) && slot_capacity(128) && slot_capacity(256));
static_assert(slot_capacity(512) && slot_capacity(1024));

static_assert(slot_capacity(96, 576, 8, 1, 7168, 3072));
static_assert(slot_capacity(128, 256, 8, 0, 5120, 2048));
static_assert(slot_capacity(1024, 1024, 32, 2, 4096, 2048));
static_assert(!layout::Config{64, 384, 1, 1025, 6, 5120, 2304}.supports_slot_table());
static_assert(!layout::Config{32, 192, 1, 1024, 6, 5120, 2304}.supports_slot_table());
static_assert(!layout::Config{64, 384, 1, 128, 6, 5120, 2304, layout::PodUnionSync::kV4}.supports_slot_table());
static_assert(!layout::Config{64, 384, 1, 128, 6, 5120, 2304, layout::PodUnionSync::kOff, true}.supports_slot_table());

// One Count and one route owner for every expert, including the second wave.
// Check the boundary where warp 15 must send counts and can no longer own a packet.
constexpr bool owners_disjoint() {
    for (uint32_t n = 1; n <= 16; ++n) {
        const layout::Config c{64, 64 * n, 1, 1024, 8, 7168, 3072};
        if (!c.supports_slot_table()) return false;
        const uint32_t other = c.second_packet_warp();
        if (other == 0 || other >= layout::kDispatchWarps - 1) return false;
        uint32_t counts[32]{}, routes[32]{};
        for (uint32_t w = 0; w < layout::kDispatchWarps; ++w) {
            if (w == 0 || w == other)
                ++counts[w == other ? n : 0];
            else if (w == layout::kDispatchWarps - 1)
                for (uint32_t lane = 0; lane < layout::kDispatchWarpSize; ++lane)
                    if (lane < 2 * n && lane % n != 0) ++counts[lane];
            for (uint32_t e = w; e < 2 * n; e += layout::kDispatchWarps) ++routes[e];
        }
        for (uint32_t e = 0; e < 2 * n; ++e)
            if (counts[e] != 1 || routes[e] != 1) return false;
    }
    return true;
}
static_assert(owners_disjoint());

constexpr layout::SourceSlot largest{layout::source_slot_word<true>(63, 1023, 1024)};
static_assert(largest.rank() == 63 && largest.ordinal() == 1023 && largest.count() == 1024);
static_assert(layout::source_slot_word<false>(63, 1023, 1024) == ((63u << 16) | 1023u));

int main() {}
