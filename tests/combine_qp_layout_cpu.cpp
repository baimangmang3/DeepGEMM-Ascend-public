#include <deep_gemm/comm/combine_qp_layout.hpp>
#include <deep_gemm/layout/mega_moe.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <numeric>

using namespace deep_gemm;
using namespace deep_gemm::urma;

static void test_lanes_and_tables() {
    for (const uint32_t world : {8u, 16u, 32u, 64u}) {
        const uint32_t lanes = combine_num_lanes(world);
        assert(lanes == (world == 32 || world == 64 ? 2u : 1u));
        for (uint32_t rank = 0; rank < world; ++rank) {
            uint32_t two_port = 0;
            for (uint32_t core = 0; core < kNumAICores; ++core) {
                const uint32_t lane = combine_lane(core, rank, world);
                assert(lane < lanes);
                two_port += lane == 1;
                const uint32_t base = combine_lane_table_offset(lane, kNumAICores, world);
                assert(base == lane * (32 + world));
                assert(base + core < base + 32);
                for (uint32_t peer = 0; peer < world; ++peer) {
                    const uint32_t peer_slot = base + kNumAICores + peer;
                    assert(peer_slot >= base + 32);
                    assert(peer_slot < (lane + 1) * (32 + world));
                }
            }
            assert(two_port == (lanes == 2 ? 8u : 0u));
        }
        if (lanes == 2)
            for (uint32_t core = 0; core < kNumAICores; ++core)
                for (uint32_t host = 0; host < world / 8; ++host) {
                    uint32_t two_port = 0;
                    for (uint32_t rank = host * 8; rank < host * 8 + 8; ++rank)
                        two_port += combine_lane(core, rank, world) == 1;
                    assert(two_port == 2);
                }
    }
}

// One WRITE uses a single lane. Test row coverage per peer and
// lane balance across sending ranks, not a 3:1 split inside one WRITE.
template <uint32_t world, uint32_t tokens>
static void test_balanced_rows() {
    const uint32_t source_rows = tokens * 6 / 384;
    const uint32_t expert_rows = source_rows * world;
    uint32_t stride = (expert_rows + world - 1) / world;
    while (std::gcd(stride, expert_rows) != 1)
        ++stride;
    std::array<uint32_t, 2> lane_rows{};
    for (uint32_t rank = 0; rank < world; ++rank) {
        std::array<uint32_t, 64> sent{};
        for (uint32_t begin = 0; begin < expert_rows; begin += 256) {
            std::array<uint32_t, 256> peers{}, deliveries{};
            const uint32_t end = std::min(256u, expert_rows - begin);
            for (uint32_t row = 0; row < end; ++row)
                peers[row] = ((begin + row) * stride % expert_rows) / source_rows;
            std::sort(peers.begin(), peers.begin() + end);
            constexpr auto width = mega_moe::layout::return_batch_width(tokens);
            std::array<uint32_t, 256> lengths{};
            for (uint32_t row = 0; row < end;) {
                uint32_t n = 1;
                while (n < width && row + n < end && peers[row + n] == peers[row]) ++n;
                lengths[row] = n;
                row += n;
            }
            for (uint32_t core = 0; core < kNumAICores; ++core) {
                for (uint32_t row = first_push_row<width>(0, core); row < end;) {
                    assert((row / width) % kNumAICores == core);
                    const auto peer = peers.at(row);
                    const bool remote = peer / 8 != rank / 8;
                    const auto n = remote ? lengths[row] : 1u;
                    for (uint32_t k = 0; k < n; ++k) {
                        assert(peers.at(row + k) == peer);
                        ++deliveries.at(row + k);
                    }
                    if (remote) {
                        sent[peer] += n;
                        lane_rows[combine_lane(core, rank, world)] += n;
                    }
                    row = next_push_row<width>(row, n ? n : 1u);
                }
            }
            for (uint32_t i = 0; i < end; ++i) assert(deliveries[i] == 1);
        }
        for (uint32_t peer = 0; peer < world; ++peer)
            assert(sent[peer] == (peer / 8 == rank / 8 ? 0u : source_rows));
    }
    if (combine_num_lanes(world) == 2) assert(lane_rows[0] == 3 * lane_rows[1]);
}

int main() {
    test_lanes_and_tables();
    test_balanced_rows<8, 64>();
    test_balanced_rows<16, 1024>();
    test_balanced_rows<32, 1024>();
    test_balanced_rows<64, 64>();
    test_balanced_rows<64, 128>();
    test_balanced_rows<64, 256>();
    test_balanced_rows<64, 512>();
}
