#include <deep_gemm/layout/mega_moe.hpp>

#include <initializer_list>
#include <cassert>
#include <cstdint>

using deep_gemm::mega_moe::layout::RankCount;

// Each producer may own multiple local experts. The gate uses their row
// counts before padding, independently of local BS, capacity or top-k.
int main() {
    for (unsigned producers = 1; producers <= 32; ++producers) {
        for (unsigned rows : {0u, 1u, 31u, 126u, 127u, 128u, 129u, 4096u, 16384u}) {
            for (bool concentrated : {true, false}) {
                uint32_t word = 0, blocks = 0;
                for (unsigned i = 0; i < producers; ++i) {
                    unsigned count = concentrated ? (i == 0 ? rows : 0u)
                                                  : rows / producers + (i < rows % producers);
                    unsigned local_blocks = (count + 255) / 256;
                    blocks += local_blocks;
                    word += RankCount::publish(local_blocks, count);
                }
                assert((word & RankCount::kMask) == blocks);
                assert(word / RankCount::kArrival == producers);
                assert(RankCount::short_rank(word) == (rows < 128));
            }
        }
    }
    uint32_t max_word = RankCount::publish(RankCount::kMask, 1000000u);
    for (unsigned i = 1; i < 32; ++i)
        max_word += RankCount::publish(0, 1000000u);
    assert((max_word & RankCount::kMask) == RankCount::kMask);
    assert(max_word / RankCount::kArrival == 32);
    assert(!RankCount::short_rank(max_word));
}
