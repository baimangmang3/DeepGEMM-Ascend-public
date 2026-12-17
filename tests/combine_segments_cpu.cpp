// g++ -std=c++20 -O2 -Ideep_gemm/include tests/combine_segments_cpu.cpp -o /tmp/segments && /tmp/segments
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include <deep_gemm/combine_segments.hpp>
#include <deep_gemm/layout/mega_moe.hpp>

using deep_gemm::kNumAICores;
using deep_gemm::mega_moe::CombineSegment;
using deep_gemm::mega_moe::CombineSegmentCursor;
namespace layout = deep_gemm::mega_moe::layout;

struct Row {
    uint32_t peer, dst;
};

struct Stats {
    uint32_t writes = 0, saved = 0;
    std::array<uint32_t, kNumAICores> by_core{};
};

// Compare the actual kernel cursor against an independent row-by-row map.
template <uint32_t Ranks>
static Stats check(const std::vector<Row>& rows, uint32_t first_block, uint64_t mapped) {
    std::array<uint32_t, Ranks> ends{};
    uint32_t total = 0, remote_rows = 0;
    auto remote = [=](uint32_t p) { return !(mapped & (1ull << p)); };
    for (uint32_t peer = 0; peer < Ranks; ++peer) {
        while (total < rows.size() && rows[total].peer == peer) {
            remote_rows += remote(peer);
            ++total;
        }
        ends[peer] = total;
    }
    assert(total == rows.size());
    const uint32_t blocks = (total + layout::BLOCK_M - 1) / layout::BLOCK_M;
    std::vector<uint32_t> seen(total);
    Stats stats;
    for (uint32_t b = 0; b < blocks; ++b) {
        const auto bounds = layout::get_expert_block_rows(total, blocks, b);
        const uint32_t begin = bounds.begin, end = bounds.end;
        auto route = [&](uint32_t i) {
            assert(i < end - begin);
            return rows[begin + i].dst;
        };
        auto prefix = [&](uint32_t p) { return ends.at(p); };
        for (uint32_t core = 0; core < kNumAICores; ++core) {
            CombineSegmentCursor cursor{};
            cursor.reset<Ranks>(core, first_block + b, begin);
            CombineSegment s{};
            while (cursor.next<Ranks>(end - begin, prefix, route, remote, s)) {
                assert(s.rows && s.rows <= 2 && s.src_row + s.rows <= end - begin);
                assert(s.remote == remote(s.peer));
                if (s.remote) {
                    ++stats.writes;
                    ++stats.by_core[core];
                    stats.saved += s.rows - 1;
                } else {
                    assert(s.rows == 1);
                }
                for (uint32_t i = 0; i < s.rows; ++i) {
                    const auto pos = begin + s.src_row + i;
                    assert(rows[pos].peer == s.peer && rows[pos].dst == s.dst_row + i);
                    ++seen[pos];
                    assert(seen[pos] == 1);
                }
            }
            assert(cursor.done<Ranks>());
        }
    }
    for (auto n : seen) assert(n == 1);
    assert(stats.writes + stats.saved == remote_rows);
    return stats;
}

template <uint32_t Ranks>
static void stress() {
    std::mt19937 rng(57 + Ranks);
    for (uint32_t test = 0; test < 1536; ++test) {
        std::vector<Row> rows;
        uint64_t mapped = 1ull << (test % Ranks);
        for (uint32_t p = 0; p < Ranks; ++p) {
            if (rng() % 5 == 0) mapped |= 1ull << p;
            const uint32_t capacity = 1 + rng() % 256;
            const uint32_t used = 1 + rng() % capacity;
            const uint32_t count = rng() % 3 ? 0 : rng() % (used + 1);
            const uint32_t start = rng() % (used * 5);
            for (uint32_t j = start; j < start + count; ++j)
                rows.push_back({p, j / used * capacity + j % used});
        }
        check<Ranks>(rows, test, mapped);
    }
}

int main() {
    stress<8>();
    stress<16>();
    stress<32>();
    stress<64>();
    // The first pair crosses a receive-bank gap. Its second row stays
    // with the same lane. The final odd row also needs a separate write.
    std::vector<Row> split{{1, 10}, {1, 256}, {1, 257}, {1, 258}, {1, 259}};
    assert(check<8>(split, 0, 1).writes == 4);
    assert(check<8>(split, 47, ~0ull).writes == 0);
    check<64>({}, 0, ~0ull);

    // Both sides of the former load threshold use two-row segments.
    for (uint32_t total : {255u, 256u, 257u, 576u}) {
        std::vector<Row> rows;
        for (uint32_t i = 0; i < total; ++i)
            rows.push_back({1 + i / 128, i % 128});
        assert(check<8>(rows, 47, 1).writes == (total + 1) / 2);
    }

    // Balanced EP8, six experts, BS256, one mapped self-peer.
    std::vector<Row> expert;
    for (uint32_t p = 0; p < 8; ++p)
        for (uint32_t i = 0; i < 32; ++i)
            expert.push_back({p, 224 + i});
    uint32_t writes = 0;
    std::array<bool, kNumAICores> used{};
    for (uint32_t b = 0; b < 6; ++b) {
        const auto stats = check<8>(expert, b, 2);
        writes += stats.writes;
        for (uint32_t c = 0; c < kNumAICores; ++c)
            used[c] |= stats.by_core[c] != 0;
    }
    assert(writes == 6 * 7 * 16);
    assert(std::all_of(used.begin(), used.end(), [](bool active) { return active; }));

    // Sparse EP64: neither a peer change nor an absent rank can be skipped
    // just because the destination row numbers happen to be consecutive.
    std::vector<Row> sparse;
    for (uint32_t peer = 0; peer < 64; peer += 2)
        sparse.push_back({peer, peer / 2});
    assert(check<64>(sparse, 2, 1).writes == 31);
    std::printf("PASS: 6144 randomized cases, split boundaries, mapped rows and EP8/64 ownership\n");
}
