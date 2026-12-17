#pragma once

#include <deep_gemm/common.hpp>

namespace deep_gemm::mega_moe {

// Row offsets are local to one ready GMM2 M-block. The destination index
// is relative to the peer's active combine bank.
struct CombineSegment {
    uint32_t peer, src_row, dst_row, rows;
    bool remote;
};

// Intersect one physical expert's peer prefixes with one M-block. Different
// lanes split a long peer range, never a fixed, block-aligned group of rows.
// One call returns at most one WRITE (or one mapped row) so the AIV can
// service the next epilogue between submissions.
struct CombineSegmentCursor {
    uint32_t slot, block_begin, next_row, stripe_end, peer_end;

    template <uint32_t Ranks>
    __aicore__ inline void reset(uint32_t core, uint32_t block, uint32_t begin) {
        // Rotate both the peer and the stripe owner across successive blocks.
        slot = (core + block * (Ranks + 1u)) % kNumAICores;
        block_begin = begin;
        next_row = stripe_end = peer_end = 0;
    }

    template <uint32_t Ranks>
    __aicore__ inline bool done() const {
        return slot >= (Ranks > kNumAICores ? Ranks : kNumAICores);
    }

    template <uint32_t Ranks, class Prefix, class Route, class Remote>
    __aicore__ inline bool next(uint32_t valid_m, const Prefix& prefix,
                               const Route& route, const Remote& is_remote, CombineSegment& out) {
        static_assert(Ranks % kNumAICores == 0 || kNumAICores % Ranks == 0);
        constexpr uint32_t lanes = Ranks < kNumAICores ? kNumAICores / Ranks : 1u;
        while (!done<Ranks>()) {
            const uint32_t peer = slot % Ranks;
            const bool remote = is_remote(peer);
            const uint32_t width = remote ? 2u : 1u;
            if (peer_end == 0) {
                const uint32_t lo = peer ? prefix(peer - 1) : 0;
                const uint32_t hi = prefix(peer);
                const uint32_t first = lo > block_begin ? lo : block_begin;
                const uint32_t end = hi < block_begin + valid_m ? hi : block_begin + valid_m;
                const uint32_t start = first + (slot / Ranks) * width;
                if (start >= end) {
                    slot += kNumAICores;
                    continue;
                }
                peer_end = end - block_begin;
                next_row = start - block_begin;
                stripe_end = next_row + width;
            }

            const uint32_t src = next_row;
            const uint32_t dst = route(src);
            // A short source rank can leave a gap within a pair. Keep its
            // second row on this lane for the next call in that case.
            const uint32_t rows = src + 1 < stripe_end && src + 1 < peer_end &&
                                  route(src + 1) == dst + 1 ? 2u : 1u;
            out = {peer, src, dst, rows, remote};
            next_row += rows;
            if (next_row == stripe_end) {
                next_row += (lanes - 1) * width;
                stripe_end = next_row + width;
            }
            if (next_row >= peer_end) {
                slot += kNumAICores;
                peer_end = 0;
            }
            return true;
        }
        return false;
    }
};

} // namespace deep_gemm::mega_moe
