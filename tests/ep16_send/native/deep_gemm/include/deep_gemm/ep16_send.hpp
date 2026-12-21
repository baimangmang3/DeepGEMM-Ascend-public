#pragma once
#include <deep_gemm/common.hpp>
#if DG_DEVICE_CODE
#include <deep_gemm/comm/urma.hpp>
#include <deep_gemm/layout/sym_buffer.hpp>
#include <deep_gemm/mega_moe_timer_device.hpp>
#endif

namespace deep_gemm::ep16_send {
constexpr uint32_t kWorkers = 16, kRows = 12, kBytes = 5120, kWords = 64;
constexpr uint32_t kMemBatchRows = 4, kMemBatches = kRows / kMemBatchRows;
constexpr uint32_t kJettyCacheBytesPerCore = 3200;
constexpr uint32_t kBufferBytes = (64 + kWorkers * kRows) * kBytes;
static_assert(kRows % kMemBatchRows == 0);

// Two workers per peer, rotated across senders. The receive slab is indexed by
// source slot, then by the route's ordinal within this destination.
struct Route {
    uint32_t peer, first, dst;
    __aicore__ constexpr Route(uint32_t rank, uint32_t worker):
        peer((8 ^ (rank & 8)) + ((rank + worker) & 7)), first((worker / 8) * kRows),
        dst((64 + (rank % 8) * 24 + first) * kBytes) {}

    // Invert destination = (token * 6 + choice) % 16, reusing the original token.
    __aicore__ constexpr uint32_t src(uint32_t i) const {
        return ((peer + (first + i) * 16) / 6) * kBytes;
    }
};

#if DG_DEVICE_CODE
constexpr PipeEvent<PIPE_MTE3, PIPE_S> kStage{0}, kRetire{2};
constexpr PipeEvent<PIPE_MTE2, PIPE_MTE3> kReady{0};
static_assert(kMemBatches <= kNumPipeEvents);

template <bool Profile>
struct Trace {
    __gm__ int64_t* ticks;
    uint32_t pos = 2;
    __aicore__ void next() {
        if constexpr (Profile)
            mega_moe::PipelineTimer<true>::mark(ticks + pos++);
    }
};

template <bool Profile>
__aicore__ inline bool send_urma(__gm__ uint8_t* buf, __gm__ void* channels, __gm__ uint8_t* jetty_cache,
                                uint32_t rank, uint32_t worker, Route route, Trace<Profile>& trace) {
    constexpr uint32_t kStateBytes = aligned(static_cast<uint32_t>(sizeof(urma::State<16>)), kDataBlockBytes);
    static_assert(kStateBytes <= kJettyCacheBytesPerCore);
    // Use raw UB storage as in the native communication kernel. State's
    // implicit C++ constructor has no UB address-space specialization.
    __ubuf__ uint64_t state_words[kStateBytes / sizeof(uint64_t)];
    auto* state = reinterpret_cast<__ubuf__ urma::State<16>*>(state_words);
    __ubuf__ uint64_t wqes[2 * 9 * 8];
    auto* cache_gm = jetty_cache ? jetty_cache + static_cast<uint64_t>(worker) * kJettyCacheBytesPerCore : nullptr;
    urma::Jetty<16, 2, 9, kStage> jetty(state, wqes, channels, rank, worker, cache_gm);
    if (!jetty.has_peer(route.peer) || state->sq_depth < kRows + 4 ||
        state->cq_depth < 2 || state->completed != state->completions)
        return false;
    trace.next();
    for (uint32_t begin = 0; begin < kRows; begin += 8) {
        jetty.begin_stage(state->head);
        trace.next();
        for (uint32_t i = begin; i < begin + 8 && i < kRows; ++i)
            state->head = jetty.write_at(state->head, route.peer, route.dst + i * kBytes,
                                        buf + route.src(i), kBytes);
        jetty.checkpoint_last_write();
        trace.next();
        jetty.flush_stage();
        trace.next();
        notify<PIPE_MTE3, PIPE_S>(kRetire);
        wait<PIPE_MTE3, PIPE_S>(kRetire);
        trace.next();
        jetty.commit();
        trace.next();
    }
    const auto start = asc_get_system_cycle();
    while (jetty.poll() != state->completions)
        if (asc_get_system_cycle() - start > 5'000'000'000ULL)
            return false;
    return true;
}

template <bool Profile>
__aicore__ inline void send_mem(__gm__ uint8_t* buf, __gm__ int64_t* offsets, Route route,
                                Trace<Profile>& trace) {
    // Keep all 12 rows (60 KiB) in disjoint UB slots to avoid MTE3->MTE2 stalls,
    // and merge each 4 contiguous destination rows into one 20 KiB MTE3 burst.
    __ubuf__ uint8_t data[kRows * kBytes];
    auto* dst = layout::SymBuffer::map(buf + route.dst, route.peer, offsets);
    trace.next();
    #pragma unroll
    for (uint32_t b = 0; b < kMemBatches; ++b) {
        const uint32_t row_base = b * kMemBatchRows;
        #pragma unroll
        for (uint32_t r = 0; r < kMemBatchRows; ++r)
            copy_gm_to_ub(data + (row_base + r) * kBytes, buf + route.src(row_base + r),
                          1, kBytes, kBytes);
        notify<PIPE_MTE2, PIPE_MTE3>(kReady, b);
        trace.next();
        wait<PIPE_MTE2, PIPE_MTE3>(kReady, b);
        trace.next();
        copy_ub_to_gm(dst + row_base * kBytes, data + row_base * kBytes,
                      1, kMemBatchRows * kBytes, kMemBatchRows * kBytes);
        trace.next();
    }
    notify<PIPE_MTE3, PIPE_S>(kRetire);
    wait<PIPE_MTE3, PIPE_S>(kRetire);
}

template <bool Profile>
__global__ __mix__(0, 1) void run(__gm__ uint8_t* buf, __gm__ int64_t* offsets, __gm__ void* channels,
                                 __gm__ uint8_t* jetty_cache, uint32_t rank, uint32_t urma_workers,
                                 __gm__ int64_t* ticks) {
    asc_init();
    const uint32_t worker = asc_get_block_idx();
    auto* lane = ticks + worker * kWords;
    mega_moe::PipelineTimer<true>::mark(lane);
    Trace<Profile> trace{lane};
    const Route route(rank, worker);
    if (worker < urma_workers) {
        if (!send_urma(buf, channels, jetty_cache, rank, worker, route, trace))
            return; // Missing end marker rejects the round on every rank.
    } else {
        send_mem(buf, offsets, route, trace);
    }
    mega_moe::PipelineTimer<true>::mark(lane + 1);
}
#endif
} // namespace deep_gemm::ep16_send
