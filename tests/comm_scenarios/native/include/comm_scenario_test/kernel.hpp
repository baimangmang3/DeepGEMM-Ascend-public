#pragma once

#include <deep_gemm/ascend.hpp>
#include <comm_scenario_test/jetty.hpp>
#include <comm_scenario_test/layout.hpp>
#include <kernel_operator.h>
#include <simt_api/asc_simt.h>

namespace comm_scenario_test {
using namespace deep_gemm;

constexpr PipeEvent<PIPE_MTE3, PIPE_S> kWqeDone{0};
constexpr PipeEvent<PIPE_MTE2, PIPE_MTE3> kMemLoaded{0};
constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kMemSlotReady{0};
constexpr PipeEvent<PIPE_S, PIPE_V> kMetadataReady{3};
constexpr PipeEvent<PIPE_V, PIPE_S> kBuilt{3};
constexpr PipeEvent<PIPE_MTE3, PIPE_S> kRetired{7};
constexpr uint32_t kMemSlots = 8;
constexpr uint32_t kMemSlotBytes = 11 * 1024;
static_assert(kUBBytes <= UBSizeBytes);
static_assert(kMemSlots <= kNumPipeEvents and kMemSlots * kMemSlotBytes <= kUBBytes);

__aicore__ inline void retire() {
    notify<PIPE_MTE3, PIPE_S>(kRetired);
    wait<PIPE_MTE3, PIPE_S>(kRetired);
    asc_sync_data_barrier(DSB_DDR);
}

__aicore__ inline void copy_mem_chunk(__gm__ uint8_t* src, __gm__ uint8_t* dst, uint32_t bytes,
                                     ub_ptr<bfloat16_t> payload, uint32_t event_index) {
    // PyTorch may leave dirty L2 source lines; preserve them on the read path.
    copy_gm_to_ub(payload, reinterpret_cast<__gm__ bfloat16_t*>(src),
                  1, bytes, bytes, bytes, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
    notify<PIPE_MTE2, PIPE_MTE3>(kMemLoaded, event_index);
    wait<PIPE_MTE2, PIPE_MTE3>(kMemLoaded, event_index);
    copy_ub_to_gm(reinterpret_cast<__gm__ bfloat16_t*>(dst), payload, 1,
                  bytes / sizeof(bfloat16_t), bytes, asc_store_l2_cache_mode::NOTALLOC_CLEAN);
}

__aicore__ inline void copy_mem_pipelined(__gm__ uint8_t* src, __gm__ uint8_t* dst, uint32_t bytes,
                                         uint32_t& slot) {
    // Pure MTE has no jetty state in UB. Large contiguous copies span multiple slots.
    for (uint32_t offset = 0; offset < bytes;) {
        const uint32_t remaining = bytes - offset;
        const uint32_t chunk = remaining < kMemSlotBytes ? remaining : kMemSlotBytes;
        const ub_ptr<bfloat16_t> payload(1, kMemSlotBytes / sizeof(bfloat16_t), slot * kMemSlotBytes);
        wait<PIPE_MTE3, PIPE_MTE2>(kMemSlotReady, slot);
        copy_mem_chunk(src + offset, dst + offset, chunk, payload, slot);
        notify<PIPE_MTE3, PIPE_MTE2>(kMemSlotReady, slot);
        slot = (slot + 1) % kMemSlots;
        offset += chunk;
    }
}

// The two builders assemble the same native ABI through different execution
// units. Inputs are descriptor fields, not an already-built WQE to copy.
__simt_vf__ __launch_bounds__(32) inline void build_simt(
    __ubuf__ uint64_t* out, uint64_t header, uint64_t tp_token, uint64_t eid0,
    uint64_t eid1, uint64_t token, uint64_t remote, uint64_t local,
    uint64_t stride, uint32_t bytes, uint32_t count) {
    const uint32_t word = threadIdx.x;
    if (word >= (count == 1 ? 8U : 16U))
        return;
    uint64_t value = 0;
    switch (word) {
        case 0: value = header; break;
        case 1: value = (tp_token & ~(0xffULL << 24)) | (uint64_t(count) << 24); break;
        case 2: value = eid0; break;
        case 3: value = eid1; break;
        case 4: value = token; break;
        case 5: value = remote; break;
        default: {
            const uint32_t segment = (word - 6) / 2;
            if (segment < count)
                value = (word & 1) ? local + uint64_t(segment) * stride : bytes;
        }
    }
    out[word] = value;
}

__simd_vf__ inline void build_simd(
    __ubuf__ uint64_t* out, uint64_t header, uint64_t tp_token, uint64_t eid0,
    uint64_t eid1, uint64_t token, uint64_t remote, uint64_t local,
    uint64_t stride, uint32_t bytes, uint32_t count) {
    namespace Reg = AscendC::MicroAPI;
    uint32_t active = 1;
    auto mask = Reg::UpdateMask<uint32_t>(active);
    Reg::RegTensor<uint32_t> value, index;
    for (uint32_t word = 0; word < (count == 1 ? 8U : 16U); ++word) {
        uint64_t field = 0;
        switch (word) {
            case 0: field = header; break;
            case 1: field = (tp_token & ~(0xffULL << 24)) | (uint64_t(count) << 24); break;
            case 2: field = eid0; break;
            case 3: field = eid1; break;
            case 4: field = token; break;
            case 5: field = remote; break;
            default: {
                const uint32_t segment = (word - 6) / 2;
                if (segment < count)
                    field = (word & 1) ? local + uint64_t(segment) * stride : bytes;
            }
        }
        Reg::Duplicate(value, uint32_t(field));
        Reg::Duplicate(index, word * 2);
        Reg::Scatter(reinterpret_cast<__ubuf__ uint32_t*>(out), value, index, mask);
        Reg::Duplicate(value, uint32_t(field >> 32));
        Reg::Duplicate(index, word * 2 + 1);
        Reg::Scatter(reinterpret_cast<__ubuf__ uint32_t*>(out), value, index, mask);
    }
}

template <bool kRead, uint32_t kBuilder, typename Jetty>
__aicore__ inline void post(Jetty& jetty, uint32_t peer, uint64_t remote,
                            __gm__ void* local, uint32_t bytes, uint32_t count, uint64_t stride) {
    auto* state = jetty.state;
    jetty.begin_stage(state->head);
    if constexpr (kBuilder == 0) {
        state->head = jetty.template post_sgl_at<kRead>(state->head, peer, remote, local, bytes, count, stride);
    } else {
        const auto d = jetty.template sgl_descriptor<kRead>(state->head, peer, remote, local, bytes, count, stride);
        auto* out = jetty.reserve_sgl(state->head, count);
        notify<PIPE_S, PIPE_V>(kMetadataReady);
        wait<PIPE_S, PIPE_V>(kMetadataReady);
        if constexpr (kBuilder == 1) {
            asc_vf_call<build_simt>(cce::dim3(32), out, d.header, d.tp_token, d.eid0, d.eid1,
                                    d.token_value, d.remote, d.local, d.local_stride, d.segment_bytes, d.count);
        } else {
            asc_vf_call<build_simd>(out, d.header, d.tp_token, d.eid0, d.eid1,
                                    d.token_value, d.remote, d.local, d.local_stride, d.segment_bytes, d.count);
        }
        notify<PIPE_V, PIPE_S>(kBuilt);
        wait<PIPE_V, PIPE_S>(kBuilt);
        state->head += urma::descriptor_bbs(count);
    }
    jetty.flush_stage();
}

template <typename Jetty>
__aicore__ inline void drain(Jetty& jetty) {
    auto* state = jetty.state;
    jetty.begin_stage(state->head);
    jetty.append_checkpoint(state->head);
    jetty.advance_checkpoint();
    jetty.flush_stage();
    retire();
    jetty.commit();
    const uint64_t start = asc_get_system_cycle();
    while (jetty.poll() != state->completions)
        assert(static_cast<uint64_t>(asc_get_system_cycle()) - start < 10000000000ULL);
    state->start_head = state->head;
}

// One block owns one SQ. Custom layouts append seven MTE-only owners to the
// configured network owners. The production default keeps 32 rank-staggered owners.
template <uint32_t kRanks, bool kRead, uint32_t kBuilder = 0>
__global__ __mix__(0, 1) void run(__gm__ uint8_t* buffer, __gm__ int64_t* offsets,
                               __gm__ void* channels, __gm__ int64_t* operations,
                               __gm__ int64_t* bounds, uint32_t rank, uint64_t pause_cycles,
                               uint32_t row_bytes, int32_t six_count, uint32_t num_owners,
                               __gm__ int64_t* trace, bool force_urma) {
    asc_init();
    const uint32_t core = asc_get_block_idx();
    const uint32_t first = asc_load_dev(bounds + core);
    const uint32_t end = asc_load_dev(bounds + core + 1);
    auto* record = trace + core * kTraceWords;
    for (uint32_t word = 0; word < kTraceWords; ++word)
        asc_store_dev(record + word, int64_t{-1});
    const bool mem_only = channels == nullptr;
    bool use_urma = false;
    if (mem_only) {
        notify<PIPE_MTE3, PIPE_MTE2, kMemSlots>(kMemSlotReady);
    } else {
        for (uint32_t i = first; i < end; ++i) {
            const auto op = operations + i * 6;
            if (asc_load_dev(op) == 0 and (force_urma or asc_load_dev(op + 1) / 8 != rank / 8))
                use_urma = true;
        }
    }
    constexpr ub_ptr<uint8_t> state_storage(1, sizeof(urma::State<kRanks>), 0);
    constexpr uint32_t wqe_offset = (sizeof(urma::State<kRanks>) + 31) / 32 * 32;
    // Three BBs per stage: up to a 2-BB SGL descriptor and one reserved NOP.
    constexpr ub_ptr<uint64_t> wqes(1, 48, wqe_offset);
    static_assert(wqe_offset + 384 <= kPayloadOffset);
    auto* state = reinterpret_cast<__ubuf__ urma::State<kRanks>*>(state_storage.ptr());
    urma::Jetty<kRanks, 2, 3, kWqeDone> jetty(state, wqes.ptr(), rank);
    if (use_urma) {
        if (six_count < 0)
            jetty.init(channels, core);
        else
            jetty.init(channels, core, core < uint32_t(six_count) ? 0U : 1U, num_owners - 7);
        asc_store_dev(record, int64_t(state->sq_depth));
        asc_store_dev(record + 1, int64_t(state->cq_depth));
        asc_store_dev(record + 2, int64_t(state->head));
        asc_store_dev(record + 3, int64_t(state->completed));
    }
    constexpr ub_ptr<bfloat16_t> payload(1, kMaxBytes / 2, kPayloadOffset);
    uint32_t mem_slot = 0;
    const uint64_t start = asc_get_system_cycle();
    for (uint32_t i = first; i < end; ++i) {
        const auto op = operations + i * 6;
        const auto kind = asc_load_dev(op);
        if (kind == 3) {
            const uint64_t deadline = start + asc_load_dev(op + 5) * pause_cycles;
            while (static_cast<uint64_t>(asc_get_system_cycle()) < deadline) {}
        } else if (kind == 4) {
            assert(use_urma and state->cq_depth >= 2);
            // First leave CQ at depth-2. Ordinary, non-completion NOPs can
            // then align SQ independently; one final checkpoint advances CQ to
            // depth-1 and SQ to its last BB. The next data descriptor and its
            // checkpoint exercise SQ wrap and the next CQ owner phase.
            while ((state->completed & (state->cq_depth - 1)) != state->cq_depth - 2)
                drain(jetty);
            while (((state->head + 1) & (state->sq_depth - 1)) != state->sq_depth - 1) {
                jetty.begin_stage(state->head);
                state->head = jetty.nop_at(state->head);
                jetty.flush_stage();
            }
            drain(jetty);
            asc_store_dev(record + 4, int64_t(state->head));
            asc_store_dev(record + 5, int64_t(state->completed));
        } else if (kind == 0) {
            const uint32_t peer = asc_load_dev(op + 1);
            const uint64_t local = asc_load_dev(op + 2), remote = asc_load_dev(op + 3);
            const uint32_t bytes = asc_load_dev(op + 4);
            // Positive counts have guard rows; negative counts are contiguous
            // multi-SGE descriptors. Zero keeps the packed single-SGE path.
            const int32_t sges = asc_load_dev(op + 5);
            const uint32_t count = sges == 0 ? 1 : (sges < 0 ? -sges : sges);
            const uint32_t segment_bytes = bytes / count;
            const uint64_t stride = sges == 0 ? bytes : row_bytes * (sges > 0 ? 2 : 1);
            assert(count <= 4 and bytes % count == 0 and bytes <= kMaxBytes);
            if (force_urma or peer / 8 != rank / 8) {
                post<kRead, kBuilder>(jetty, peer, remote, buffer + local, segment_bytes, count, stride);
            } else {
                auto* remote_ptr = reinterpret_cast<__gm__ uint8_t*>(
                    reinterpret_cast<uint64_t>(buffer) + asc_load_dev(offsets + peer) + remote);
                for (uint32_t segment = 0; segment < count; ++segment) {
                    auto* local_ptr = buffer + local + segment * stride;
                    auto* other_ptr = remote_ptr + segment * segment_bytes;
                    auto* src = kRead ? other_ptr : local_ptr;
                    auto* dst = kRead ? local_ptr : other_ptr;
                    if (mem_only) {
                        copy_mem_pipelined(src, dst, segment_bytes, mem_slot);
                    } else {
                        copy_mem_chunk(src, dst, segment_bytes, payload, 2);
                        retire();
                    }
                }
            }
        } else if (kind == 1 and not mem_only) {
            retire();
            if (use_urma)
                jetty.commit();
        } else if (kind == 2) {
            if (use_urma)
                drain(jetty);
            retire();
        }
    }
    if (mem_only)
        wait<PIPE_MTE3, PIPE_MTE2, kMemSlots>(kMemSlotReady);
    wait<PIPE_MTE3, PIPE_S>(kWqeDone, 0);
    wait<PIPE_MTE3, PIPE_S>(kWqeDone, 1);
    if (use_urma) {
        asc_store_dev(record + 6, int64_t(state->head));
        asc_store_dev(record + 7, int64_t(state->completed));
        asc_store_dev(record + 8, int64_t(asc_load_dev(reinterpret_cast<__gm__ uint32_t*>(state->sq_tail))));
        asc_store_dev(record + 9, int64_t(asc_load_dev(reinterpret_cast<__gm__ uint32_t*>(state->cq_tail))));
    }
}

} // namespace comm_scenario_test
