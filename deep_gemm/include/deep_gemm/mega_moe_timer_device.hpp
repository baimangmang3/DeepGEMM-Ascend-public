/* MegaMoE 计时适配：通过 TileXR RecordMarker 采样，DirectWriter 分段追加到 GM。 */
#pragma once
#include <cstdint>
#include <c_api/asc_simd.h>
#include <deep_gemm/mega_moe_timer.hpp>
#define TILEXR_PROFILE_BASIC_C 1
#define TILEXR_ENABLE_PROFILING 1
#include <tilexr/profiling/device/recorder.h>

namespace deep_gemm::mega_moe {
using namespace AscendTimer;

template <bool Enabled>
class PipelineTimer {
    __gm__ int64_t* data_;
    uint32_t lane_;
    uint32_t counts_[DYNAMIC_TYPE_COUNT_ENUM]{};

    TileXR::Profiling::DirectWriter writer_;
    uint32_t markers_ = 0;

    template <uint32_t EventId>
    __aicore__ void mark() {
        if (data_ == nullptr or lane_ >= N_CORE_COUNT)
            return;
        // 固定槽只保存这一次 marker，立即追加到 writer 后即可安全复用。
        TileXR::Profiling::Recorder<1> recorder;
        recorder.template RecordMarker<0, EventId>();
        if (markers_ % RECORDS_PER_SEGMENT == 0) {
            if (markers_ != 0)
                writer_.Publish();
            writer_.Initialize(reinterpret_cast<__gm__ unsigned char*>(data_),
                               lane_ * SEGMENTS_PER_LANE + markers_ / RECORDS_PER_SEGMENT);
        }
        recorder.Flush(writer_, 1);
        ++markers_;
    }

    template <bool End>
    __aicore__ void fixed(FixedTiming type) {
#define DG_FIXED_MARKER(name) case name: mark<1 + 2 * name + End>(); break
        switch (type) {
            DG_FIXED_MARKER(KERNEL_TIMING_IDX);
            DG_FIXED_MARKER(AIV_METADATA);
            DG_FIXED_MARKER(AIC_METADATA_WAIT);
            DG_FIXED_MARKER(AIC_END_SYNC);
            DG_FIXED_MARKER(AIV_FINAL_CROSS_RANK_WAIT);
            DG_FIXED_MARKER(AIV_OUTPUT_SYNC);
            DG_FIXED_MARKER(AIV_FINAL_REDUCE_POLL);
            default: break;
        }
#undef DG_FIXED_MARKER
    }

    template <bool End>
    __aicore__ void dynamic(DynamicTimingType type) {
#define DG_DYNAMIC_MARKER(name) case name: mark<1 + 2 * (FIXED_TIMING_COUNT + name) + End>(); break
        switch (type) {
            DG_DYNAMIC_MARKER(AIV_DISPATCH_WAIT);
            DG_DYNAMIC_MARKER(AIV_DISPATCH_BLOCK);
            DG_DYNAMIC_MARKER(AIV_DISPATCH_SYNC);
            DG_DYNAMIC_MARKER(AIV_GMM1_PROLOGUE_ISSUE);
            DG_DYNAMIC_MARKER(AIV_GMM2_PROLOGUE_ISSUE);
            DG_DYNAMIC_MARKER(AIC_GMM1_WAIT);
            DG_DYNAMIC_MARKER(AIC_GMM2_WAIT);
            DG_DYNAMIC_MARKER(AIC_GMM1_ISSUE);
            DG_DYNAMIC_MARKER(AIC_GMM2_ISSUE);
            DG_DYNAMIC_MARKER(AIC_SHARED_GMM1_ISSUE);
            DG_DYNAMIC_MARKER(AIC_SHARED_GMM2_ISSUE);
            DG_DYNAMIC_MARKER(AIV_SWIGLU_TILE);
            DG_DYNAMIC_MARKER(AIV_SHARED_SWIGLU_TILE);
            DG_DYNAMIC_MARKER(AIV_COMBINE_WAIT);
            DG_DYNAMIC_MARKER(AIV_SHARED_GMM2_WAIT);
            DG_DYNAMIC_MARKER(AIV_COMBINE_BLOCK);
            DG_DYNAMIC_MARKER(AIV_REDUCE_ISSUE);
            DG_DYNAMIC_MARKER(AIV1_SCHED_POLL);
            default: break;
        }
#undef DG_DYNAMIC_MARKER
    }

public:
    __aicore__ PipelineTimer(__gm__ int64_t* data, uint32_t lane) : data_(data), lane_(lane) {}
    __aicore__ void start(FixedTiming type) { fixed<false>(type); }
    __aicore__ void end(FixedTiming type) { fixed<true>(type); }
    __aicore__ uint32_t begin(DynamicTimingType type) {
        if (data_ == nullptr or lane_ >= N_CORE_COUNT or static_cast<uint32_t>(type) >= DYNAMIC_TYPE_COUNT_ENUM)
            return MAX_DYNAMIC_ITER;
        const uint32_t index = counts_[type]++;
        if (index < MAX_DYNAMIC_ITER)
            dynamic<false>(type);
        return index;
    }
    __aicore__ void finish(DynamicTimingType type, uint32_t index) {
        if (index < MAX_DYNAMIC_ITER)
            dynamic<true>(type);
    }
    __aicore__ void annotate(DynamicTimingType type, uint32_t index, uint32_t routed_tile) {
        const int family = type == AIV_DISPATCH_WAIT ? 0 : type == AIV_DISPATCH_SYNC ? 1 : type == AIC_GMM1_ISSUE ? 2 : -1;
        if (data_ != nullptr and lane_ < N_CORE_COUNT and index < MAX_TAGGED_ITER and family >= 0)
            asc_store_dev(data_ + N_TIMING_COUNT_END + lane_ * TAGS_PER_CORE + family * MAX_TAGGED_ITER + index,
                          (static_cast<int64_t>(routed_tile) + 1) * 2);
    }
    // One record per nonempty visit. A mixed M-block may be visited twice.
    __aicore__ void complete(DynamicTimingType type, uint32_t index, uint32_t block, uint32_t rows,
                             uint32_t n = 0, uint32_t pass = 0, uint32_t pairs = 0, bool urma = false) {
        if (data_ == nullptr or lane_ >= N_CORE_COUNT or lane_ % 3 != 2 or rows == 0)
            return;
        if (index >= MAX_DYNAMIC_ITER)
            return;
        finish(type, index);
        // Keep field widths and family order in sync with timer.py.
        const uint32_t family = type == AIV_DISPATCH_BLOCK ? 0 : type == AIV_SWIGLU_TILE ? 1 :
                                type == AIV_SHARED_SWIGLU_TILE ? 2 : 3;
        const int64_t tag = block | (int64_t{n} << 24) | (int64_t{rows} << 40) |
                            (int64_t{pass} << 50) | (int64_t{pairs} << 52) | (int64_t{urma} << 56);
        asc_store_dev(data_ + WORK_TAG_BASE + (lane_ / 3) * WORK_TAGS_PER_CORE + family * MAX_DYNAMIC_ITER + index, tag);
    }
    __aicore__ void flush() {
        if (data_ == nullptr or lane_ >= N_CORE_COUNT)
            return;
        for (uint32_t i = 0; i < DYNAMIC_TYPE_COUNT_ENUM; ++i)
            asc_store_dev(data_ + FAMILY_COUNTS_OFFSET + lane_ * DYNAMIC_ITER_PER_CORE + i,
                          static_cast<int64_t>(counts_[i]));
        // 主机仅在 stream 完成后读取；Publish 不为业务流水额外同步。
        writer_.Publish();
    }
};

template <>
class PipelineTimer<false> {
public:
    __aicore__ PipelineTimer(__gm__ int64_t*, uint32_t) {}
    __aicore__ void start(FixedTiming) {}
    __aicore__ void end(FixedTiming) {}
    __aicore__ uint32_t begin(DynamicTimingType) { return 0; }
    __aicore__ void finish(DynamicTimingType, uint32_t) {}
    __aicore__ void annotate(DynamicTimingType, uint32_t, uint32_t) {}
    __aicore__ void flush() {}
};

template <bool Enabled>
struct TimerScope {
    PipelineTimer<Enabled>& timer;
    DynamicTimingType type;
    uint32_t index;
    __aicore__ TimerScope(PipelineTimer<Enabled>& timer, DynamicTimingType type)
        : timer(timer), type(type), index(timer.begin(type)) {}
    __aicore__ ~TimerScope() { timer.finish(type, index); }
};
}
