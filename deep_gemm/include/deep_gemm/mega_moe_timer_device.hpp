/* Copyright (c) 2026 TileXR Project.
 * 用 SDK Recorder 缓存 MegaMoE 的动态事件，缓存满或 kernel 结束时追加到 GM。
 * 每个 lane 持有一个 writer，全部批次结束后提交一次，Host 等待 stream 完成后收集。
 */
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
    static constexpr uint32_t kCapacity = 256;
    TileXR::Profiling::Recorder<kCapacity> recorder_;
    TileXR::Profiling::DirectWriter writer_;
    __gm__ unsigned char* descriptor_;
    uint32_t lane_;
    uint32_t used_ = 0;
    bool initialized_ = false;

    __aicore__ void drain() {
        if (!initialized_) {
            writer_.Initialize(descriptor_, lane_);
            initialized_ = true;
        }
        recorder_.Flush(writer_, used_);
        used_ = 0;
    }

    __aicore__ void mark(uint32_t event) {
        if (descriptor_ == nullptr)
            return;
        recorder_.RecordAt(used_, event, static_cast<uint64_t>(asc_get_system_cycle()));
        if (++used_ == kCapacity)
            drain();
    }

public:
    __aicore__ PipelineTimer(__gm__ int64_t* descriptor, uint32_t lane)
        : descriptor_(reinterpret_cast<__gm__ unsigned char*>(descriptor)), lane_(lane) {}
    __aicore__ void start(FixedTiming type) { mark(1 + 2 * static_cast<uint32_t>(type)); }
    __aicore__ void end(FixedTiming type) { mark(2 + 2 * static_cast<uint32_t>(type)); }
    __aicore__ uint32_t begin(DynamicTimingType type) {
        mark(1 + 2 * (FIXED_TIMING_COUNT + static_cast<uint32_t>(type)));
        return 0;
    }
    __aicore__ void finish(DynamicTimingType type, uint32_t) {
        mark(2 + 2 * (FIXED_TIMING_COUNT + static_cast<uint32_t>(type)));
    }
    __aicore__ void flush() {
        if (descriptor_ == nullptr)
            return;
        drain();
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
