#pragma once
#include <cstdint>
#include <c_api/asc_simd.h>
#include <deep_gemm/mega_moe_timer.hpp>

namespace deep_gemm::mega_moe {
using namespace AscendTimer;

template <bool Enabled>
class PipelineTimer {
    __gm__ int64_t* data_;
    uint32_t lane_;
    bool vector_completion_;
    uint32_t counts_[DYNAMIC_TYPE_COUNT_ENUM]{};

    __aicore__ void write(uint32_t slot, bool end) {
        asc_store_dev(data_ + lane_ * COUNTERS_PER_CORE + 2 * slot + end,
                      static_cast<int64_t>(asc_get_system_cycle()));
    }

public:
    __aicore__ PipelineTimer(__gm__ int64_t* data, uint32_t lane, bool vector_completion = false)
        : data_(data), lane_(lane), vector_completion_(vector_completion) {}
    __aicore__ bool vector_completion() const { return vector_completion_; }
    __aicore__ void begin_combine_block(uint32_t block, int64_t ready_cycle) {
        if (data_ == nullptr or lane_ >= N_CORE_COUNT)
            return;
        counts_[AIV_COMBINE_BLOCK] = block + 1;
        if (block >= MAX_DYNAMIC_ITER)
            return;
        const uint32_t slot = FIXED_TIMING_COUNT + AIV_COMBINE_BLOCK * MAX_DYNAMIC_ITER + block;
        const auto pair = data_ + lane_ * COUNTERS_PER_CORE + 2 * slot;
        asc_store_dev(pair, ready_cycle);
        if (ready_cycle == 0) {
            // Keep the same pool block ID on all cores, including after short expert tails.
            asc_store_dev(pair + 1, int64_t{0});
        }
    }
    __aicore__ void start(FixedTiming type) {
        if (data_ != nullptr and lane_ < N_CORE_COUNT and static_cast<uint32_t>(type) < FIXED_TIMING_COUNT)
            write(type, false);
    }
    __aicore__ void end(FixedTiming type) {
        if (data_ != nullptr and lane_ < N_CORE_COUNT and static_cast<uint32_t>(type) < FIXED_TIMING_COUNT)
            write(type, true);
    }
    __aicore__ uint32_t begin(DynamicTimingType type) {
        if (data_ == nullptr or lane_ >= N_CORE_COUNT or static_cast<uint32_t>(type) >= DYNAMIC_TYPE_COUNT_ENUM)
            return MAX_DYNAMIC_ITER;
        const uint32_t index = counts_[type]++;
        if (index < MAX_DYNAMIC_ITER)
            write(FIXED_TIMING_COUNT + type * MAX_DYNAMIC_ITER + index, false);
        return index;
    }
    __aicore__ void finish(DynamicTimingType type, uint32_t index) {
        if (data_ != nullptr and lane_ < N_CORE_COUNT and static_cast<uint32_t>(type) < DYNAMIC_TYPE_COUNT_ENUM and index < MAX_DYNAMIC_ITER)
            write(FIXED_TIMING_COUNT + type * MAX_DYNAMIC_ITER + index, true);
    }
    __aicore__ void flush() {
        if (data_ == nullptr or lane_ >= N_CORE_COUNT)
            return;
        for (uint32_t i = 0; i < DYNAMIC_TYPE_COUNT_ENUM; ++i)
            asc_store_dev(data_ + N_TIMING_COUNTER + lane_ * DYNAMIC_ITER_PER_CORE + i,
                          static_cast<int64_t>(counts_[i]));
        // 主机在 kernel/stream 完成后读取；不为 timer 额外 drain。
        asc_store_dev(data_ + lane_ * COUNTERS_PER_CORE + VERSION_OFFSET, int64_t{TIMER_PROTOCOL_VERSION});
    }
};

template <>
class PipelineTimer<false> {
public:
    __aicore__ PipelineTimer(__gm__ int64_t*, uint32_t, bool = false) {}
    __aicore__ constexpr bool vector_completion() const { return false; }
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
