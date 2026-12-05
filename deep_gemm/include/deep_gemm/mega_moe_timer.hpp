#pragma once

namespace AscendTimer {
// v6 replaces the row-issue slot with a completed sender block. Keep the v5 buffer size.
constexpr int TIMER_PROTOCOL_VERSION = 6;
enum FixedTiming {
    KERNEL_TIMING_IDX,
    AIV_METADATA,
    AIC_METADATA_WAIT,
    AIC_END_SYNC,
    AIV_FINAL_CROSS_RANK_WAIT,
    AIV_OUTPUT_SYNC,
    FIXED_TIMING_COUNT
};
enum DynamicTimingType {
    AIV_DISPATCH_WAIT,
    AIV_DISPATCH_ISSUE,
    AIV_DISPATCH_SYNC,
    AIV_GMM1_PROLOGUE_ISSUE,
    AIV_GMM2_PROLOGUE_ISSUE,
    AIC_GMM1_WAIT,
    AIC_GMM2_WAIT,
    AIC_GMM1_ISSUE,
    AIC_GMM2_ISSUE,
    AIC_SHARED_GMM1_ISSUE,
    AIC_SHARED_GMM2_ISSUE,
    AIV_SWIGLU_ISSUE,
    AIV_SHARED_SWIGLU_ISSUE,
    AIV_COMBINE_WAIT,
    AIV_SHARED_GMM2_WAIT,
    AIV_COMBINE_BLOCK,
    AIV_REDUCE_ISSUE,
    // Former per-row sender slots are reserved for the layout shared with v5.
    AIV_COMBINE_LOAD_ISSUE,
    AIV_COMBINE_QUANT_ISSUE,
    AIV_COMBINE_PUSH_ISSUE,
    AIV_COMBINE_RECV_ISSUE,
    AIV_COMBINE_DEQUANT_REDUCE_ISSUE,
    AIV_COMBINE_WRITEBACK_ISSUE,
    AIV_COMBINE_QUANT_READY_WAIT,
    AIV_COMBINE_QUANT_VECTOR,
    AIV_COMBINE_REDUCE_READY_WAIT,
    AIV_COMBINE_REDUCE_VECTOR,
    DYNAMIC_TYPE_COUNT_ENUM
};
// Per-lane, per-family capacity for tile/stage/row/chunk events. Keep actual
// counts on overflow so the host rejects partial traces (e.g. skewed routing).
constexpr int MAX_DYNAMIC_ITER = 8192;
constexpr int N_CORE_COUNT = 96;
constexpr int COUNTERS_PER_CORE =
    ((FIXED_TIMING_COUNT + DYNAMIC_TYPE_COUNT_ENUM * MAX_DYNAMIC_ITER) * 2 + 15) / 16 * 16;
constexpr int N_TIMING_COUNTER = COUNTERS_PER_CORE * N_CORE_COUNT;
constexpr int DYNAMIC_ITER_PER_CORE = (DYNAMIC_TYPE_COUNT_ENUM + 15) / 16 * 16;
constexpr int TOTAL_BUFFER_SIZE = N_TIMING_COUNTER + N_CORE_COUNT * DYNAMIC_ITER_PER_CORE;
constexpr int VERSION_OFFSET = COUNTERS_PER_CORE - 1;
static_assert(VERSION_OFFSET >= (FIXED_TIMING_COUNT + DYNAMIC_TYPE_COUNT_ENUM * MAX_DYNAMIC_ITER) * 2);
}
