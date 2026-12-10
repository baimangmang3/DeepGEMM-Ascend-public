/* 使用真实 TileXR 头验证 marker 追加、分段、关闭路径与工作标签；CPU stub 不证明设备时序。 */
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <deep_gemm/dispatch_pair.hpp>
#include <deep_gemm/mega_moe_timer_device.hpp>

using namespace deep_gemm::mega_moe;

int main(int argc, char** argv) {
    auto* data = static_cast<int64_t*>(std::aligned_alloc(128, TOTAL_BUFFER_SIZE * 8));
    assert(data != nullptr);
    std::memset(data, 0, TOTAL_BUFFER_SIZE * 8);
    auto* view = reinterpret_cast<TileXR::Profiling::DeviceView*>(data);
    *view = {2, 88, 1, LOGICAL_STREAM_COUNT, RECORDS_PER_SEGMENT, RECORDS_PER_SEGMENT, 16, 0,
             reinterpret_cast<uint64_t>(data + TIMESTAMPS_OFFSET),
             reinterpret_cast<uint64_t>(data + EVENT_IDS_OFFSET),
             reinterpret_cast<uint64_t>(data + COUNTS_OFFSET),
             reinterpret_cast<uint64_t>(data + DROPPED_OFFSET),
             reinterpret_cast<uint64_t>(data + STATES_OFFSET), 0, 1};
    const auto reset = [&] { std::memset(data + COUNTS_OFFSET, 0, (TOTAL_BUFFER_SIZE - COUNTS_OFFSET) * 8); };
    const auto count = [&](int lane, int segment = 0) {
        return reinterpret_cast<uint32_t*>(data + COUNTS_OFFSET)[(lane * SEGMENTS_PER_LANE + segment) * 16];
    };
    const auto event = [&](int lane, int slot) {
        return reinterpret_cast<uint32_t*>(data + EVENT_IDS_OFFSET)[lane * SEGMENTS_PER_LANE * RECORDS_PER_SEGMENT + slot];
    };
    const auto stamp = [&](int lane, int slot) {
        return data[TIMESTAMPS_OFFSET + lane * SEGMENTS_PER_LANE * RECORDS_PER_SEGMENT + slot];
    };
    PipelineTimer<false> disabled(data, 0);
    disabled.start(KERNEL_TIMING_IDX);
    disabled.finish(AIC_GMM1_ISSUE, disabled.begin(AIC_GMM1_ISSUE));
    disabled.end(KERNEL_TIMING_IDX);
    disabled.flush();
    PipelineTimer<true> null_timer(nullptr, 0);
    null_timer.start(KERNEL_TIMING_IDX);
    null_timer.finish(AIC_GMM1_ISSUE, null_timer.begin(AIC_GMM1_ISSUE));
    null_timer.flush();
    assert(cycle == 0 && count(0) == 0);

    PipelineTimer<true> timer(data, 0);
    timer.start(KERNEL_TIMING_IDX);
    [](auto& t) { TimerScope<true> scope(t, AIC_GMM1_ISSUE); }(timer);
    timer.annotate(AIC_GMM1_ISSUE, 0, 3);
    timer.end(KERNEL_TIMING_IDX);
    timer.flush();
    assert(count(0) == 4 && event(0, 0) == 1 && event(0, 3) == 2);
    assert(stamp(0, 0) < stamp(0, 1) && stamp(0, 1) < stamp(0, 2) && stamp(0, 2) < stamp(0, 3));
    assert(data[FAMILY_COUNTS_OFFSET + AIC_GMM1_ISSUE] == 1);
    assert(data[N_TIMING_COUNT_END + 2 * MAX_TAGGED_ITER] == 8);

    PipelineTimer<true> sender(data, 2);
    auto trace = sender.begin(AIV_DISPATCH_BLOCK);
    sender.complete(AIV_DISPATCH_BLOCK, trace, 3, 8, 0, 1, 2);
    trace = sender.begin(AIV_SWIGLU_TILE);
    sender.complete(AIV_SWIGLU_TILE, trace, 5, 256, 17);
    trace = sender.begin(AIV_COMBINE_BLOCK);
    sender.complete(AIV_COMBINE_BLOCK, trace, 3, 4, 0, 1, 0, true);
    sender.flush();
    assert(data[WORK_TAG_BASE] == (3LL | (8LL << 40) | (1LL << 50) | (2LL << 52)));
    assert(data[WORK_TAG_BASE + MAX_DYNAMIC_ITER] == (5LL | (17LL << 24) | (256LL << 40)));
    assert(data[WORK_TAG_BASE + 3 * MAX_DYNAMIC_ITER] == (3LL | (4LL << 40) | (1LL << 50) | (1LL << 56)));

    reset();
    PipelineTimer<true> all_events(data, 0);
    for (int family = 0; family < FIXED_TIMING_COUNT; ++family) {
        all_events.start(static_cast<FixedTiming>(family));
        all_events.end(static_cast<FixedTiming>(family));
    }
    for (int family = 0; family < DYNAMIC_TYPE_COUNT_ENUM; ++family) {
        const auto type = static_cast<DynamicTimingType>(family);
        all_events.finish(type, all_events.begin(type));
    }
    all_events.flush();
    assert(count(0) == 2 * (FIXED_TIMING_COUNT + DYNAMIC_TYPE_COUNT_ENUM));
    for (uint32_t slot = 0; slot < count(0); ++slot)
        assert(event(0, slot) == slot + 1);

    reset();
    PipelineTimer<true> segmented(data, 0);
    segmented.start(KERNEL_TIMING_IDX);
    for (const auto family : {AIC_GMM1_WAIT, AIC_GMM2_WAIT, AIC_GMM2_ISSUE, AIC_SHARED_GMM1_ISSUE})
        for (int i = 0; i < MAX_DYNAMIC_ITER; ++i)
            segmented.finish(family, segmented.begin(family));
    segmented.end(KERNEL_TIMING_IDX);
    segmented.flush();
    assert(count(0) == RECORDS_PER_SEGMENT && count(0, 1) == 2);
    assert(event(0, 0) == 1);
    // 为离线端到端解码补齐其余 lane 的 kernel 包络。
    for (int lane = 1; lane < N_CORE_COUNT; ++lane) {
        PipelineTimer<true> other(data, lane);
        other.start(KERNEL_TIMING_IDX);
        other.end(KERNEL_TIMING_IDX);
        other.flush();
    }
    if (argc == 2) {
        auto* out = std::fopen(argv[1], "wb");
        assert(out != nullptr);
        assert(std::fwrite(data, 8, TOTAL_BUFFER_SIZE, out) == TOTAL_BUFFER_SIZE);
        assert(std::fclose(out) == 0);
    }
    reset();
    PipelineTimer<true> overflow(data, 0);
    for (int i = 0; i <= MAX_DYNAMIC_ITER; ++i)
        overflow.finish(AIC_GMM1_WAIT, overflow.begin(AIC_GMM1_WAIT));
    overflow.flush();
    assert(count(0) == 2 * MAX_DYNAMIC_ITER);
    assert(data[FAMILY_COUNTS_OFFSET + AIC_GMM1_WAIT] == MAX_DYNAMIC_ITER + 1);
    // Tail row, adjacent UB slots, same-peer bounds and directional DMA stride.
    assert(dispatch_pair_room(0, 33, 32, 0, 3));
    assert(dispatch_pair_room(1, 34, 32, 1, 3));
    assert(!dispatch_pair_room(0, 32, 32, 0, 3));
    assert(!dispatch_pair_room(0, 33, 32, 2, 3));
    assert(!dispatch_pair_room(1, 0, 32, 0, 3));
    assert(dispatch_pair_same_peer(7, 7, 10) && !dispatch_pair_same_peer(10, 7, 10));
    assert(!dispatch_pair_same_peer(0, 7, 10));
    assert(dispatch_pair_stride(10, 42, 32) == 32);
    assert(!dispatch_pair_stride(10, 43, 32) && !dispatch_pair_stride(10, 9, 32));
    assert(!dispatch_pair_stride(10, 10, 32));
    std::free(data);
    std::printf("timer v%d: RecordMarker, segments, tags and disabled path passed\n", TIMER_PROTOCOL_VERSION);
}
