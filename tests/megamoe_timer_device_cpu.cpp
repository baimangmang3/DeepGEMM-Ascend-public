#include <cassert>
#include <cstdlib>
#include <cstring>
#include <deep_gemm/mega_moe_timer_device.hpp>

using namespace deep_gemm::mega_moe;

int main() {
    // 使用完整 ABI 缓冲区，验证跨 256 条批次、短尾和重复 launch。
    auto *data = static_cast<int64_t*>(std::aligned_alloc(128, TOTAL_BUFFER_SIZE * 8));
    assert(data != nullptr);
    std::memset(data, 0, TOTAL_BUFFER_SIZE * 8);
    auto *bytes = reinterpret_cast<unsigned char*>(data);
    auto *view = reinterpret_cast<TileXR::Profiling::DeviceView*>(data);
    *view = {2, 88, 1, N_CORE_COUNT, RECORDS_PER_LANE, RECORDS_PER_LANE, 16, 0,
             reinterpret_cast<uint64_t>(bytes + TIMESTAMPS_OFFSET),
             reinterpret_cast<uint64_t>(bytes + EVENT_IDS_OFFSET),
             reinterpret_cast<uint64_t>(bytes + COUNTS_OFFSET),
             reinterpret_cast<uint64_t>(bytes + DROPPED_OFFSET),
             reinterpret_cast<uint64_t>(bytes + STATES_OFFSET), 0, 1};
    PipelineTimer<false> disabled(data, 0);
    disabled.start(KERNEL_TIMING_IDX);
    disabled.flush();
    PipelineTimer<true> null_timer(nullptr, 0);
    null_timer.start(KERNEL_TIMING_IDX);
    null_timer.flush();
    assert(cycle == 0);
    for (int launch = 0; launch < 2; ++launch) {
        std::memset(bytes + COUNTS_OFFSET, 0, TOTAL_BUFFER_SIZE * 8 - COUNTS_OFFSET);
        PipelineTimer<true> timer(data, 0);
        timer.start(KERNEL_TIMING_IDX);
        for (int i = 0; i < 300; ++i) {
            TimerScope<true> scope(timer, AIC_GMM1_ISSUE);
        }
        timer.end(KERNEL_TIMING_IDX);
        timer.flush();
        assert(*reinterpret_cast<uint32_t*>(bytes + COUNTS_OFFSET) == 602);
        assert(*reinterpret_cast<uint32_t*>(bytes + DROPPED_OFFSET) == 0);
        assert(*reinterpret_cast<uint32_t*>(bytes + STATES_OFFSET) == 2);
        auto *timestamps = reinterpret_cast<uint64_t*>(bytes + TIMESTAMPS_OFFSET);
        auto *events = reinterpret_cast<uint32_t*>(bytes + EVENT_IDS_OFFSET);
        assert(events[0] == 1 && events[601] == 2);
        for (int i = 1; i < 602; ++i) assert(timestamps[i] > timestamps[i-1]);
    }
    std::free(data);
}
