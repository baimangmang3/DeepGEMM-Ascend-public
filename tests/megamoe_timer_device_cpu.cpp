#include <cassert>
#include <vector>
#include <deep_gemm/mega_moe_timer_device.hpp>

using namespace deep_gemm::mega_moe;

int main() {
    // Allocate through lane 0's counts only. Stray stores for bad lanes would be out of bounds.
    std::vector<int64_t> data(N_TIMING_COUNTER + DYNAMIC_ITER_PER_CORE);
    PipelineTimer<false> disabled(data.data(), 0);
    disabled.start(KERNEL_TIMING_IDX);
    disabled.finish(AIC_GMM1_ISSUE, disabled.begin(AIC_GMM1_ISSUE));
    disabled.end(KERNEL_TIMING_IDX);
    disabled.flush();
    PipelineTimer<true> null_timer(nullptr, 0);
    null_timer.start(KERNEL_TIMING_IDX);
    null_timer.finish(AIC_GMM1_ISSUE, null_timer.begin(AIC_GMM1_ISSUE));
    null_timer.flush();
    assert(cycle == 0 && data[0] == 0 && data[VERSION_OFFSET] == 0);

    PipelineTimer<true> timer(data.data(), 0);
    timer.start(KERNEL_TIMING_IDX);
    [] (auto& t) {
        TimerScope<true> scope(t, AIC_GMM1_ISSUE);
        return;  // Scope closes despite the early return.
    }(timer);
    timer.end(KERNEL_TIMING_IDX);
    timer.flush();
    const auto gmm = 2 * (FIXED_TIMING_COUNT + AIC_GMM1_ISSUE * MAX_DYNAMIC_ITER);
    assert(data[0] < data[gmm] && data[gmm] < data[gmm + 1] && data[gmm + 1] < data[1]);
    assert(data[N_TIMING_COUNTER + AIC_GMM1_ISSUE] == 1);
    assert(data[VERSION_OFFSET] == TIMER_PROTOCOL_VERSION);

    PipelineTimer<true> second(data.data(), 0);
    for (int i = 0; i <= MAX_DYNAMIC_ITER; ++i)
        second.finish(AIC_GMM1_ISSUE, second.begin(AIC_GMM1_ISSUE));
    const auto next_family = gmm + MAX_DYNAMIC_ITER * 2;
    second.flush();
    assert(data[next_family] == 0);
    assert(data[N_TIMING_COUNTER + AIC_GMM1_ISSUE] == MAX_DYNAMIC_ITER + 1);

    PipelineTimer<true> empty(data.data(), 0);
    empty.flush();
    assert(data[N_TIMING_COUNTER + AIC_GMM1_ISSUE] == 0);
}
