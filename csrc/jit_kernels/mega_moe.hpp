#pragma once

#include <torch/types.h>
#include <algorithm>
#include <bit>
#include <functional>

#include <deep_gemm/layout/mega_moe.hpp>
#include <deep_gemm/mega_moe_timer.hpp>

#include "../jit/jit.hpp"

namespace deep_gemm {

struct MegaMoEArgs {
    const mega_moe::layout::Workspace& workspace;

    mega_moe::layout::SymBuffer sym_buffer;
    const torch::Tensor& y;
    int32_t* cumulative_local_expert_recv_stats;
    mega_moe::layout::Weights weights;
    uint32_t num_tokens;
    float activation_clamp;
    void* rms_weight;
    float rms_eps;
    std::optional<bool> low_latency;
    int64_t* timer;
    void* urma_channels = nullptr;
    int32_t* urma_rows = nullptr;
    std::function<void()> before_launch;
    std::optional<float> shared_routed_post_scale;
    std::optional<int> num_ai_cores;
};

static void launch_mega_moe(const MegaMoEArgs& args) {
    const auto& workspace = args.workspace;
    const auto& config = workspace.config;
    const int available = runtime->get_num_sms();
    const bool ep8_mte = config.num_ranks == 8 && jit->device.get_num_sms() == 28;
    // Select one schedule for the entire group, including ranks with zero local tokens.
    // LL's per-expert fast metadata has a fixed capacity; larger prefill buffers use HT.
    const bool is_low_latency = args.low_latency.value_or(
        (ep8_mte or args.urma_channels != nullptr) and
        config.num_max_tokens_per_rank <= mega_moe::layout::kNumFastSrcSlotsPerExpert);
    if (is_low_latency)
        DJ_HOST_ASSERT(args.num_tokens <= mega_moe::layout::kNumFastSrcSlotsPerExpert);
    const bool use_urma = is_low_latency && !ep8_mte;
    DJ_HOST_ASSERT(!use_urma or (mega_moe::layout::supports_combine_urma(config.num_ranks) and
                                 args.urma_channels != nullptr and args.urma_rows != nullptr),
                   "LL Combine requires prepared URMA V0 channels on EP8/16/32/64");
    // Keep URMA channel geometry and POD-wide synchronization at 32 cores.
    constexpr int kLowLatencyCoresOn28 = 20;
    const int num_cores = args.num_ai_cores.value_or(
        ep8_mte && is_low_latency ? std::min(kLowLatencyCoresOn28, available) : available);
    DJ_HOST_ASSERT(num_cores > 0 && num_cores <= available && num_cores <= kNumAICores &&
                   num_cores % kNumLocalityDomains == 0, "Invalid num_ai_cores: {}", num_cores);
    if (use_urma || config.pod_union_sync != mega_moe::layout::PodUnionSync::kOff)
        DJ_HOST_ASSERT(num_cores == kNumAICores, "URMA and POD synchronization require 32 AI cores");
    const bool interleave_nz = is_low_latency and args.num_tokens <= 32;
    const auto code = std::format(R"(
#define DEEP_GEMM_NATIVE_A4 {}
#define DEEP_GEMM_MOE_NUM_CORES {}
#if {}
#define DG_SHARED_POST_SCALE_BITS {}u
#endif
#define DEEP_GEMM_COMBINE_URMA {}
#define DEEP_GEMM_PACKED_COMBINE {}
#include <deep_gemm/mega_moe.hpp>

static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::mega_moe::mega_moe_impl<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>);
}}

)",
        config.native_a4 ? 1 : 0, num_cores, args.shared_routed_post_scale.has_value() ? 1 : 0,
        std::bit_cast<uint32_t>(args.shared_routed_post_scale.value_or(1.0f)), use_urma ? 1 : 0,
        use_urma and mega_moe::layout::return_batch_width(args.num_tokens) > 1 ? 1 : 0,
        config.num_ranks, config.num_experts, config.num_shared_experts, config.num_max_tokens_per_rank,
        config.num_topk, config.hidden, config.intermediate_hidden,
        is_low_latency, workspace.num_max_progress_blocks,
        args.y.scalar_type() == torch::kFloat32 ? "float" : "bfloat16_t",
        args.rms_weight != nullptr, args.timer != nullptr, static_cast<uint32_t>(config.pod_union_sync), interleave_nz,
        workspace.combine_geometry.topk, workspace.combine_geometry.tokens, workspace.combine_geometry.hidden);
    deep_jit::ascend::CompilerOptions options;
    // CANN 9.3 的 Hcomm 设备头在 Bisheng C++20 下与系统 libstdc++ 冲突。
    if (use_urma)
        options.extra_bisheng_flags.emplace_back("-std=c++17");
    if (runtime->get_dry_run()) {
        jit->compile_without_load("mega_moe", code, options);
        return;
    }
    const auto kernel = jit->compile("mega_moe", code, options);

    // 编译完成后排队时钟对齐，紧接融合 kernel。
    if (args.before_launch)
        args.before_launch();
    const auto stream = get_current_npu_stream();
    if (use_urma) {
        jit->launch(kernel, {.stream = stream, .num_blocks = static_cast<uint32_t>(num_cores)},
                    args.y.data_ptr(), args.cumulative_local_expert_recv_stats, args.weights, args.num_tokens, args.activation_clamp,
                    args.sym_buffer, args.rms_weight, args.rms_eps, args.timer, args.urma_channels, args.urma_rows);
        return;
    }
    jit->launch(kernel, {.stream = stream, .num_blocks = static_cast<uint32_t>(num_cores)},
                args.y.data_ptr(), args.cumulative_local_expert_recv_stats, args.weights, args.num_tokens, args.activation_clamp,
                args.sym_buffer, args.rms_weight, args.rms_eps, args.timer);
}

} // namespace deep_gemm
