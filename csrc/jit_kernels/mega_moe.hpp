#pragma once

#include <torch/types.h>
#include <algorithm>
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

static uint32_t resolve_mega_moe_num_ai_cores(int active_cores, bool low_latency, bool pod_or_urma,
                                             std::optional<int> requested) {
    const int supported = std::min(active_cores, static_cast<int>(kNumAICores));
    if (pod_or_urma) {
        DJ_HOST_ASSERT(supported == kNumAICores and requested.value_or(kNumAICores) == kNumAICores,
                       "POD/URMA MegaMoE requires num_ai_cores=32; use MTE on smaller devices");
        return kNumAICores;
    }
    const int selected = requested.value_or(supported == 28 and low_latency ? 20 : supported);
    DJ_HOST_ASSERT(selected > 0 and selected <= supported and selected % kNumLocalityDomains == 0,
                   "num_ai_cores must be a positive even integer at most {}", supported);
    return static_cast<uint32_t>(selected);
}

static void launch_mega_moe(const MegaMoEArgs& args) {
    const auto& workspace = args.workspace;
    const auto& config = workspace.config;
    const auto num_local_experts = config.num_experts / config.num_ranks;
    bool is_low_latency = false;
    if (args.low_latency.has_value()) {
        is_low_latency = args.low_latency.value();
        if (is_low_latency)
            DJ_HOST_ASSERT(args.num_tokens <= mega_moe::layout::kNumFastSrcSlotsPerExpert);
    } else {
        // Derive a cross-rank-consistent default from registered capacity.
        const auto num_expected_m_blocks = num_local_experts *
            ceil_div(uint64_t{config.num_max_tokens_per_rank} * config.num_topk,
                     uint64_t{num_local_experts} * mega_moe::layout::BLOCK_M);
        is_low_latency = num_local_experts <= mega_moe::layout::kNumCompletionMBlocks and
                         num_expected_m_blocks <= mega_moe::layout::kNumCompletionMBlocks;
    }
    const bool interleave_nz = is_low_latency and args.num_tokens <= 32;
    const bool pod_or_urma = config.pod_union_sync != mega_moe::layout::PodUnionSync::kOff or args.urma_channels != nullptr;
    const auto num_ai_cores = resolve_mega_moe_num_ai_cores(runtime->get_num_sms(), is_low_latency, pod_or_urma, args.num_ai_cores);
    // Each launch geometry participates in the JIT specialization.
    const auto core_template_arg = num_ai_cores == kNumAICores ? std::string{} : std::format(", {}", num_ai_cores);
    const auto policy = args.shared_routed_post_scale
        ? std::format("#define DG_SHARED_POST_SCALE_BITS {}u\n",
                      __builtin_bit_cast(uint32_t, *args.shared_routed_post_scale))
        : std::string{};
    const auto code = policy + std::format(R"(
#define DEEP_GEMM_COMBINE_URMA {}
#include <deep_gemm/mega_moe.hpp>

static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::mega_moe::mega_moe_impl<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}{}>);
}}

)",
        args.urma_channels != nullptr ? 1 : 0,
        config.num_ranks, config.num_experts, config.num_shared_experts, config.num_max_tokens_per_rank,
        config.num_topk, config.hidden, config.intermediate_hidden,
        is_low_latency, workspace.num_max_progress_blocks,
        args.y.scalar_type() == torch::kFloat32 ? "float" : "bfloat16_t",
        args.rms_weight != nullptr, args.timer != nullptr, static_cast<uint32_t>(config.pod_union_sync), interleave_nz, core_template_arg);
    deep_jit::ascend::CompilerOptions options;
    // CANN 9.3 的 Hcomm 设备头在 Bisheng C++20 下与系统 libstdc++ 冲突。
    if (args.urma_channels != nullptr)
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
    if (args.urma_channels != nullptr) {
        jit->launch(kernel, {.stream = stream, .num_blocks = static_cast<int>(num_ai_cores)},
                    args.y.data_ptr(), args.cumulative_local_expert_recv_stats, args.weights, args.num_tokens, args.activation_clamp,
                    args.sym_buffer, args.rms_weight, args.rms_eps, args.timer, args.urma_channels, args.urma_rows);
        return;
    }
    jit->launch(kernel, {.stream = stream, .num_blocks = static_cast<int>(num_ai_cores)},
                args.y.data_ptr(), args.cumulative_local_expert_recv_stats, args.weights, args.num_tokens, args.activation_clamp,
                args.sym_buffer, args.rms_weight, args.rms_eps, args.timer);
}

} // namespace deep_gemm
