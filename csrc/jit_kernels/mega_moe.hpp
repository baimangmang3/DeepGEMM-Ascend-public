#pragma once

#include <torch/types.h>
#include <functional>
#include <cstdlib>
#include <string_view>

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
};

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
    const char* combine_format = "BFloat16";
    // The POD scheduler and URMA transport still consume BF16 rows.
    if (is_low_latency and args.urma_channels == nullptr and config.pod_union_sync == mega_moe::layout::PodUnionSync::kOff) {
        const char* choice = std::getenv("DG_MEGA_MOE_LL_COMBINE");
        const std::string_view mode = choice == nullptr ? "mxfp8" : choice;
        if (mode == "mxfp8") {
            const char* optimize = std::getenv("DG_LL_FP8_COMBINE");
            combine_format = optimize != nullptr and std::string_view(optimize) == "1" ? "MxFp8Optimized" : "MxFp8";
        }
        else
            DJ_HOST_ASSERT(mode == "bf16", "DG_MEGA_MOE_LL_COMBINE must be mxfp8 or bf16");
    }
    const auto read_switch = [](const char* name, std::string_view enabled, bool default_value = false) {
        const char* value = std::getenv(name);
        if (value == nullptr)
            return default_value;
        if (std::string_view(value) == "0")
            return false;
        DJ_HOST_ASSERT(std::string_view(value) == enabled, "{} must be 0 or {}", name, enabled);
        return true;
    };
    const bool ep64_bs256 = config.num_ranks == 64 and args.num_tokens == 256 and config.num_max_tokens_per_rank == 256 and
                            config.hidden == 5120 and config.num_topk == 6 and config.num_experts == 384 and
                            config.num_shared_experts == 1 and args.y.scalar_type() == torch::kBFloat16 and args.rms_weight == nullptr;
    const std::string_view wire_format(combine_format);
    bool grouped_quant = false, interleave_rows = false, batch_send = false;
    if ((wire_format == "MxFp8" or wire_format == "MxFp8Optimized")) {
        const bool optimize_send = read_switch("DG_LL_COMBINE_OPTIMIZED_SEND", "1", true);
        // The grouped quantizer consumes four adjacent MX32 groups from one row.
        grouped_quant = config.hidden % (4 * mega_moe::layout::kCombineMxGroup) == 0 and
                        read_switch("DG_LL_COMBINE_GROUPED_QUANT", "1", optimize_send);
        interleave_rows = optimize_send and ep64_bs256 and wire_format == "MxFp8Optimized";
        batch_send = optimize_send and read_switch("DG_LL_COMBINE_BATCH_SEND", "1");
    }
    const auto code = std::format(R"(
#define DEEP_GEMM_COMBINE_URMA {}
#include <deep_gemm/mega_moe.hpp>

static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::mega_moe::mega_moe_impl<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, deep_gemm::mega_moe::layout::CombineWireFormat::{}, {}, {}, {}, {}, {}>);
}}

)",
        args.urma_channels != nullptr ? 1 : 0,
        config.num_ranks, config.num_experts, config.num_shared_experts, config.num_max_tokens_per_rank,
        config.num_topk, config.hidden, config.intermediate_hidden,
        is_low_latency, workspace.num_max_progress_blocks,
        args.y.scalar_type() == torch::kFloat32 ? "float" : "bfloat16_t",
        args.rms_weight != nullptr, combine_format, args.timer != nullptr, interleave_rows, grouped_quant, batch_send,
        static_cast<uint32_t>(config.pod_union_sync));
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
        jit->launch(kernel, {.stream = stream, .num_blocks = kNumAICores},
                    args.y.data_ptr(), args.cumulative_local_expert_recv_stats, args.weights, args.num_tokens, args.activation_clamp,
                    args.sym_buffer, args.rms_weight, args.rms_eps, args.timer, args.urma_channels, args.urma_rows);
        return;
    }
    jit->launch(kernel, {.stream = stream, .num_blocks = kNumAICores},
                args.y.data_ptr(), args.cumulative_local_expert_recv_stats, args.weights, args.num_tokens, args.activation_clamp,
                args.sym_buffer, args.rms_weight, args.rms_eps, args.timer);
}

} // namespace deep_gemm
