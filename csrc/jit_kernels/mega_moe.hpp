#pragma once

#include <cstdlib>
#include <string_view>

#include <torch/types.h>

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
    if (is_low_latency) {
        const char* choice = std::getenv("DG_MEGA_MOE_LL_COMBINE");
        const std::string_view mode = choice == nullptr ? "bf16" : choice;
        if (mode == "mxfp8") {
            const char* optimize = std::getenv("DG_LL_FP8_COMBINE");
            combine_format = optimize != nullptr and std::string_view(optimize) == "1" ? "MxFp8Optimized" : "MxFp8";
        } else {
            DJ_HOST_ASSERT(mode == "bf16", "DG_MEGA_MOE_LL_COMBINE must be mxfp8 or bf16");
        }
    }
    const auto read_switch = [](const char* name, bool fallback) {
        const char* setting = std::getenv(name);
        if (setting == nullptr)
            return fallback;
        const std::string_view value(setting);
        DJ_HOST_ASSERT(value == "0" or value == "1", "{} must be 0 or 1", name);
        return value == "1";
    };
    const std::string_view wire_format(combine_format);
    bool interleave_rows = false, grouped_quant = false, staged_quant = false;
    if (wire_format == "MxFp8" or wire_format == "MxFp8Optimized") {
        const bool optimize_send = read_switch("DG_LL_COMBINE_OPTIMIZED_SEND", true);
        grouped_quant = config.hidden % (4 * mega_moe::layout::kCombineMxGroup) == 0 and
                        read_switch("DG_LL_COMBINE_GROUPED_QUANT", optimize_send);
        if (wire_format == "MxFp8Optimized" and config.hidden == 5120) {
            staged_quant = grouped_quant and read_switch("DG_LL_COMBINE_STAGED_QUANT", false);
            interleave_rows = optimize_send and config.num_ranks == 64 and args.num_tokens == 256 and
                              config.num_max_tokens_per_rank == 256 and config.num_topk == 6 and config.num_experts == 384 and
                              config.num_shared_experts == 1 and args.y.scalar_type() == torch::kBFloat16 and args.rms_weight == nullptr;
        }
    }
    const auto sender_args = (interleave_rows or grouped_quant)
        ? std::format(", {}, {}, {}", interleave_rows, grouped_quant, staged_quant) : "";
    const auto code = std::format(R"(
#include <deep_gemm/mega_moe.hpp>

static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::mega_moe::mega_moe_impl<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, deep_gemm::mega_moe::layout::CombineWireFormat::{}, {}{}>);
}}

)",
        config.num_ranks, config.num_experts, config.num_shared_experts, config.num_max_tokens_per_rank,
        config.num_topk, config.hidden, config.intermediate_hidden,
        is_low_latency, workspace.num_max_progress_blocks,
        args.y.scalar_type() == torch::kFloat32 ? "float" : "bfloat16_t",
        args.rms_weight != nullptr, combine_format, args.timer != nullptr, sender_args);
    if (runtime->get_dry_run()) {
        jit->compile_without_load("mega_moe", code);
        return;
    }
    const auto kernel = jit->compile("mega_moe", code);

    const auto stream = get_current_npu_stream();
    const char* vector_timer = std::getenv("DG_LL_COMBINE_PROFILE_SYNC");
    const uint32_t trace_vector_completion =
        args.timer != nullptr and vector_timer != nullptr and std::string_view(vector_timer) == "1";
    jit->launch(kernel, {.stream = stream, .num_blocks = kNumAICores},
                args.y.data_ptr(), args.cumulative_local_expert_recv_stats, args.weights, args.num_tokens, args.activation_clamp,
                args.sym_buffer, args.rms_weight, args.rms_eps, args.timer, trace_vector_completion);
}

} // namespace deep_gemm
