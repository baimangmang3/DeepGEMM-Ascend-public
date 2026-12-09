#pragma once

#include <cstdlib>
#include <string_view>

#include <torch/types.h>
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
    const bool interleave_nz = is_low_latency and args.num_tokens <= 32;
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
            staged_quant = grouped_quant and read_switch("DG_LL_COMBINE_STAGED_QUANT", true);
            interleave_rows = optimize_send and args.urma_channels == nullptr and
                              config.pod_union_sync == mega_moe::layout::PodUnionSync::kOff and config.num_ranks == 64 and args.num_tokens == 256 and
                              config.num_max_tokens_per_rank == 256 and config.num_topk == 6 and config.num_experts == 384 and
                              config.num_shared_experts == 1 and args.y.scalar_type() == torch::kBFloat16 and args.rms_weight == nullptr;
        }
    }
    const bool split_urma = args.urma_channels != nullptr and wire_format != "BFloat16" and
                            read_switch("DG_LL_MXFP8_SPLIT_URMA", config.hidden == 5120);
    DJ_HOST_ASSERT(not split_urma or config.hidden == 5120, "split URMA requires H=5120");
    const bool unroll_quant = staged_quant and read_switch("DG_LL_COMBINE_UNROLL_QUANT", true);
    const bool gmm2_quant = staged_quant and read_switch("DG_LL_COMBINE_GMM2_QUANT", false);
    const bool cache_scales = wire_format == "MxFp8Optimized" and config.hidden == 5120 and
                              config.num_topk == 6 and args.y.scalar_type() == torch::kBFloat16 and
                              args.rms_weight == nullptr and read_switch("DG_LL_COMBINE_CACHE_SCALES", false);
    const bool journal_supported = args.urma_channels != nullptr and wire_format == "MxFp8Optimized" and
                                   config.hidden == 5120 and config.num_topk == 6 and config.num_shared_experts == 1 and
                                   args.rms_weight == nullptr and args.y.scalar_type() == torch::kBFloat16;
    const bool pipeline_epochs = staged_quant and split_urma and config.num_ranks >= 16 and
                                 (args.num_tokens == 256 or args.num_tokens == 1024);
    const bool early_epoch = journal_supported and read_switch("DG_LL_COMBINE_EARLY_EPOCH", pipeline_epochs);
    const bool ub_journal = journal_supported and read_switch("DG_LL_COMBINE_UB_JOURNAL", pipeline_epochs);
    const auto sender_args = (interleave_rows or grouped_quant or split_urma or early_epoch or ub_journal or cache_scales)
        ? std::format(", {}, {}, {}, {}, {}, {}, {}, {}, {}", interleave_rows, grouped_quant, staged_quant, split_urma,
                      unroll_quant, early_epoch, ub_journal, gmm2_quant, cache_scales) : "";
    const auto code = std::format(R"(
#define DEEP_GEMM_COMBINE_URMA {}
#include <deep_gemm/mega_moe.hpp>

static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::mega_moe::mega_moe_impl<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, deep_gemm::mega_moe::layout::CombineWireFormat::{}, {}, {}, {}{}>);
}}

)",
        args.urma_channels != nullptr ? 1 : 0,
        config.num_ranks, config.num_experts, config.num_shared_experts, config.num_max_tokens_per_rank,
        config.num_topk, config.hidden, config.intermediate_hidden,
        is_low_latency, workspace.num_max_progress_blocks,
        args.y.scalar_type() == torch::kFloat32 ? "float" : "bfloat16_t",
        args.rms_weight != nullptr, combine_format, args.timer != nullptr, static_cast<uint32_t>(config.pod_union_sync), interleave_nz, sender_args);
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
                    args.sym_buffer, args.rms_weight, args.rms_eps, args.timer, uint32_t{0}, args.urma_channels, args.urma_rows);
        return;
    }
    jit->launch(kernel, {.stream = stream, .num_blocks = kNumAICores},
                args.y.data_ptr(), args.cumulative_local_expert_recv_stats, args.weights, args.num_tokens, args.activation_clamp,
                args.sym_buffer, args.rms_weight, args.rms_eps, args.timer, uint32_t{0});
}

} // namespace deep_gemm
