#pragma once

#include <deep_gemm/layout/mega_mhc_gate.hpp>
#include <deep_gemm/mega_gate.hpp>
#include <deep_gemm/mega_mhc.hpp>

namespace deep_gemm::mega_mhc_gate {

template <uint32_t SHAPE_N, uint32_t SHAPE_K,
          uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
          uint32_t MAD_M, uint32_t MAD_N, uint32_t MAD_K,
          uint32_t kNumL1Stages, uint32_t kNumL0Stages, uint32_t kGateAICores,
          asc_load_l2_cache_mode kL2CtrlA, asc_load_l2_cache_mode kL2CtrlB,
          uint32_t kNumTopk, uint32_t kNumSharedExperts, uint32_t kNumCachedDuplicates,
          bool kHasBias, bool kHasImageBias, bool kHasMask, bool kHasFixedRouting,
          bool kHasPhysicalMap, bool kHasUnmappedOutput, bool kHasRandomRouting,
          uint32_t kNumRows, uint32_t kNumKSplits, bool kPipeline, bool kHashRouting>
__global__ __mix__(1, 2) void mega_mhc_gate_kernel(KernelArgs) {
    static_assert(kGateAICores == kNumAICores or kGateAICores == layout::mega_mhc::kReducedAICores);
    static_assert(SHAPE_K * kNumKSplits == kHidden);
    static_assert(not kPipeline);
    asc_init();
    const auto& args = get_replicated_args<KernelArgs, kArgStride, kArgCopies>();
    constexpr uint32_t kHcRoutes = layout::mega_mhc::kNumRoutes;
    // Same mHC specialization as the 32-row, BF16 + row-major MXFP8 path.
    mega_mhc::run_mega_mhc<kHidden * kHcRoutes, 1024, 1, true, true, true,
                           8, true, 16, true, true, true, kGateAICores>(args.mhc);
    mega_gate::run_mega_gate<SHAPE_N, SHAPE_K, BLOCK_M, BLOCK_N, BLOCK_K, MAD_M, MAD_N, MAD_K,
                             kNumL1Stages, kNumL0Stages, kGateAICores, kL2CtrlA, kL2CtrlB,
                             kNumTopk, kNumSharedExperts, kNumCachedDuplicates, kHasBias, kHasImageBias,
                             kHasMask, kHasFixedRouting, kHasPhysicalMap, kHasUnmappedOutput, kHasRandomRouting,
                             kNumRows, kNumKSplits, kPipeline, kHashRouting, true>(args.gate);
}

} // namespace deep_gemm::mega_mhc_gate
