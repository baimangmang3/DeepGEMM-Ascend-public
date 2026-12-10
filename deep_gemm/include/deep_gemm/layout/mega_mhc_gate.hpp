#pragma once

#include <deep_gemm/layout/mega_gate.hpp>
#include <deep_gemm/layout/mega_mhc.hpp>

namespace deep_gemm::mega_mhc_gate {

inline constexpr uint32_t kRows = 32;
inline constexpr uint32_t kHidden = 5120;
inline constexpr uint32_t kArgStride = 2 * kArgCopyStrideBytes;
inline constexpr uint32_t kArgCopies = kNumArgCopies / 2;

#ifdef __CCE__
using GateElement = bfloat16_t;
#else
using GateElement = uint16_t;
#endif

struct KernelArgs {
    layout::mega_mhc::KernelArgs mhc;
    mega_gate::layout::KernelArgs<GateElement> gate;
};

static_assert(sizeof(KernelArgs) <= kArgStride);

} // namespace deep_gemm::mega_mhc_gate
