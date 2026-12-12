#pragma once

#include <cstdint>

namespace comm_scenario_test {
using namespace deep_gemm;

inline constexpr uint32_t kPayloadOffset = 32768;
inline constexpr uint32_t kMaxBytes = 4 * 10240 * 2;
inline constexpr uint32_t kUBBytes = kPayloadOffset + kMaxBytes;
inline constexpr uint32_t kTraceWords = 10;

} // namespace comm_scenario_test
