#pragma once

#include <cstdint>
#include <deep_gemm/common.hpp>

#if defined(DG_DEVICE_CODE) && DG_DEVICE_CODE
#define COMM_TEST_URMA_INLINE __aicore__ inline
#else
#define COMM_TEST_URMA_INLINE inline
#endif

namespace comm_scenario_test::urma {
using namespace deep_gemm;

// CANN UBC_CTP SQE: 48-byte header followed by one to four 16-byte SGEs.
// Two to four SGEs occupy two 64-byte basic blocks. Unused words are zero.
constexpr uint32_t kNumWQEBBBytes = 64;
constexpr uint64_t kWriteHeader = 0x0000030030010000ULL;
constexpr uint64_t kReadHeader = 0x0000060030010000ULL;
constexpr uint64_t kNopHeader = 0x0000110000000000ULL;

struct SglDescriptor {
    uint64_t header, tp_token, eid0, eid1, token_value, remote, local, local_stride;
    uint32_t segment_bytes, count;
};

COMM_TEST_URMA_INLINE constexpr uint32_t descriptor_bbs(uint32_t count) { return count == 1 ? 1 : 2; }

COMM_TEST_URMA_INLINE constexpr uint64_t descriptor_word(const SglDescriptor& d, uint32_t word) {
    switch (word) {
        case 0: return d.header;
        case 1: return (d.tp_token & ~(0xffULL << 24)) | (uint64_t(d.count) << 24);
        case 2: return d.eid0;
        case 3: return d.eid1;
        case 4: return d.token_value;
        case 5: return d.remote;
        default: {
            const auto sge = (word - 6) / 2;
            if (sge >= d.count)
                return 0;
            return (word & 1) ? d.local + uint64_t(sge) * d.local_stride : d.segment_bytes;
        }
    }
}

struct SqCopySpan { uint32_t first_bbs, second_bbs; };
COMM_TEST_URMA_INLINE constexpr SqCopySpan sq_copy_span(uint32_t head, uint32_t count, uint32_t depth) {
    const auto available = depth - (head & (depth - 1));
    return count <= available ? SqCopySpan{count, 0} : SqCopySpan{available, count - available};
}

} // namespace comm_scenario_test::urma

#undef COMM_TEST_URMA_INLINE
