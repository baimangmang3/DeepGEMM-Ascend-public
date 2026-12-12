#include <comm_scenario_test/descriptor.hpp>
#include <comm_scenario_test/lane_layout.hpp>

#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>

using namespace comm_scenario_test::urma;

// Independent field decoding follows CANN HcommUrmaSqeCtx/HcommUrmaSgeCtx:
// SQE index/owner/opcode, TP + SGE count, remote token/EID/address, local SGEs.
static void test_descriptors() {
    for (uint32_t count = 1; count <= 4; ++count)
        for (const auto opcode : {kWriteHeader, kReadHeader})
            for (const uint64_t stride : {528, 1056}) {
            const SglDescriptor d{opcode | (1ULL << 31) | 4095, 0xabcdef1201123456ULL,
                                  0x1234567811223344ULL, 0xfedcba9876543210ULL, 0x87654321ULL,
                                  0x100001234ULL, 0x200005678ULL, stride, 528, count};
            std::array<uint64_t, 16> words{};
            for (uint32_t i = 0; i < descriptor_bbs(count) * 8; ++i)
                words[i] = descriptor_word(d, i);
            assert((words[0] & 0xffff) == 4095);
            assert(((words[0] >> 31) & 1) == 1);
            assert(((words[0] >> 40) & 0xff) == (opcode == kReadHeader ? 6 : 3));
            assert((words[1] & 0xffffff) == 0x123456);
            assert(((words[1] >> 24) & 0xff) == count);
            assert((words[1] >> 32) == 0xabcdef12ULL);
            assert(words[2] == d.eid0 && words[3] == d.eid1);
            assert(words[4] == d.token_value && words[5] == d.remote);
            for (uint32_t i = 0; i < count; ++i) {
                assert(words[6 + i * 2] == 528);
                assert(words[7 + i * 2] == 0x200005678ULL + i * stride);
            }
            for (uint32_t i = 6 + 2 * count; i < descriptor_bbs(count) * 8; ++i)
                assert(words[i] == 0);
        }
}

static void test_wrap_copy_and_gather_scatter() {
    constexpr uint32_t depth = 16;
    for (uint32_t count = 1; count <= 4; ++count)
        for (uint32_t head = 0; head < depth * 2; ++head) {
            const auto bbs = descriptor_bbs(count);
            const SglDescriptor d{kReadHeader | uint64_t((head & depth) == 0) << 31 | (head & (depth - 1)),
                                  0x1000000, 1, 2, 3, 0x3000, 0x5000, 32, 16, count};
            std::array<uint64_t, 16> staging{};
            std::array<uint64_t, depth * 8> ring{};
            for (uint32_t i = 0; i < bbs * 8; ++i)
                staging[i] = descriptor_word(d, i);
            const auto span = sq_copy_span(head, bbs, depth);
            const auto slot = head & (depth - 1);
            assert(span.first_bbs + span.second_bbs == bbs);
            std::memcpy(ring.data() + slot * 8, staging.data(), span.first_bbs * 64);
            std::memcpy(ring.data(), staging.data() + span.first_bbs * 8, span.second_bbs * 64);
            for (uint32_t i = 0; i < bbs * 8; ++i)
                assert(ring[(slot * 8 + i) % ring.size()] == staging[i]);
            if (count > 1 && slot == depth - 1)
                assert(span.first_bbs == 1 && span.second_bbs == 1);

            // Simulate remote contiguous WRITE gather / READ scatter from encoded SGEs.
            std::array<uint8_t, 128> local, readback;
            std::array<uint8_t, 64> remote{};
            local.fill(0xa5);
            readback.fill(0xcc);
            for (uint32_t sge = 0; sge < count; ++sge) {
                const uint32_t offset = staging[7 + sge * 2] - d.local;
                const auto size = staging[6 + sge * 2];
                for (uint32_t i = 0; i < size; ++i)
                    local[offset + i] = static_cast<uint8_t>(sge * 16 + i);
                std::memcpy(remote.data() + sge * size, local.data() + offset, size);
                std::memcpy(readback.data() + offset, remote.data() + sge * size, size);
            }
            for (uint32_t i = 0; i < local.size(); ++i) {
                const bool payload = i / 32 < count && i % 32 < 16;
                assert(readback[i] == (payload ? local[i] : 0xcc));
            }
        }
}

static void test_lane_layout() {
    assert(combine_num_lanes(8) == 1);
    assert(combine_num_lanes(64) == 2);
    for (uint32_t rank = 0; rank < 64; ++rank) {
        uint32_t two = 0;
        for (uint32_t owner = 0; owner < 32; ++owner)
            two += combine_lane(owner, rank, 64) == 1;
        assert(two == 8);
    }
    assert(combine_lane_table_offset(1, 24, 64) == 88);
}

int main() {
    test_lane_layout();
    test_descriptors();
    test_wrap_copy_and_gather_scatter();
    std::cout << "URMA descriptor and SQ-wrap CPU checks passed\n";
}
