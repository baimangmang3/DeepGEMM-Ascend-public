#include <deep_gemm/scheduler/mega_moe.hpp>
#include <cassert>
#include <vector>

namespace mm = deep_gemm::mega_moe;
namespace sched = mm::sched;
using Phase = sched::BlockPhase;
using Task = std::pair<Phase, uint32_t>;
constexpr mm::layout::Workspace workspace{{64, 384, 1, 32, 6, 5120, 2304}};

template <bool Early>
std::vector<Task> replay(uint32_t core, uint32_t blocks, bool weights_only) {
    sched::LinearTaskState state{};
    if (weights_only)
        state.task_base[2] = state.task_base[3] = ~0u;
    bool ready = weights_only;
    std::vector<Task> tasks;
    for (;;) {
        Phase phase;
        const auto task = sched::take_linear_task<workspace, true, Early>(
            32, ready ? blocks : 0, state, core, phase, ready);
        if (phase == Phase::kDone)
            return tasks;
        if (phase == Phase::kNone) {
            assert(!ready);
            ready = true;
        } else {
            tasks.emplace_back(phase, task);
        }
    }
}

int main() {
    for (uint32_t blocks = 0; blocks <= 12; ++blocks) {
        unsigned swaps = 0;
        for (unsigned core = 0; core < 32; ++core) {
            auto expected = replay<false>(core, blocks, false);
            if (blocks == 6) {
                for (size_t i = 1; i < expected.size(); ++i) {
                    auto [phase, task] = expected[i];
                    if (phase == Phase::kLinear2 && task < 20) {
                        assert(expected[i-1].first == Phase::kLinear1 && expected[i-1].second / 18 >= 4);
                        std::swap(expected[i-1], expected[i]);
                        ++swaps;
                    }
                }
            }
            assert(expected == replay<true>(core, blocks, false));
            std::vector<Task> weights;
            for (auto t : expected)
                if (t.first == Phase::kLinear1 || t.first == Phase::kLinear2)
                    weights.push_back(t);
            assert(weights == replay<true>(core, blocks, true));
        }
        assert(swaps == (blocks == 6 ? 20u : 0u));
    }
    // Prefix publication and the final cursor must agree even with empty
    // experts, partial early metadata and more than one block per expert.
    std::vector<uint8_t> gm(workspace.expert_src_m_stride.offset);
    for (uint32_t rank : {0u, 1u, 62u, 63u}) {
        for (uint32_t mask = 0; mask < 64; ++mask) {
            const auto rows = [mask](unsigned e) { return mask & (1u << e) ? (e == 4 ? 270u : 32u) : 0u; };
            for (unsigned e = 0; e < 6; ++e) {
                *workspace.expert_src_m_end.get_ptr(gm.data(), e * workspace.config.src_m_end_gm_stride + 63) = rows(e);
                *workspace.progress.metadata_ready.get_ptr(gm.data(), e) = 0;
            }
            sched::ExpertCursor<workspace, true, true> early{.rank_idx = rank}, full{.rank_idx = rank};
            uint32_t block = 0;
            for (uint32_t visit = 0; visit < 6; ++visit) {
                uint32_t e = (visit + (rank % 2) * 3) % 6;
                assert(early.advance_to(gm.data(), block, nullptr, true) == 0);
                *workspace.progress.metadata_ready.get_ptr(gm.data(), e) = 1;
                uint32_t total = 0;
                while (total < rows(e)) {
                    uint32_t begin;
                    const auto m = early.advance_to(gm.data(), block, &begin, true);
                    assert(m > 0 && begin == total);
                    assert(full.advance_to(gm.data(), block) == m);
                    assert(full.local_expert_idx == e && early.local_expert_idx == e);
                    total += m;
                    ++block;
                }
                assert(total == rows(e));
            }
            assert(early.advance_to(gm.data(), block, nullptr, true) == 0);
        }
    }
}
