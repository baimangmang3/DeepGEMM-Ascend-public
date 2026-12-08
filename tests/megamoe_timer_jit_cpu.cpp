/* 用实际 DeepJIT Parser 检查所有传递头，包含预处理条件内的 SDK include。 */
#include <cassert>
#include <deep_jit/utils/parser.hpp>

int main(int argc, char** argv) {
    assert(argc == 2);
    deep_jit::Parser parser({argv[1]}, {"deep_gemm/", "tilexr/"});
    const auto hash = parser.parse_includes_into_hash("deep_gemm/mega_moe.hpp");
    assert(!hash.empty());
    for (const auto* header : {"types.h", "device/recorder.h", "device/direct_writer.h",
                               "device/detail/lane_writer.h"})
        assert(parser.cache.contains(std::string("tilexr/profiling/") + header));
}
