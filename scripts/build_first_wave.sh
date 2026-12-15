#!/usr/bin/env bash
# Called in a fresh per-node source directory after sourcing the CANN environment.
set -eo pipefail
python=$1
toolchain=${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/ascend-toolkit/latest}}/tools/hcc/bin/$(uname -m)-target-linux-gnu
if [[ -z ${CXX:-} && -x "$toolchain-g++" ]] && ! c++ -std=c++20 -E -x c++ - >/dev/null 2>&1 <<< '#include <format>'; then
    export CXX="$toolchain-g++" CC="${CC:-$toolchain-gcc}"
    if [[ -f /usr/include/elfutils/libdwfl.h ]]; then
        export CPATH="${CPATH:+$CPATH:}/usr/include"
    fi
fi
mkdir -p "$DG_JIT_CACHE_DIR"
DG_SKIP_BUILD=0 DG_USE_LOCAL_VERSION=0 "$python" setup.py build_ext --build-lib build/native
cp build/native/deep_gemm_pod/_C*.so deep_gemm/
"$python" -c 'from pathlib import Path
import deep_gemm, torch, torch_npu
assert Path(deep_gemm._C.__file__).resolve().parent == Path.cwd() / "deep_gemm"
assert torch.npu.device_count() >= 8
print(deep_gemm._C.__file__, torch.__version__, torch_npu.__version__)'
