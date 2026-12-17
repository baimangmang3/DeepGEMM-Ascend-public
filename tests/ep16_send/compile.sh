#!/usr/bin/env bash
set -eu

# Build the EP16 extension in a task-local overlay. The repository's production
# sources remain unchanged; native EP16 additions are applied from this test directory.
repo_root=$(cd "$(dirname "$0")/../.." && pwd)
caller_pwd=$PWD
sdk=${ASCEND_HOME_PATH:?source CANN set_env.sh first}
build_root=${EP16_TEST_ROOT:-"$repo_root/tests/ep16_send/.build"}
source_root="$build_root/source"
site_root="$build_root/site"
if [ -e "$source_root" ]; then
    echo "Refusing to reuse existing EP16 overlay: $source_root" >&2
    exit 1
fi
mkdir -p "$build_root"
git -C "$repo_root" archive --format=tar HEAD | tar -xf - -C "$build_root"
git -C "$repo_root" apply "$repo_root/tests/ep16_send/native/ep16_send.patch"
python3 -m pip install --disable-pip-version-check --no-deps --target "$site_root" \
    "$repo_root"/tests/ep16_send/vendor/tilexr/tilexr-*.whl >/dev/null
export EP16_TEST_ROOT="$build_root"
export PYTHONPATH="$source_root:$site_root${PYTHONPATH:+:$PYTHONPATH}"
cd "$source_root"
export DG_USE_LOCAL_VERSION=0
export MAX_JOBS=${MAX_JOBS:-1}
toolchain="$sdk/tools/hcc/bin/$(uname -m)-target-linux-gnu"
export CXX="${CXX:-$toolchain-g++}" CC="${CC:-$toolchain-gcc}"
python3 setup.py build_ext --inplace
cd "$caller_pwd"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for profile in true false; do
    cat >"$tmp/check.asc" <<SRC
#include <deep_gemm/ep16_send.hpp>
static void __instantiate() {
    auto p = reinterpret_cast<void*>(&deep_gemm::ep16_send::run<$profile>);
}
SRC
    "$sdk/bin/bisheng" -O2 --npu-arch=dav-3510 --cce-aicore-only -std=c++20 \
        --cce-disable-vf-stack-reserved-ubuf -mllvm -cce-aicore-dcpreload-args=false \
        -I"$source_root/deep_gemm/include" -I"$sdk/$(uname -m)-linux/asc/include/adv_api" \
        "$tmp/check.asc" -o "$tmp/check.rel.o"
    "$sdk/bin/ld.lld" -m aicorelinux -Ttext 0 --no-mmap-output-file -o "$tmp/check.o" "$tmp/check.rel.o"
    readelf -Ws "$tmp/check.o" | grep 'ep16_send.*run'
done
