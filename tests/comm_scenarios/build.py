#!/usr/bin/env python3
"""Build/load only the isolated test extension; never build deep_gemm._C."""
from functools import lru_cache
import hashlib
import os
from pathlib import Path

TEST_ROOT = Path(__file__).resolve().parent
REPO_ROOT = TEST_ROOT.parents[1]
MODULE_NAME = '_comm_scenarios_test'


def build_spec(sdk, torch_npu_root):
    sdk, torch_npu_root = Path(sdk).resolve(), Path(torch_npu_root).resolve()
    return dict(
        name=MODULE_NAME,
        sources=[str(TEST_ROOT / 'native/extension.cpp')],
        build_directory=str(TEST_ROOT / 'build/host'),
        extra_include_paths=[str(p) for p in (
            TEST_ROOT / 'native/include', REPO_ROOT / 'deep_gemm/include',
            REPO_ROOT / 'third-party/deep-jit/include', sdk / 'include',
            torch_npu_root / 'include', torch_npu_root / 'include/third_party/acl/inc')],
        extra_cflags=['-std=c++20', '-O2', '-g1', '-fvisibility=hidden', '-Wno-psabi'],
        extra_ldflags=[f'-L{sdk / "lib64"}', f'-L{torch_npu_root / "lib"}',
                       f'-Wl,-rpath,{sdk / "lib64"}', f'-Wl,-rpath,{torch_npu_root / "lib"}',
                       '-Wl,-Bsymbolic', '-lascendcl', '-lhccl_fwk', '-lhccl',
                       '-lhcomm', '-ltorch_npu', '-lopapi', '-ldl'],
    )


@lru_cache(maxsize=1)
def load_backend():
    # Runtime dependencies are imported only for explicit build/device actions.
    import torch_npu
    from torch.utils.cpp_extension import load

    sdk = os.environ.get('ASCEND_HOME_PATH', os.environ.get(
        'ASCEND_TOOLKIT_HOME', '/usr/local/Ascend/ascend-toolkit/latest'))
    spec = build_spec(sdk, Path(torch_npu.__file__).parent)
    Path(spec['build_directory']).mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('COMM_SCENARIO_TEST_JIT_CACHE_DIR', str(TEST_ROOT / 'build/jit'))
    module = load(**spec, verbose=os.environ.get('COMM_SCENARIO_TEST_BUILD_VERBOSE') == '1')
    signature = hashlib.sha256()
    for path in sorted((TEST_ROOT / 'native').rglob('*')):
        if path.is_file():
            signature.update(str(path.relative_to(TEST_ROOT)).encode())
            signature.update(path.read_bytes())
    module.init(str(REPO_ROOT), str(TEST_ROOT), signature.hexdigest())
    return module


def allocate_buffer(rank, world, comm_name, num_bytes):
    # Use only the repository's already-existing public buffer API. The Tensor
    # retains its native registration lease when wrapped by the test extension.
    from deep_gemm import _C as native
    owner = native.SymmBuffer(rank, world, comm_name, num_bytes)
    return load_backend().ScenarioBuffer(rank, comm_name, owner.buffer, owner.buffer_ptrs)


if __name__ == '__main__':
    module = load_backend()
    print(f'Built isolated test extension: {module.__file__}')
