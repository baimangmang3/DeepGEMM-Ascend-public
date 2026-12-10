#!/usr/bin/env python3
"""Check installed native packages in every import order, in fresh processes."""
import argparse
import itertools
from pathlib import Path
import subprocess
import sys
import zipfile

PACKAGES = ('deep_gemm', 'deep_gemm_mega_mhc', 'deep_gemm_mega_moe')


def check_wheels(paths):
    owners = {}
    for path in paths:
        with zipfile.ZipFile(path) as wheel:
            for name in wheel.namelist():
                if name.endswith('/') or '.dist-info/' in name:
                    continue
                if name in owners:
                    raise AssertionError(f'Install collision: {name}: {owners[name]} and {path}')
                owners[name] = path
    print(f'PASS: no file overlap across {len(paths)} wheels', flush=True)


def check_import_order(order):
    import importlib
    import inspect
    import torch
    import torch_npu
    modules = {}
    for name in order:
        modules[name] = importlib.import_module(name)
    full, mhc, moe = (modules[name] for name in PACKAGES)
    assert not torch_npu.npu.is_initialized(), 'Import unexpectedly initialized the NPU'
    assert full._C is not mhc._C and mhc._C is not moe._C
    assert hasattr(full, 'fp8_fp4_gemm_nt') and hasattr(full, 'bf16_gemm_nt')
    assert hasattr(full, 'mega_mhc') and hasattr(full, 'fp8_fp4_mega_moe')
    assert not hasattr(mhc._C, 'fp8_fp4_mega_moe')
    assert not hasattr(moe._C, 'mega_mhc')
    assert not hasattr(moe._C, 'bf16_gemm_nt')
    assert full._C.SymmBuffer is not moe._C.SymmBuffer
    assert mhc.mega_mhc.__doc__.splitlines()[0] == full.mega_mhc.__doc__.splitlines()[0]
    # This branch extends the upstream MoE signature. All upstream parameters
    # retain their order/kind/default; branch-specific options are additive.
    baseline = inspect.signature(full.fp8_fp4_mega_moe).parameters
    standalone = inspect.signature(moe.fp8_fp4_mega_moe).parameters
    for name, parameter in baseline.items():
        assert name in standalone, name
        actual = standalone[name]
        assert parameter.kind == actual.kind and parameter.default == actual.default, name
    for owner in (full, mhc, moe):
        owner.use_deterministic_algorithms(False)
    for owner in (full, mhc, moe):
        owner.use_deterministic_algorithms(True)
        for other in (full, mhc, moe):
            assert other.get_deterministic_algorithms() == (other is owner), 'Shared runtime state'
        owner.use_deterministic_algorithms(False)
    print('PASS:', ', '.join(order), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wheels', type=Path, nargs='*', default=[])
    parser.add_argument('--order', nargs=3, choices=PACKAGES)
    args = parser.parse_args()
    if args.order:
        check_import_order(args.order)
        return
    if args.wheels:
        check_wheels(args.wheels)
    for order in itertools.permutations(PACKAGES):
        subprocess.run([sys.executable, str(Path(__file__).resolve()), '--order', *order], check=True)


if __name__ == '__main__':
    main()
