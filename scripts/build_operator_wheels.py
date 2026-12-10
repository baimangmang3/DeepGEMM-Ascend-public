#!/usr/bin/env python3
"""Build isolated, independently installable MegaMoE/MegaMHC wheels."""
import argparse
import ast
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
COMPONENTS = ('mega_mhc', 'mega_moe')


def stage(component, destination, root=ROOT):
    if component not in COMPONENTS:
        raise ValueError(f'Unknown component: {component}')
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    package = f'deep_gemm_{component}'
    package_dir = destination / package
    package_dir.mkdir()
    version = ast.literal_eval(re.search(
        r'^__version__\s*=\s*(.*)$', (root / 'deep_gemm/__init__.py').read_text(), re.M).group(1))
    # Build from a fresh tree: neither the full wheel nor the other component's
    # build/egg-info files can leak into this wheel.
    shutil.copytree(root / 'csrc', destination / 'csrc')
    shutil.copytree(root / 'deep_gemm/include', package_dir / 'include')
    for dependency in ('deep-jit', 'magic_enum'):
        source = root / 'third-party' / dependency / 'include'
        if not source.is_dir():
            raise RuntimeError(f'Missing {source}; run git submodule update --init --recursive')
        shutil.copytree(source, destination / 'third-party' / dependency / 'include')
    for name in ('LICENSE',):
        if (root / name).is_file():
            shutil.copy2(root / name, destination / name)
    if component == 'mega_moe':
        shutil.copytree(root / 'deep_gemm/mega', package_dir / 'mega',
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        exports = 'from .mega import SymmBuffer, transform_weights_for_mega_moe, fp8_fp4_mega_moe\n'
    else:
        exports = 'from ._C import mega_mhc\n'
    initializer = (root / 'packaging/operators/init.py.in').read_text()
    initializer = initializer.replace('@VERSION@', version).replace('@PACKAGE@', package)
    (package_dir / '__init__.py').write_text(initializer.rstrip() + '\n\n' + exports)
    # Preserve the same build-time environment defaults as the complete package.
    names = ('DG_JIT_CACHE_DIR', 'DG_JIT_DEBUG', 'DG_JIT_DUMP_ASM',
             'DG_JIT_KERNEL_DEBUG_INFO', 'DG_JIT_LAUNCH_TIMEOUT',
             'DG_JIT_PRINT_COMPILER_COMMAND', 'DG_JIT_PRINT_LOAD_TIME')
    (package_dir / 'envs.py').write_text(
        'persistent_envs = ' + repr({k: os.environ[k] for k in names if k in os.environ}) + '\n')
    entry = (root / 'packaging/operators/python_api.cpp.in').read_text()
    (destination / 'csrc/operator_python_api.cpp').write_text(entry.replace('@COMPONENT@', component))
    setup = (root / 'packaging/operators/setup.py.in').read_text()
    (destination / 'setup.py').write_text(setup.replace('@PACKAGE@', package).replace('@VERSION@', version))
    return package


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--component', choices=(*COMPONENTS, 'all'), default='all')
    parser.add_argument('--dist-dir', type=Path, default=ROOT / 'dist/operators')
    args = parser.parse_args()
    output = args.dist_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    components = COMPONENTS if args.component == 'all' else (args.component,)
    for component in components:
        with tempfile.TemporaryDirectory(prefix=f'dg-{component}-') as temporary:
            destination = Path(temporary) / 'source'
            stage(component, destination)
            subprocess.run([sys.executable, 'setup.py', 'bdist_wheel', '--dist-dir', str(output)],
                           cwd=destination, check=True)


if __name__ == '__main__':
    main()
