#!/usr/bin/env python3
"""CPU tests and standalone Ascend950 compilation. Does not initialize an NPU."""
import argparse
import itertools
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sdk', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--worlds', type=int, nargs='+', default=[2, 8, 64],
                        help='rank template sizes to compile, including the two-rank probe')
    args = parser.parse_args()
    if any(not 2 <= world <= 64 for world in args.worlds):
        parser.error('worlds must be in [2, 64]')
    repo = Path(__file__).resolve().parents[2]
    sdk = args.sdk.resolve()
    compiler = sdk / 'bin/bisheng'
    if not compiler.is_file():
        parser.error('SDK bin/bisheng unavailable')
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output.resolve()
    subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests/comm_scenarios', '-p', 'test_*.py'],
                   cwd=repo, check=True)
    cpu_test = output / 'descriptor_cpu'
    subprocess.run(['c++', '-std=c++17', '-Wall', '-Wextra', '-Werror', '-I', str(repo / 'tests/comm_scenarios/native/include'), '-I', str(repo / 'deep_gemm/include'),
                    str(repo / 'tests/comm_scenarios/native/descriptor_cpu.cpp'), '-o', str(cpu_test)], check=True)
    subprocess.run([str(cpu_test)], check=True)
    includes = [repo / 'tests/comm_scenarios/native/include', repo / 'deep_gemm/include', sdk / 'include']
    for arch in ('aarch64-linux', 'x86_64-linux'):
        for rel in ('asc/include/adv_api', 'include/ascendc/include/adv_api'):
            path = sdk / arch / rel
            if path.is_dir():
                includes.append(path)
    sources = []
    for world, read, builder in itertools.product(args.worlds, (False, True), range(3)):
        name = f'world{world}-read{int(read)}-builder{builder}'
        sources.append((name, '#include <comm_scenario_test/kernel.hpp>\n'
                        'static void __instantiate() {\n'
                        f'  auto p = reinterpret_cast<void*>(&comm_scenario_test::run<{world}, {str(read).lower()}, {builder}>);\n'
                        '}\n'))
    for name in ('clock_sync_impl', 'clock_sleep_until_impl'):
        sources.append((name, '#include <comm_scenario_test/clock_kernel.hpp>\n'
                        'static void __instantiate() {\n'
                        f'  auto p = reinterpret_cast<void*>(&comm_scenario_test::clock_align::{name}<>);\n'
                        '}\n'))
    for name, code in sources:
        source = output / f'{name}.asc'
        source.write_text(code)
        cmd = [str(compiler), '-O2', '--npu-arch=dav-3510', '--cce-aicore-only', '-std=c++17',
               '-mllvm', '-enable-hiipu-vf-loop-unroll', '-mllvm', '-cce-aicore-dcpreload-args=false',
               '--cce-disable-vf-stack-reserved-ubuf']
        for path in includes:
            cmd += ['-I', str(path)]
        cmd += [str(source), '-o', str(output / f'{name}.rel.o')]
        subprocess.run(cmd, check=True, timeout=180)
        print(f'COMPILED {name}', flush=True)


if __name__ == '__main__':
    main()
