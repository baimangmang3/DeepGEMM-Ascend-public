import ast
import os
import re
import shutil
import setuptools
import subprocess
import sys
import tempfile
import torch
from pathlib import Path
from setuptools import find_packages
from setuptools.command.build_py import build_py
from torch.utils.cpp_extension import CppExtension, BuildExtension
from scripts.pod_package import (
    API_HEADERS, kernel_headers, package_initializer, prune_package, stage_native_sources,
)


DG_SKIP_BUILD = int(os.getenv('DG_SKIP_BUILD', '0')) == 1
DG_USE_LOCAL_VERSION = int(os.getenv('DG_USE_LOCAL_VERSION', '1')) == 1
# Keep the distribution name consistent across metadata and wheel builds.
BUILD_FULL = int(os.getenv('DG_BUILD_FULL', '0')) == 1
PACKAGE_NAME = 'deep_gemm' if BUILD_FULL else 'deep_gemm_pod'
# Development builds always compile the complete API for the source tree.
POD_WHEEL = not BUILD_FULL and 'bdist_wheel' in sys.argv
BUILD_BASE = 'build/full' if BUILD_FULL else ('build/pod-wheel' if POD_WHEEL else 'build/pod')
persistent_env_names = (
    'DG_JIT_CACHE_DIR',
    'DG_JIT_DEBUG',
    'DG_JIT_DUMP_ASM',
    'DG_JIT_KERNEL_DEBUG_INFO',
    'DG_JIT_LAUNCH_TIMEOUT',
    'DG_JIT_PRINT_COMPILER_COMMAND',
    'DG_JIT_PRINT_LOAD_TIME',
)

# Ascend toolkit discovery
ASCEND_HOME = os.environ.get('ASCEND_HOME_PATH',
    os.environ.get('ASCEND_TOOLKIT_HOME', '/usr/local/Ascend/ascend-toolkit/latest'))

# torch_npu paths
import torch_npu
TORCH_NPU_DIR = os.path.dirname(torch_npu.__file__)

# Compiler flags
cxx_flags = [
    '-std=c++20', '-O3', '-g1', '-fPIC', '-Wno-psabi', '-Wno-deprecated-declarations',
    '-fvisibility=hidden', '-fno-gnu-unique',
    f'-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}'
]

# Sources
current_dir = os.path.dirname(os.path.realpath(__file__))
sources = [ 'csrc/python_api.cpp' ]
POD_HEADERS = ['include/' + name for name in kernel_headers(Path(current_dir) / 'deep_gemm/include')]
build_include_dirs = [
    f'{ASCEND_HOME}/include',
    f'{TORCH_NPU_DIR}/include',
    f'{TORCH_NPU_DIR}/include/third_party/acl/inc',

    os.path.join(current_dir, 'deep_gemm/include'),
    os.path.join(current_dir, 'third-party/deep-jit/include'),
    os.path.join(current_dir, 'third-party/magic_enum/include'),
]
build_libraries = ['ascendcl', 'hccl_fwk', 'hccl', 'hcomm', 'torch_npu', 'opapi', 'dl']
build_library_dirs = [
    f'{ASCEND_HOME}/lib64',
    f'{TORCH_NPU_DIR}/lib',
]


def get_package_version():
    with open(Path(current_dir) / 'deep_gemm' / '__init__.py', 'r') as f:
        version_match = re.search(r'^__version__\s*=\s*(.*)$', f.read(), re.MULTILINE)
    public_version = ast.literal_eval(version_match.group(1))

    revision = ''
    if DG_USE_LOCAL_VERSION:
        # noinspection PyBroadException
        try:
            status_cmd = ['git', 'status', '--porcelain']
            status_output = subprocess.check_output(status_cmd).decode('ascii').strip()
            if status_output:
                print(f'Warning: Git working directory is not clean. Uncommitted changes:\n{status_output}')
                assert False, 'Git working directory is not clean'

            cmd = ['git', 'rev-parse', '--short', 'HEAD']
            revision = '+' + subprocess.check_output(cmd).decode('ascii').rstrip()
        except Exception:
            revision = '+local'
    return f'{public_version}{revision}'


def get_ext_modules():
    if DG_SKIP_BUILD:
        return []

    return [CppExtension(name=f'{PACKAGE_NAME}._C',
                         sources=sources,
                         depends=['deep_gemm/include/deep_gemm/mega_moe_timer.hpp'],
                         include_dirs=build_include_dirs,
                         libraries=build_libraries,
                         library_dirs=build_library_dirs,
                         # Keep POD host types/state separate
                         # when the original deep_gemm wheel is also installed.
                         define_macros=[] if BUILD_FULL else [('deep_gemm', PACKAGE_NAME + '_host')],
                         extra_compile_args=cxx_flags,
                         extra_link_args=['-Wl,-Bsymbolic'])]


class CustomBuildPy(build_py):
    def run(self):
        build_py.run(self)
        self.generate_default_envs()
        self.generate_pyi_file()
        if not POD_WHEEL:
            return
        package_dir = Path(self.build_lib) / PACKAGE_NAME
        native_names = {node.name for node in ast.parse((package_dir / '_C.pyi').read_text()).body
                        if isinstance(node, ast.FunctionDef)}
        source = (Path(current_dir) / 'deep_gemm/__init__.py').read_text(encoding='utf-8')
        (package_dir / '__init__.py').write_text(package_initializer(source, native_names), encoding='utf-8')
        allowed = set(POD_HEADERS) | {'__init__.py', 'envs.py', '_C.pyi'}
        allowed.update('mega/' + path.name for path in (Path(current_dir) / 'deep_gemm/mega').glob('*.py'))
        prune_package(package_dir, allowed)

    def find_package_modules(self, package, package_dir):
        modules = super().find_package_modules(package, package_dir)
        return [item for item in modules
                if not POD_WHEEL or package != PACKAGE_NAME or item[1] == '__init__']

    def generate_pyi_file(self):
        from scripts.generate_pyi import generate_pyi_file

        if not POD_WHEEL:
            generate_pyi_file(name='_C', root=Path(current_dir) / 'csrc/apis',
                              output_dir=Path(current_dir) / 'stubs')
            shutil.copy2(Path(current_dir) / 'stubs/_C.pyi', Path(self.build_lib) / PACKAGE_NAME / '_C.pyi')
            return

        staged = stage_native_sources(current_dir, self.get_finalized_command('build').build_base, PACKAGE_NAME)
        with tempfile.TemporaryDirectory(prefix='pod-api-') as temporary:
            for name in API_HEADERS:
                shutil.copy2(staged / 'apis' / name, Path(temporary) / name)
            generate_pyi_file(name='_C', root=temporary,
                              output_dir=Path(self.build_lib) / PACKAGE_NAME)

    def generate_default_envs(self):
        code = '# Pre-installed environment variables\n'
        code += 'persistent_envs = dict()\n'
        for name in persistent_env_names:
            code += f"persistent_envs['{name}'] = '{os.environ[name]}'\n" if name in os.environ else ''

        envs_dir = os.path.join(self.build_lib, PACKAGE_NAME)
        os.makedirs(envs_dir, exist_ok=True)
        with open(os.path.join(envs_dir, 'envs.py'), 'w') as f:
            f.write(code)


class CustomBuildExt(BuildExtension):
    def run(self):
        if POD_WHEEL and self.extensions:
            staged = stage_native_sources(current_dir, self.get_finalized_command('build').build_base, PACKAGE_NAME)
            for extension in self.extensions:
                extension.sources = [str(staged / 'python_api.cpp')]
        super().run()


if __name__ == '__main__':
    # noinspection PyTypeChecker
    setuptools.setup(
        name=PACKAGE_NAME,
        version=get_package_version(),
        # Map the existing source tree to the installed name without moving it.
        packages=([PACKAGE_NAME, PACKAGE_NAME + '.mega'] if POD_WHEEL else
                  [PACKAGE_NAME + name[len('deep_gemm'):]
                   for name in find_packages(include=['deep_gemm', 'deep_gemm.*'])]),
        package_dir={PACKAGE_NAME: 'deep_gemm'},
        install_requires=['tilelang'] if BUILD_FULL else [],
        package_data={
            PACKAGE_NAME: POD_HEADERS if POD_WHEEL else ['include/**/*'],
        },
        ext_modules=get_ext_modules(),
        zip_safe=False,
        options={'build': {'build_base': BUILD_BASE}},
        cmdclass={
            'build_py': CustomBuildPy,
            'build_ext': CustomBuildExt,
        },
    )
