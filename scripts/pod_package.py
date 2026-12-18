"""Select only MegaMHC/MegaMoE runtime sources for the POD wheel."""
import ast
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
import re
import shutil


KERNEL_ROOTS = ('deep_gemm/mega_mhc.hpp', 'deep_gemm/mega_moe.hpp', 'deep_gemm/clock_align.hpp')
API_HEADERS = ('runtime.hpp', 'mega_mhc.hpp', 'mega_moe.hpp')
API_NAMESPACES = ('config', 'mega_mhc', 'mega_moe')


def stage_native_sources(source_root, build_root, package_name):
    """Filter build-directory copies; never rewrite repository entry points."""
    from scripts.generate_pyi import PARSER, Q_CALL, first_string, is_module_object, matches

    source_dir = Path(source_root) / 'csrc'
    staged = Path(build_root) / 'pod-sources/csrc'
    shutil.copytree(source_dir, staged, dirs_exist_ok=True)

    entry = (source_dir / 'python_api.cpp').read_text(encoding='utf-8')
    lines = []
    for line in entry.splitlines(keepends=True):
        include = re.match(r'\s*#include "apis/([^"]+)"', line)
        registration = re.match(r'\s*deep_gemm::(\w+)::register_apis\(m\);', line)
        if include and include[1] not in API_HEADERS:
            continue
        if registration and registration[1] not in API_NAMESPACES:
            continue
        lines.append(line)
    (staged / 'python_api.cpp').write_text(''.join(lines), encoding='utf-8')

    runtime = staged / 'apis/runtime.hpp'
    code = runtime.read_bytes()
    removals = []
    for match in matches(Q_CALL, PARSER.parse(code).root_node):
        if (match['method'][0].text == b'def' and is_module_object(match['object'][0])
                and first_string(match['args'][0]) == 'npu_sleep'):
            statement = match['args'][0].parent.parent
            if statement.type != 'expression_statement':
                raise ValueError('Unexpected npu_sleep binding syntax')
            removals.append((statement.start_byte, statement.end_byte))
    if len(removals) != 1:
        raise ValueError('Expected exactly one npu_sleep binding')
    for start, end in reversed(removals):
        code = code[:start] + code[end:]
    runtime.write_bytes(code)

    # Profilers report the device kernel symbol, so rename its JIT namespace too.
    jit_header = staged / 'jit/jit.hpp'
    source = jit_header.read_text(encoding='utf-8')
    anchor = '        auto jit_runtime = std::make_shared<AscendJIT>(config);'
    source = source.replace(anchor, anchor + '\n'
                            '        jit_runtime->default_compiler_options.extra_bisheng_flags.emplace_back(\n'
                            f'            "-Ddeep_gemm={package_name}");')
    jit_header.write_text(source, encoding='utf-8')
    return staged


def package_initializer(source, native_names):
    """Keep initialization and supported imports in the wheel's copy only."""
    statements = []
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name != 'get_library_root_path':
            continue
        if isinstance(node, ast.ImportFrom) and node.level:
            if node.module == '_C':
                node.names = [name for name in node.names if name.name in native_names]
            elif node.module is None:
                node.names = [name for name in node.names if name.name == '_C']
            elif node.module != 'mega':
                continue
            if node.names:
                statements.append(ast.unparse(node))
        else:
            statements.append(ast.get_source_segment(source, node))
    return '\n\n'.join(statements) + '\n'


def kernel_headers(include_root):
    """Follow local includes, including conditional URMA dependencies."""
    include_root = Path(include_root).resolve()
    pending = [include_root / name for name in KERNEL_ROOTS]
    selected = set()
    while pending:
        path = pending.pop().resolve()
        if not path.is_relative_to(include_root):
            raise ValueError(f'Header escapes include directory: {path}')
        name = path.relative_to(include_root).as_posix()
        if name in selected:
            continue
        source = path.read_text(encoding='utf-8')  # Missing dependencies fail the build.
        selected.add(name)
        source = re.sub(r'/\*.*?\*/|//[^\n]*', '', source, flags=re.S)
        for delimiter, target in re.findall(r'^\s*#\s*include\s*([<\"])([^>\"]+)[>\"]', source, re.M):
            if target.startswith('deep_gemm/'):
                pending.append(include_root / target)
            elif delimiter == '"':
                pending.append(path.parent / target)
    return sorted(selected)


def prune_package(package_root, allowed):
    """Remove stale full-package payloads when reusing a build directory."""
    package_root = Path(package_root)
    for path in package_root.rglob('*'):
        if path.is_file():
            name = path.relative_to(package_root).as_posix()
            native = '/' not in name and any(name == '_C' + suffix for suffix in EXTENSION_SUFFIXES)
            if name not in allowed and not native:
                path.unlink()
    for path in sorted(package_root.rglob('*'), reverse=True):
        if path.is_dir() and not any(path.iterdir()):
            path.rmdir()
