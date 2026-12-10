"""Repack a POD wheel with validated DeepJIT cache binaries, without kernel sources.

Run on the wheel's Python/platform with torch and torch_npu installed. The input
wheel must be built from this branch. Warm it up using the intended workload first.
"""
import argparse
import ast
import base64
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import re
import tempfile
import zipfile


PACKAGE = 'deep_gemm_pod'
REMOVED_DIRS = ('include', 'csrc', 'testing', 'tilelang_ops', '_precompiled')


def load_extension(root):
    import torch  # Load dependent shared libraries before the extension.
    import torch_npu
    extensions = list((root / PACKAGE).glob('_C.*.so'))
    if len(extensions) != 1:
        raise ValueError('Expected exactly one native _C extension in the input wheel')
    spec = importlib.util.spec_from_file_location('_C', extensions[0])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, '_inspect_jit_cache'):
        raise ValueError('Rebuild the source wheel from this branch before packing its cache')
    return module


def compiler_flags(options):
    if options['debug_info']:
        raise ValueError('Cache with debug_info may embed source; warm up without JIT debug info')
    return ([f"-O{options['optimize_level']}", f"--npu-arch=dav-{options['arch']}"]
            + (options['bisheng_flags'] or []) + options['extra_bisheng_flags'])


def collect_cache(cache_root, root, native):
    init = (root / PACKAGE / '__init__.py').read_text(encoding='utf-8')
    version = ast.literal_eval(re.search(r'^__version__\s*=\s*(.*)$', init, re.M)[1])
    signature = f'{PACKAGE}:{version}'
    include = root / PACKAGE / 'include'
    # Save every header hash so even an uncached operator gets a cache-miss error
    # instead of trying to open a header removed from the binary wheel.
    source = ''.join(f'#include <{p.relative_to(include).as_posix()}>\n'
                     for p in sorted((include / 'deep_gemm').rglob('*.hpp')))
    _, header_hashes = native._inspect_jit_cache(str(include), source, '', '', '', [], [])
    binaries, entries = {}, []
    for entry in sorted((cache_root / 'cache').iterdir()):
        if not entry.is_dir() or not (entry / '.committed').is_file():
            continue
        if not re.fullmatch(r'[A-Za-z0-9_]+\.[0-9a-f]{32}', entry.name):
            raise ValueError(f'Invalid cache entry name: {entry.name}')
        meta = json.loads((entry / 'meta.json').read_text(encoding='utf-8'))
        if meta['config']['extra_signature'] != signature:
            continue  # A shared cache may also contain the original deep_gemm package.
        if meta['config']['include_prefixes'] != ['deep_gemm/']:
            raise ValueError(f'Unexpected header parser configuration: {entry.name}')
        options, compiler = meta['compiler_options'], meta['compiler_info']
        flags = compiler_flags(options)
        linker_flags = (options['linker_flags'] or []) + options['extra_linker_flags']
        key, _ = native._inspect_jit_cache(
            str(include), (entry / 'kernel.asc').read_text(encoding='utf-8'), signature,
            compiler['version'], compiler['linker_version'], flags, linker_flags)
        if key != entry.name.rsplit('.', 1)[1]:
            raise ValueError(f'Stale or incompatible cache: {entry.name}; warm up this wheel again')
        binary = (entry / 'kernel.o').read_bytes()
        if not binary.startswith(b'\x7fELF'):
            raise ValueError(f'Not an ELF binary: {entry.name}')
        binaries[f'{PACKAGE}/_precompiled/cache/{entry.name}/kernel.o'] = binary
        entries.append({'entry': entry.name, 'arch': options['arch'],
                        'sha256': hashlib.sha256(binary).hexdigest(),
                        'compiler_version': compiler['version'],
                        'linker_version': compiler['linker_version']})
    if not entries:
        raise ValueError('No compatible POD cache entries found; warm up the source wheel first')
    return binaries, {'format_version': 1, 'signature': signature,
                      'header_hashes': header_hashes, 'entries': entries,
                      'unsupported': ['TileLang tf32_hc_prenorm_gemm', 'uncached configurations']}


def repack(wheel, cache_root, output_dir):
    parts = wheel.name.split('-')
    if len(parts) != 5 or parts[0] != PACKAGE or not wheel.name.endswith('.whl'):
        raise ValueError('Expected an ordinary deep_gemm_pod wheel without a build tag')
    output = output_dir / '-'.join(parts[:2] + ['1cached'] + parts[2:])
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    with tempfile.TemporaryDirectory(prefix='pod-wheel-') as temporary:
        root = Path(temporary)
        with zipfile.ZipFile(wheel) as archive:
            archive.extractall(root)
            payload = {name: archive.read(name) for name in archive.namelist() if not name.endswith('/')}
        native = load_extension(root)
        binaries, manifest = collect_cache(cache_root, root, native)
        manifest['input_wheel_sha256'] = hashlib.sha256(wheel.read_bytes()).hexdigest()
        for name in list(payload):
            if any(name.startswith(f'{PACKAGE}/{directory}/') for directory in REMOVED_DIRS):
                del payload[name]
            elif name.endswith(('/RECORD', '/RECORD.jws', '/RECORD.p7s')):
                del payload[name]
        dist_info = next(name.rsplit('/', 1)[0] for name in payload if name.endswith('.dist-info/WHEEL'))
        payload[dist_info + '/WHEEL'] = payload[dist_info + '/WHEEL'].rstrip(b'\n') + b'\nBuild: 1cached\n'
        metadata = payload[dist_info + '/METADATA'].decode('utf-8')
        metadata = re.sub(r'^Requires-Dist: tilelang[^\n]*\n', '', metadata, flags=re.M)
        payload[dist_info + '/METADATA'] = metadata.encode('utf-8')
        payload.update(binaries)
        payload[f'{PACKAGE}/_precompiled/manifest.json'] = (json.dumps(manifest, indent=2) + '\n').encode()
        record = io.StringIO(newline='')
        writer = csv.writer(record, lineterminator='\n')
        for name, data in sorted(payload.items()):
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode()
            writer.writerow((name, 'sha256=' + digest, len(data)))
        record_path = dist_info + '/RECORD'
        writer.writerow((record_path, '', ''))
        payload[record_path] = record.getvalue().encode()
        output_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
            for name, data in sorted(payload.items()):
                archive.writestr(name, data)
    print(f'{output}: {len(binaries)} device binaries; no C++/Ascend/TileLang kernel sources')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('wheel', type=Path, help='Source wheel built from this branch')
    parser.add_argument('--cache-dir', required=True, type=Path, help='DG_JIT_CACHE_DIR used during warmup')
    parser.add_argument('--output-dir', type=Path, default=Path('dist/cached'))
    args = parser.parse_args()
    repack(args.wheel.resolve(), args.cache_dir.resolve(), args.output_dir.resolve())
