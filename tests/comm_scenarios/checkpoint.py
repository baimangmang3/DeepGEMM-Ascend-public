"""Durable JSONL checkpoints for the test runner; no device dependencies."""
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import warnings

VERSION = 1


def source_signature(test_root=None):
    root = Path(test_root) if test_root is not None else Path(__file__).resolve().parent
    files = [root / name for name in ('run.py', 'cases.py', 'build.py', 'clock_align.py', 'checkpoint.py')]
    files += [root / 'native/extension.cpp']
    files += sorted((root / 'native/include').rglob('*.hpp'))
    repo = root.parents[1]
    files += sorted((repo / 'deep_gemm/include').rglob('*.hpp'))
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(repo).as_posix().encode() + b'\0')
        digest.update(path.read_bytes().replace(b'\r\n', b'\n') + b'\0')
    return digest.hexdigest()


def case_key(case, warmup, samples, signature):
    fields = asdict(case) if not isinstance(case, dict) else case
    data = dict(version=VERSION, case=fields, warmup=warmup, samples=samples, code=signature)
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def append_result(path, receipt):
    data = (json.dumps(receipt, allow_nan=False) + '\n').encode('utf-8')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('ab') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def completed_cases(path, signature):
    """Use complete passing records; preserve a torn final write before repair."""
    path = Path(path)
    completed = set()
    if not path.exists():
        return completed
    with path.open('r+b') as stream:
        line_number = 0
        while True:
            offset = stream.tell()
            raw = stream.readline()
            if not raw:
                break
            line_number += 1
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
            except (ValueError, UnicodeDecodeError) as error:
                if raw.endswith(b'\n'):
                    raise ValueError(f'{path}:{line_number}: invalid JSONL record') from error
                with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + '.partial-', delete=False) as backup:
                    backup.write(raw)
                    backup.flush()
                    os.fsync(backup.fileno())
                stream.seek(offset)
                stream.truncate()
                stream.flush()
                os.fsync(stream.fileno())
                warnings.warn(f'Recovered interrupted final record in {path}; saved tail to {backup.name}', stacklevel=2)
                break
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{line_number}: expected a result object')
            if not raw.endswith(b'\n'):
                stream.write(b'\n')
                stream.flush()
                os.fsync(stream.fileno())
            checkpoint = row.get('checkpoint', {})
            if not isinstance(checkpoint, dict) or checkpoint.get('version') != VERSION or checkpoint.get('code') != signature:
                continue
            case = row.get('case')
            if not isinstance(case, dict):
                continue
            key = case_key(case, row.get('warmup'), row.get('samples'), signature)
            if checkpoint.get('key') != key:
                continue
            completed.discard(key)
            times = row.get('rank_us')
            samples = row.get('samples')
            if (row.get('status') == 'passed' and isinstance(samples, int) and samples > 0
                    and isinstance(times, list) and len(times) == case.get('world')
                    and all(isinstance(values, list) and len(values) == samples
                            and all(isinstance(t, (int, float)) and math.isfinite(t) and t > 0 for t in values)
                            for values in times)):
                completed.add(key)
    return completed
