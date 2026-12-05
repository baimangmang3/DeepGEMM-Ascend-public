"""Launch the Flash LL benchmark from node 0 and collect every rank's results there."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
import os
from pathlib import Path
import runpy
import shlex
import signal
import subprocess
import sys
import time


HOSTS = ['141.61.54.180', '141.61.54.176', '141.61.54.172', '141.61.54.168',
         '141.61.54.220', '141.61.54.216', '141.61.54.212', '141.61.54.208']
SSH_OPTIONS = ['-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
               '-o', 'StrictHostKeyChecking=accept-new']


def shell(host, command, *, local):
    if local:
        return ['bash', '-lc', command]
    return ['ssh', *SSH_OPTIONS, host,
            shlex.join(['bash', '-lc', command])]


def code_shell(host, command, action, snapshot, *, local=False):
    if not local and os.environ.get('MEGAMOE_EP64_RESTRICTED_SSH') == '1':
        return ['ssh', *SSH_OPTIONS, host, shlex.join([f'ep64-code-{action}', snapshot.name])]
    return shell(host, command, local=local)


def prepare_code(args, output):
    repo = Path(args.repo)
    revision = subprocess.check_output(['git', '-C', args.repo, 'rev-parse', '--verify', 'HEAD^{commit}'],
                                       text=True).strip()
    package = shlex.join(['bash', str(repo / 'scripts/package_megamoe_run.sh'), args.repo, revision, args.python])
    if args.env_file:
        package = f'source {shlex.quote(args.env_file)} && {package}'
    log = output / 'package.log'
    print(f'Preparing {revision[:12]} on node 0; build log: {log}', flush=True)
    with log.open('w') as f:
        rc = subprocess.run(shell(args.hosts[0], package, local=True), stdout=f, stderr=subprocess.STDOUT).returncode
    if rc:
        raise RuntimeError(f'Could not package {revision} on node 0; see {log}')
    snapshot = Path(log.read_text().splitlines()[-1])
    archive = Path(f'{snapshot}.tar.gz')
    if snapshot.parent != repo / '.megamoe-runs/code' or not archive.is_file():
        raise RuntimeError(f'Missing packaged snapshot for {revision}; see {log}')

    def sync(host):
        target = shlex.quote(str(snapshot))
        probe = subprocess.run(code_shell(host, f'test -d {target}', 'exists', snapshot)).returncode
        if probe == 0:
            return host, 'cached'
        if probe != 1:
            raise RuntimeError(f'Could not check code on {host} (SSH exit {probe})')
        # Publish only a complete archive. Concurrent controllers may share this filesystem.
        install = '\n'.join(['set -eu', f'mkdir -p {shlex.quote(str(snapshot.parent))}',
                             f'tmp=$(mktemp -d {shlex.quote(str(snapshot.parent / ".receive.XXXXXXXX"))})',
                             """trap 'rm -rf -- "$tmp"' EXIT""", 'tar -xzf - -C "$tmp"',
                             f'mv -T "$tmp" {target} || test -d {target}'])
        with archive.open('rb') as f:
            subprocess.run(code_shell(host, install, 'receive', snapshot), stdin=f, check=True)
        return host, 'synced'

    with ThreadPoolExecutor(max_workers=len(args.hosts)) as pool:
        states = dict(pool.map(sync, args.hosts[1:]))
        # Catch a worker ABI/environment mismatch before any rank enters the collective.
        check_import = ('import pathlib, deep_gemm; '
                        'assert pathlib.Path(deep_gemm._C.__file__).resolve().parent == pathlib.Path.cwd() / "deep_gemm"')
        check = (f'cd {shlex.quote(str(snapshot))} && ' + 'export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" && '
                 + shlex.join([args.python, '-c', check_import]))
        if args.env_file:
            check = f'source {shlex.quote(args.env_file)} && {check}'

        def verify_node(item):
            node, host = item
            log = output / f'node{node:02d}_import.log'
            with log.open('w') as f:
                rc = subprocess.run(code_shell(host, check, 'import', snapshot, local=node == 0),
                                    stdout=f, stderr=subprocess.STDOUT).returncode
            if rc:
                raise RuntimeError(f'{host} could not import packaged DeepGEMM; see {log}')
        list(pool.map(verify_node, enumerate(args.hosts)))
    (output / 'code_sync.json').write_text(json.dumps(
        dict(commit=revision, snapshot=snapshot.name, nodes={args.hosts[0]: 'source', **states}), indent=2) + '\n')
    for host, state in states.items():
        print(f'{host}: {state} {revision[:12]}', flush=True)
    return snapshot


def flash_policy():
    source = Path(__file__).resolve().parents[1] / 'deep_gemm' / 'mega' / 'pod_union_policy.py'
    return runpy.run_path(str(source))['select_pod_union_flash_policy']


def configure_combine(args, parser):
    world = len(args.hosts) * args.num_processes
    args.ep64_flash_policy = args.combine_policy == 'auto' and world == 64
    if args.ep64_flash_policy and (len(args.hosts) != 8 or args.num_processes != 8):
        parser.error('EP64 Flash auto strategy requires eight hosts with eight devices each')
    if args.union_port_order is not None and (not args.ep64_flash_policy or len(set(args.union_port_order)) != 8):
        parser.error('--union-port-order needs EP64 Flash auto strategy and eight distinct physical ports')
    if args.ep64_flash_policy and args.union_port_order is None:
        select = flash_policy()
        if any(select(bs).union_sync for bs in args.num_tokens):
            parser.error('V5 needs --union-port-order in --hosts order; use --combine-policy mte for the full-exchange baseline')


def launch(args, output, code):
    # Stage by node even on shared filesystems. Pull from successful workers over SSH.
    jobs = {}
    stages = {}
    logs = []
    try:
        for node, host in enumerate(args.hosts):
            stage = (output / f'node{node:02d}' if node == 0 else
                     Path(args.repo) / '.megamoe-runs' / output.name / f'node{node:02d}')
            stages[node] = stage
            test = [args.python, 'tests/test_mega_moe.py', '--num-processes', str(args.num_processes),
                    '--hidden', '5120', '--intermediate-hidden', '2304', '--num-experts', '384',
                    '--num-topk', '6', '--num-shared-experts', '1', '--activation-clamp', '10',
                    '--routing', args.routing, '--low-latency', '1', '--skip-baseline',
                    '--num-tokens', *map(str, args.num_tokens)]
            if args.ep64_flash_policy:
                test += ['--ep64-flash-policy']
                if args.union_port_order is not None:
                    test += ['--union-port-order', *map(str, args.union_port_order)]
            if args.timer:
                test += ['--skip-prof', '--timer-dir', str(stage)]
            else:
                test += ['--samples-dir', str(stage)]
            env = ['env', f'MASTER_ADDR={args.hosts[0]}', f'MASTER_PORT={args.port}',
                   f'WORLD_SIZE={len(args.hosts)}', f'RANK={node}', 'EP_DISABLE_BARRIER_PROFILING=0']
            setup = []
            if args.env_file:
                setup.append(f'source {shlex.quote(args.env_file)}')
            setup += [f'cd {shlex.quote(str(code))}',
                      'if compgen -G "deep_gemm/_C*.so" >/dev/null; then export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"; fi',
                      'mkdir -p ' + shlex.quote(str(stage.parent)),
                      'mkdir ' + shlex.quote(str(stage))]
            # Each node has a private process group and a time limit even on SSH loss.
            pidfile = shlex.quote(str(stage / 'worker.pid'))
            setup += [f'setsid timeout -k 20s {args.timeout}s {shlex.join(env + test)} & child=$!',
                      f'echo "$child" > {pidfile}', 'wait "$child"', f'rm -f {pidfile}']
            command = 'set -e\n' + '\n'.join(setup)
            log = (output / f'node{node:02d}.log').open('wb')
            logs.append(log)
            jobs[node] = subprocess.Popen(shell(host, command, local=node == 0), stdout=log, stderr=subprocess.STDOUT)
        pending = set(jobs)
        while pending:
            for node in list(pending):
                rc = jobs[node].poll()
                if rc is not None:
                    if rc:
                        raise RuntimeError(f'node {node} ({args.hosts[node]}) exited {rc}; see {output}/node{node:02d}.log')
                    pending.remove(node)
            if pending:
                time.sleep(1)
        for node, host in enumerate(args.hosts[1:], 1):
            subprocess.run(['scp', '-r', *SSH_OPTIONS,
                            f'{host}:{stages[node]}', str(output / f'node{node:02d}')], check=True)
    finally:
        for node, job in jobs.items():
            if job.poll() is None:
                pidfile = shlex.quote(str(stages[node] / 'worker.pid'))
                cmd = f'if read -r p < {pidfile}; then kill -TERM -- "-$p" 2>/dev/null || true; fi'
                try:
                    subprocess.run(shell(args.hosts[node], cmd, local=node == 0), timeout=15, check=False)
                except (OSError, subprocess.TimeoutExpired):
                    pass
                if job.poll() is None:
                    job.terminate()
        for job in jobs.values():
            job.wait()
        for log in logs:
            log.close()


def verify(args, output):
    world = len(args.hosts) * args.num_processes
    summary = []
    select = flash_policy()
    for case, bs in enumerate(args.num_tokens, 1):
        backend = select(bs).backend if args.ep64_flash_policy else 'mte'
        maxima = [0.] * 30
        for rank in range(world):
            directory = output / f'node{rank // args.num_processes:02d}' / f'case{case:03d}_bs{bs}_shared1'
            receipt_path = directory / f'rank{rank:04d}_combine.json'
            receipt = json.loads(receipt_path.read_text())
            if (receipt['rank'], receipt['bs'], receipt['backend']) != (rank, bs, backend):
                raise RuntimeError(f'Incorrect Combine path in {receipt_path}, expected {backend}')
            if (receipt['remote_rows'] != receipt['expected_remote_rows']
                    or receipt['remote_rows'] < 0 or (backend == 'mte' and receipt['remote_rows'] != 0)):
                raise RuntimeError(f'Incorrect Combine row count in {receipt_path}')
            if args.timer:
                for ext in ('csv', 'json'):
                    path = directory / f'rank{rank:04d}_timer.{ext}'
                    if path.stat().st_size == 0:
                        raise RuntimeError(f'Empty trace: {path}')
                continue
            path = directory / f'rank{rank:04d}_msprof.csv'
            with path.open(newline='') as f:
                rows = list(csv.DictReader(f))
            if [int(row['iteration']) for row in rows] != list(range(1, 31)):
                raise RuntimeError(f'Expected 30 ordered launches in {path}')
            for i, row in enumerate(rows):
                us = float(row['duration_us'])
                if not math.isfinite(us) or us <= 0:
                    raise RuntimeError(f'Invalid duration in {path}, iteration {i+1}')
                maxima[i] = max(maxima[i], us)
        if not args.timer:
            ordered = sorted(maxima)
            # Linear interpolation over the 30 per-iteration slowest ranks.
            def percentile(q):
                x = q * (len(ordered) - 1)
                return ordered[math.floor(x)] + (x % 1) * (ordered[math.ceil(x)] - ordered[math.floor(x)])
            summary.append([bs, world, len(maxima), *(percentile(q) for q in (.50, .95, .99))])
    if summary:
        with (output / 'rank_max_percentiles.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['tokens_per_rank', 'ranks', 'iterations', 'p50_us', 'p95_us', 'p99_us'])
            writer.writerows(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timer', type=int, choices=[0, 1], default=0,
                        help='0: 30 uninstrumented msprof launches; 1: trace the 11th timer-on launch per case')
    parser.add_argument('--hosts', nargs='+', default=HOSTS, help='node 0 (this machine) first, then SSH hosts')
    parser.add_argument('--num-processes', type=int, default=8, help='NPUs per node')
    parser.add_argument('--num-tokens', nargs='+', type=int, default=[32, 64, 128, 256, 512, 1024])
    parser.add_argument('--routing', choices=['balanced', 'uniform', 'skew'], default='balanced')
    parser.add_argument('--combine-policy', choices=('auto', 'mte'), default='auto',
                        help='auto selects the EP64 Flash strategy; mte runs the full-exchange baseline')
    parser.add_argument('--union-port-order', type=int, nargs=8,
                        help='physical Union ports in --hosts order, required for V5')
    parser.add_argument('--repo', default=str(Path(__file__).resolve().parents[1]), help='same absolute checkout path on every node')
    parser.add_argument('--env-file', help='absolute shell environment file available on every node')
    parser.add_argument('--python', default='python3', help='worker interpreter after environment setup')
    parser.add_argument('--port', type=int, default=8361)
    parser.add_argument('--timeout', type=int, default=3600, help='worker timeout in seconds')
    args = parser.parse_args()
    if (len(set(args.hosts)) != len(args.hosts) or args.num_processes < 1 or args.timeout <= 0 or
            not 0 < args.port < 65536 or any(not 0 < bs <= 4096 for bs in args.num_tokens) or
            384 % (len(args.hosts) * args.num_processes) or not Path(args.repo).is_absolute()):
        parser.error('check host list, EP size, token count, port, timeout and absolute repo path')
    configure_combine(args, parser)
    # Stop peer workers if the controller receives SIGTERM as well as Ctrl-C.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    prefix = f'megamoe_ep{len(args.hosts) * args.num_processes}_timer{args.timer}'
    timestamp = time.strftime('%m%d%H%M')
    attempt = 1
    while True:
        repeat = '' if attempt == 1 else f'_run{attempt}'
        output = Path.cwd() / f'{prefix}{repeat}_{timestamp}'
        try:
            output.mkdir()
            break
        except FileExistsError:
            attempt += 1
    (output / 'config.json').write_text(json.dumps(vars(args), indent=2) + '\n')
    print(output, flush=True)
    code = prepare_code(args, output) if len(args.hosts) > 1 else Path(args.repo)
    launch(args, output, code)
    verify(args, output)
    print(f'All rank results verified in {output}', flush=True)


if __name__ == '__main__':
    main()
