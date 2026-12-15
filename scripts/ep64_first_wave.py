"""EP64 Flash B0 comparison. Only --run contacts the eight hosts."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import math
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import tarfile
import time
import uuid
import zipfile

from run_megamoe_ep64 import summarize_rank_samples


APP = Path(__file__).resolve().parent
PORTABLE = APP.is_file()
REPO = Path.cwd() if PORTABLE else APP.parent
MODES = ('b0', 'stagger', 'wqe', 'both')


def portable_config():
    with zipfile.ZipFile(APP) as app:
        return json.loads(app.read('manifest.json'))


def make_zip(target, bundle, rev, hosts):
    # Site parameters live only in this local artifact. No keys or SSH configuration.
    payload = bundle.read_bytes()
    with zipfile.ZipFile(target, 'x', zipfile.ZIP_DEFLATED) as app:
        app.writestr('manifest.json', json.dumps(dict(commit=rev, hosts=hosts,
                                                     sha256=hashlib.sha256(payload).hexdigest())))
        app.writestr('source.tar.gz', payload, compress_type=zipfile.ZIP_STORED)
        with tarfile.open(bundle) as src:
            for name in ('ep64_first_wave.py', 'run_megamoe_ep64.py'):
                app.writestr('__main__.py' if name == 'ep64_first_wave.py' else name,
                             src.extractfile('scripts/' + name).read())
            app.writestr('LICENSE', src.extractfile('LICENSE').read())


def git(*args, cwd=REPO):
    return subprocess.check_output(['git', '-c', 'core.autocrlf=false', *args], cwd=cwd)


def package(output):
    """Keep local checkouts, untracked files, Git metadata and site settings out of the tarball."""
    if PORTABLE:
        manifest = portable_config()
        with zipfile.ZipFile(APP) as app:
            payload = app.read('source.tar.gz')
        if hashlib.sha256(payload).hexdigest() != manifest['sha256']:
            raise ValueError('Embedded source archive does not match manifest')
        output.write_bytes(payload)
        return manifest['commit']
    rev = git('rev-parse', 'HEAD').decode().strip()
    git('diff', '--quiet', 'HEAD', '--')
    sources = [(REPO, rev, '', ['setup.py', 'scripts', 'tests', 'csrc', 'deep_gemm', 'LICENSE'])]
    for sub in ('third-party/deep-jit', 'third-party/magic_enum'):
        pin = git('rev-parse', f'{rev}:{sub}').decode().strip()
        if not (REPO / sub / '.git').exists():
            raise RuntimeError(f'Run git submodule update --init -- {sub}')
        sources.append((REPO / sub, pin, sub + '/', ['include']))
    with tarfile.open(output, 'w:gz') as archive:
        for root, commit, prefix, files in sources:
            raw = git('archive', '--format=tar', '--prefix=' + prefix, commit, *files, cwd=root)
            with tarfile.open(fileobj=io.BytesIO(raw)) as src:
                for member in src:
                    if member.isfile():
                        archive.addfile(member, src.extractfile(member))
    return rev


def trace_metrics(rows, rank, mode, balanced, bs):
    """Measure actual cursor order and descriptor work in a separate v11 launch."""
    def events(family):
        return [r for r in rows if r['family'] == family]

    origin = min(int(r['start_cycle']) for r in events('KERNEL_TIMING'))

    def stamp(r, edge='end_cycle'):
        return (int(r[edge]) - origin) / 1000

    def last(family):
        return max((stamp(r) for r in events(family)), default=None)

    # Check the physical expert behind each logical block, including skipped
    # empty experts and multiple blocks per expert on non-balanced routes.
    expert = {}
    dispatch = events('AIV_DISPATCH_BLOCK')
    for r in dispatch:
        block, local = int(r['m_block']), int(r['local_expert'])
        if local not in range(6) or expert.setdefault(block, local) != local:
            raise ValueError(f'Rank {rank}: inconsistent Dispatch ownership')
    order = [expert[i] for i in range(len(expert))]
    rotated = bool(mode & 1 and rank % 2)
    shift = 3 if rotated else 0
    if order != sorted(order, key=lambda i: (i - shift) % 6):
        raise ValueError(f'Rank {rank}: incorrect expert order {order}')
    a = events('AIC_GMM1_ISSUE')
    waits = [r for r in events('AIC_GMM2_WAIT') if r['shared'] == 'False']
    b0 = [r for r in waits if r['m_block'] == '0']
    b_issues = {(r['core'], r['local_index']): r for r in events('AIC_GMM2_ISSUE')}
    blocks = len(order)
    if len(a) != 18 * blocks or len(waits) != 20 * blocks or len(b_issues) != len(waits):
        raise ValueError(f'Rank {rank}: incomplete GEMM trace')
    early = 0
    if blocks == 6:
        early = sum(sum(r['core'] == w['core'] and stamp(r) <= stamp(w, 'start_cycle')
                        for r in a) == 2 for w in b0)
        if len(b0) != 20 or early != 20:
            raise ValueError(f'Rank {rank}: early B0 not observed on all 20 lanes')
    if balanced and (order != [(i + shift) % 6 for i in range(6)] or
                     any(sum(int(r['rows']) for r in dispatch if int(r['m_block']) == i) != bs for i in range(6))):
        raise ValueError(f'Rank {rank}: unexpected balanced route or block size')

    sends = events('AIV_COMBINE_URMA_SEND')
    prep = events('AIV_WQE_PREPARE')
    remote = sum(int(r['rows']) for r in dispatch) - sum(int(r['rows']) for r in events('AIV_COMBINE_BLOCK'))
    if len(prep) > remote or (prep and not mode & 2):
        raise ValueError(f'Rank {rank}: inconsistent WQE preparation count')

    def b_end(block):
        return max((stamp(b_issues[w['core'], w['local_index']])
                    for w in waits if int(w['m_block']) == block), default=None)

    return dict(rank=rank, order=order, early_b0_tiles=early,
                remote_rows=remote, prepared_rows=len(prep),
                b0_last_issue_us=b_end(0), b1_last_issue_us=b_end(1), b5_last_issue_us=b_end(5),
                first_urma_submit_us=min((stamp(r) for r in sends), default=None),
                last_urma_submit_us=last('AIV_COMBINE_URMA_SEND'),
                last_reduce_issue_us=last('AIV_REDUCE_ISSUE'), last_cqe_us=last('AIV_COMBINE_CQE_WAIT'))


def read_rank(path, rank, mode, routing, bs, lead_us):
    stem = f'rank{rank:04d}'
    with (path / f'{stem}_msprof.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    durations = [float(r['duration_us']) for r in rows]
    if ([int(r['iteration']) for r in rows] != list(range(1, 31)) or
            not all(math.isfinite(x) and x > 0 for x in durations)):
        raise ValueError(f'Invalid PMU samples for {path}/{stem}')
    metadata = json.loads((path / f'{stem}_timer.json').read_bytes())['metadata']
    align = metadata['clock_alignment']
    if metadata['timer_protocol'] != 11 or bool(lead_us) != bool(align):
        raise ValueError(f'Incorrect timer or clock configuration for {path}/{stem}')
    with (path / f'{stem}_timer.csv').open(newline='') as f:
        trace = trace_metrics(list(csv.DictReader(f)), rank, mode, routing == 'balanced', bs)
    return durations, trace, align['reference_cycle'] if align else None


def summarize_case(out, args, routing, bs, mode):
    samples, traces, clocks = zip(*(read_rank(out / f'node{r // 8}' / routing / f'bs{bs}' / str(mode),
                                              r, mode, routing, bs, args.lead_us) for r in range(64)))
    if len(set(clocks)) != 1:
        raise ValueError('Different trace clock references across ranks')
    perf = summarize_rank_samples(samples)
    tag = f'{routing}_bs{bs}_{MODES[mode]}'
    (out / f'{tag}.json').write_text(json.dumps(dict(perf, traces=traces), indent=2))
    latency = perf['slowest_rank_us']
    prepared = sum(t['prepared_rows'] for t in traces)
    remote = sum(t['remote_rows'] for t in traces)
    if mode & 2 and not prepared:
        print(f'WARNING: {tag}: no early WQEs observed. Exclude from WQE conclusions.')
    # Measure the parity gap inside each iteration before aggregating across rounds.
    parity = [statistics.median(r[1::2]) - statistics.median(r[::2]) for r in zip(*samples)]
    row = dict(routing=routing, bs=bs, mode=MODES[mode], p50_us=latency['p50'], p95_us=latency['p95'],
               range_p50_us=perf['rank_range_us']['p50'], range_p95_us=perf['rank_range_us']['p95'],
               odd_minus_even_p50_us=statistics.median(parity),
               odd_slowest_rounds=sum(r['slowest_rank'] % 2 for r in perf['iterations']),
               b0_ranks=sum(t['early_b0_tiles'] == 20 for t in traces),
               rotated_order_ranks=sum(any(x < y for x, y in zip(t['order'][1:], t['order'])) for t in traces),
               prepared_rows=prepared, remote_rows=remote,
               prepared_pct=100 * prepared / remote if remote else None)
    for key in traces[0]:
        if key.endswith('_us'):
            values = [t[key] for t in traces if t[key] is not None]
            row['trace_median_' + key] = statistics.median(values) if values else None
    return row


def summarize(out, args):
    with (out / 'summary.csv').open('w', newline='') as f:
        writer = None
        for routing in args.routing:
            for bs in args.bs:
                for mode in args.modes:
                    row = summarize_case(out, args, routing, bs, mode)
                    if mode == 0:
                        baseline = row
                    row['delta_us'] = row['p50_us'] - baseline['p50_us']
                    row['delta_p95_us'] = row['p95_us'] - baseline['p95_us']
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=row.keys())
                        writer.writeheader()
                    writer.writerow(row)
                    print(f"{routing} BS={bs} {MODES[mode]:8s} P50={row['p50_us']:.3f} "
                          f"P95={row['p95_us']:.3f} delta={row['delta_us']:+.3f} us "
                          f"range={row['range_p50_us']:.3f} us odd-slowest={row['odd_slowest_rounds']}/30 "
                          f"WQE={row['prepared_rows']}/{row['remote_rows']}", flush=True)


def ssh(args, node, command, stdin=False):
    jump = ['-J', args.jump] if args.jump else []
    docker = ['docker', 'exec'] + (['-i'] if stdin else [])
    return ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
            '-o', 'UpdateHostKeys=no', '-o', 'ServerAliveInterval=30', *jump,
            args.hosts[node], shlex.join([*docker, args.container, 'bash', '-c', command])]


def collect(stream, target):
    # Extract only the three expected result file types. Profiler trees stay on the node.
    with tarfile.open(fileobj=stream, mode='r|gz') as archive:
        for file in archive:
            if not file.isfile() or not re.fullmatch(
                    r'(balanced|uniform|skew)/bs[0-9]+/[0-3]/rank[0-9]{4}_(timer\.(csv|json)|msprof\.csv)', file.name):
                raise ValueError(f'Unexpected result {file.name!r}')
            dest = target / file.name
            dest.parent.mkdir(exist_ok=True, parents=True)
            with dest.open('xb') as f:
                f.write(archive.extractfile(file).read())


def launch(args, out, bundle, digest):
    root = f'{args.root}/{out.name}'
    cases = [(routing, bs) for routing in args.routing for bs in args.bs]
    py = shlex.quote(args.python)
    setup = f'set -e; source {shlex.quote(args.env_file)}; export PATH="$(dirname {py}):$PATH"; '
    setup += 'export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" DG_JIT_CACHE_DIR="$PWD/jit" EP_DISABLE_BARRIER_PROFILING=0; '
    setup += 'export HCCL_OP_EXPANSION_MODE=AIV; '

    def remote(node, stage, command, data=None, dest=None):
        log = out / f'node{node}-{stage}.log'
        with log.open('wb') as err:
            result = subprocess.run(ssh(args, node, command, data is not None),
                                    stdin=data if data is not None else subprocess.DEVNULL,
                                    stdout=dest or err, stderr=err,
                                    timeout=args.timeout * (len(cases) if stage == 'worker' else 1) + 120)
        if result.returncode:
            raise RuntimeError(f'node {node} {stage} exited {result.returncode}, see {log}')

    def prepare(node):
        path = shlex.quote(f'{root}/node{node}')
        command = (f'set -e; mkdir -p {shlex.quote(root)}; mkdir {path}; cd {path}; '
                   f'cat > source.tar.gz; echo "{digest}  source.tar.gz" | sha256sum -c -; '
                   f'tar xzf source.tar.gz; {setup} command -v msprof; '
                   f'timeout {args.timeout}s bash scripts/build_first_wave.sh {py}')
        with bundle.open('rb') as data:
            remote(node, 'build', command, data=data)
        print(f'node {node} built and imported', flush=True)

    def worker(node):
        path = shlex.quote(f'{root}/node{node}')
        cmd = f'set -e; cd {path}; {setup} '
        cmd += shlex.join(['export', 'WORLD_SIZE=8', f'RANK={node}', f'MASTER_ADDR={args.master_addr}']) + '; '
        for i, (routing, bs) in enumerate(cases):
            cmd += f'export MASTER_PORT={args.port + i}; '
            cmd += shlex.join(['timeout', '-k', '20s', f'{args.timeout}s', args.python,
                               'tests/run_first_wave.py', '--out', f'results/{routing}/bs{bs}', '--bs', str(bs),
                               '--lead-us', str(args.lead_us), '--routing', routing,
                               '--modes', *map(str, args.modes)]) + '; '
        remote(node, 'worker', cmd)
        with (out / f'node{node}.tar.gz').open('w+b') as data:
            remote(node, 'collect', f'cd {path}/results && tar czf - */bs*/*/rank*.csv */bs*/*/rank*_timer.json',
                   dest=data)
            data.seek(0)
            collect(data, out / f'node{node}')
        print(f'node {node} results collected', flush=True)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(prepare, range(8)))
        print(f'Launching EP64 in {root}', flush=True)
        list(pool.map(worker, range(8)))
    summarize(out, args)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group()
    action.add_argument('--run', action='store_true', help='deploy, build, benchmark and collect')
    if not PORTABLE:
        action.add_argument('--make-zip', type=str, help='create an offline Python zip app with optional site hosts')
    p.add_argument('--jump', help='OpenSSH ProxyJump, e.g. user@jump:port')
    p.add_argument('--hosts', nargs=8, default=portable_config()['hosts'] if PORTABLE else None,
                   help='Eight SSH destinations in node order')
    p.add_argument('--master-addr', help='node 0 address reachable by all containers')
    p.add_argument('--port', type=int, default=29600)
    p.add_argument('--container', default='deepep_test')
    p.add_argument('--root', default='/workspace', help='absolute path inside the container')
    p.add_argument('--env-file', default='/usr/local/Ascend/cann-9.3.0.P257/set_env.sh')
    p.add_argument('--python', default='/usr/local/python3.12.13/bin/python')
    p.add_argument('--timeout', type=int, default=3600)
    p.add_argument('--bs', nargs='+', type=int, default=[32])
    p.add_argument('--routing', nargs='+', choices=['balanced', 'uniform', 'skew'], default=['balanced', 'uniform'])
    p.add_argument('--lead-us', type=int, default=200000, help='clock alignment lead, 0 disables')
    p.add_argument('--modes', type=int, nargs='+', choices=range(4), default=[0, 1, 2, 3],
                   help='0=B0 reference, 1=stagger, 2=WQE preparation, 3=both. All use B0.')
    args = p.parse_args()
    if (args.modes[0] != 0 or len(set(args.modes)) != len(args.modes) or
            len(set(args.bs)) != len(args.bs) or any(not 1 <= b <= 32 for b in args.bs)):
        p.error('Use unique modes beginning with 0 and unique BS in 1..32')
    if (not args.root.startswith('/') or len(set(args.routing)) != len(args.routing) or
            args.port <= 0 or args.port + len(args.bs) * len(args.routing) > 65536 or args.timeout <= 0 or
            (args.lead_us and not 1000 <= args.lead_us <= 10000000)):
        p.error('Invalid root, port, timeout or clock lead')
    if args.hosts and (len(set(args.hosts)) != 8 or any(not h or h.startswith('-') for h in args.hosts)):
        p.error('Expected eight distinct SSH hosts')
    if args.run:
        if not args.hosts:
            p.error('--run requires eight SSH hosts')
        args.master_addr = args.master_addr or args.hosts[0].split('@')[-1]
    out = REPO / '.megamoe-runs' / (time.strftime('b0-%Y%m%d-%H%M%S-') + uuid.uuid4().hex[:8])
    out.mkdir(parents=True)
    print(f'Output: {out}', flush=True)
    bundle = out / 'source.tar.gz'
    rev = package(bundle)
    digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
    (out / 'config.json').write_text(json.dumps(dict(vars(args), commit=rev, sha256=digest), indent=2))
    print(f'Packaged {rev} ({bundle.stat().st_size} bytes)', flush=True)
    print(f'Hosts: {args.hosts}, routing: {args.routing}, modes: {[MODES[m] for m in args.modes]}', flush=True)
    if getattr(args, 'make_zip', None):
        make_zip(args.make_zip, bundle, rev, args.hosts)
        print(f'Created {args.make_zip}. No SSH connections opened.')
    elif args.run:
        launch(args, out, bundle, digest)
        print(f"Results: {out / 'summary.csv'}")
    else:
        print('Local package only. Pass --run to deploy and run with the configured hosts.')


if __name__ == '__main__':
    main()
