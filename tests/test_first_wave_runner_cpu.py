"""Exercise the offline controller and synthetic 64-rank measurements without torch."""
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ep64_first_wave as runner
from run_first_wave import check_writes


def trace(mode, rank=1):
    rows = []

    def add(core, family, start, block='', shared='', idx=0, expert='', count=''):
        rows.append(dict(family=family, core=str(core), start_cycle=str(start), end_cycle=str(start + 100),
                         m_block=str(block), local_expert=str(expert), shared=str(shared),
                         local_index=str(idx), rows=str(count)))

    add(0, 'KERNEL_TIMING', 1000)
    for block in range(6):
        local = (block + (3 if mode & 1 and rank % 2 else 0)) % 6
        add(0, 'AIV_DISPATCH_BLOCK', 1100, block=block, expert=local, count=32)
        if mode & 2:
            add(0, 'AIV_WQE_PREPARE', 1200)
    for core in range(32):
        for i in range(3 + (core >= 20)):
            add(core, 'AIC_GMM1_ISSUE', 2000 + i * 1000, idx=i)
    for block in range(6):
        for core in range(20):
            add(core, 'AIC_GMM2_WAIT', 3500 + block * 1000, block=block, shared=False, idx=block)
            add(core, 'AIC_GMM2_ISSUE', 3800 + block * 1000, idx=block)
    add(0, 'AIC_GMM2_WAIT', 10000, block=0, shared=True, idx=6)
    return rows


def append(archive, name, data):
    entry = tarfile.TarInfo(name)
    entry.size = len(data)
    archive.addfile(entry, io.BytesIO(data))


class FirstWaveTests(unittest.TestCase):
    def test_write_counts_match_on_each_lane(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'rows.csv'
            path.write_text('family,core,rows\nAIV_DISPATCH_BLOCK,0,4\nAIV_COMBINE_BLOCK,0,1\n'
                            'AIV_DISPATCH_BLOCK,1,2\nAIV_WQE_PREPARE,0,\n')
            check_writes(path, [3, 2] + [0] * 30)
            with self.assertRaises(RuntimeError):
                check_writes(path, [2, 3] + [0] * 30)

    def test_independent_switches(self):
        for mode in range(4):
            for rank in (0, 1):
                result = runner.trace_metrics(trace(mode, rank), rank, mode, True, 32)
                self.assertEqual(result['order'][0], 3 if mode & 1 and rank else 0)
                self.assertEqual(result['early_b0_tiles'], 20)
                self.assertEqual(result['prepared_rows'], 6 if mode & 2 else 0)
                self.assertEqual(result['b0_last_issue_us'], 2.9)
                self.assertEqual(result['b5_last_issue_us'], 7.9)
            with self.assertRaises(ValueError):
                runner.trace_metrics(trace(mode), 1, mode ^ 1, True, 32)

    def test_bad_schedule_and_write_accounting(self):
        with self.assertRaises(ValueError):
            runner.trace_metrics(trace(2), 1, 0, True, 32)
        rows = trace(0)
        rows[1]['rows'] = '31'
        with self.assertRaises(ValueError):
            runner.trace_metrics(rows, 0, 0, True, 32)
        rows = trace(0)
        next(r for r in rows if r['family'] == 'AIC_GMM2_WAIT')['start_cycle'] = 4600
        with self.assertRaises(ValueError):
            runner.trace_metrics(rows, 0, 0, False, 32)

    def test_portable_no_git(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            bundle = out / 'source.tar.gz'
            with tarfile.open(bundle, 'w:gz') as arc:
                for name in ('scripts/ep64_first_wave.py', 'scripts/run_megamoe_ep64.py', 'LICENSE'):
                    append(arc, name, (runner.REPO / name).read_bytes())
            app = out / 'test.zip'
            runner.make_zip(app, bundle, 'test-head', [f'host{i}' for i in range(8)])
            result = subprocess.run([sys.executable, '-I', str(app)], cwd=out, check=True,
                                    capture_output=True, text=True)
            self.assertIn('Local package only', result.stdout)
            saved, = out.glob('.megamoe-runs/*/source.tar.gz')
            self.assertEqual(saved.read_bytes(), bundle.read_bytes())

    def test_collect_and_summarize(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            args = SimpleNamespace(bs=[32], modes=[0, 3], routing=['balanced', 'uniform'], lead_us=200000)
            for node in range(8):
                stream = io.BytesIO()
                with tarfile.open(mode='w:gz', fileobj=stream) as archive:
                    for rank in range(node * 8, node * 8 + 8):
                        for mode in args.modes:
                            for routing in args.routing:
                                stem = f'{routing}/bs32/{mode}/rank{rank:04d}'
                                meta = dict(timer_protocol=11, clock_alignment=dict(reference_cycle=10))
                                append(archive, stem + '_timer.json', json.dumps(dict(metadata=meta)).encode())
                                for name in ('timer', 'msprof'):
                                    base = 80 if routing == 'balanced' else 90
                                    data = (trace(mode, rank) if name == 'timer' else [
                                        dict(iteration=i, duration_us=base - mode + (rank == i))
                                        for i in range(1, 31)])
                                    buf = io.StringIO()
                                    writer = csv.DictWriter(buf, fieldnames=data[0])
                                    writer.writeheader()
                                    writer.writerows(data)
                                    append(archive, f'{stem}_{name}.csv', buf.getvalue().encode())
                stream.seek(0)
                runner.collect(stream, out / f'node{node}')
            runner.summarize(out, args)
            with (out / 'summary.csv').open(newline='') as f:
                base, both, uniform, mixed = csv.DictReader(f)
            self.assertEqual(float(base['p50_us']), 81)
            self.assertEqual(float(uniform['p50_us']), 91)
            self.assertEqual(float(both['delta_us']), -3)
            self.assertEqual(float(mixed['delta_us']), -3)
            self.assertEqual(int(both['b0_ranks']), 64)
            self.assertEqual(int(both['rotated_order_ranks']), 32)
            self.assertEqual(int(both['prepared_rows']), 384)
            self.assertEqual(int(both['odd_slowest_rounds']), 15)
            self.assertEqual(float(both['range_p50_us']), 1)


if __name__ == '__main__':
    unittest.main()
