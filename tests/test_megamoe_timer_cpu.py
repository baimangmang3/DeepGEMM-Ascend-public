import ast
from collections import Counter
import csv
import importlib.util
import json
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory


TIMER_MODULE = Path(__file__).resolve().parents[1] / 'deep_gemm' / 'mega' / 'timer.py'
spec = importlib.util.spec_from_file_location('megamoe_timer', TIMER_MODULE)
timer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(timer)


class Raw:
    """Sparse stand-in for the full device tensor."""

    def __init__(self):
        self.data = {}
        for lane in range(timer.N_CORE_COUNT):
            base = lane * timer.COUNTERS_PER_CORE
            self.data.update({
                base: 1000,
                base + 1: 6000,
                base + timer.VERSION_OFFSET: timer.LEGACY_PROTOCOL_VERSION,
            })

    def __len__(self):
        return timer.LEGACY_BUFFER_SIZE

    def __getitem__(self, index):
        return self.data.get(index, 0)

    def event(self, lane, family, start, end, count=1):
        event_type = timer.DYNAMIC_NAMES.index(family)
        count_idx = timer.N_TIMING_COUNTER + lane * timer.DYNAMIC_ITER_PER_CORE + event_type
        self.data[count_idx] = count
        offset = lane * timer.COUNTERS_PER_CORE + (len(timer.FIXED_NAMES) + event_type * timer.MAX_DYNAMIC_ITER) * 2
        self.data[offset], self.data[offset + 1] = start, end


class RecorderRaw:
    """用稀疏数据构造 ABI 2 trace，无需分配 72 MiB payload。"""
    def __init__(self):
        self.data = {}
        for i, value in enumerate([2, 88, 1, timer.N_CORE_COUNT, timer.RECORDS_PER_LANE,
                                   timer.RECORDS_PER_LANE, 16, 0]):
            self.u32(i * 4, value)
        for lane in range(timer.N_CORE_COUNT):
            self.records(lane, [(1, 1000), (2, 6000)])

    def u32(self, offset, value):
        shift = 32 * ((offset % 8) // 4)
        index = offset // 8
        self.data[index] = (self.data.get(index, 0) & ~(0xffffffff << shift)) | (value << shift)

    def records(self, lane, events):
        self.u32(timer.COUNTS_OFFSET + lane * 64, len(events))
        self.u32(timer.STATES_OFFSET + lane * 64, 2)
        for slot, (event_id, cycle) in enumerate(events):
            self.u32(timer.EVENT_IDS_OFFSET + (lane * timer.RECORDS_PER_LANE + slot) * 4, event_id)
            self.data[timer.TIMESTAMPS_OFFSET // 8 + lane * timer.RECORDS_PER_LANE + slot] = cycle

    def __len__(self):
        return timer.TOTAL_BUFFER_SIZE

    def __getitem__(self, index):
        return self.data.get(index, 0)


class TimerTests(unittest.TestCase):
    def test_timer_off_measurement_requires_correct_mode_and_common_clock(self):
        from types import SimpleNamespace
        runner_path = Path(__file__).resolve().parents[1] / 'scripts/run_megamoe_ep64.py'
        runner_spec = importlib.util.spec_from_file_location('ep64_timer_off', runner_path)
        runner = importlib.util.module_from_spec(runner_spec)
        runner_spec.loader.exec_module(runner)
        args = SimpleNamespace(hosts=['node0'], num_processes=2, num_tokens=[32],
                               timer=0, measure_timer=True, clock_align=1)
        with TemporaryDirectory() as directory:
            output = Path(directory)
            case = output / 'node00/case001_bs32_shared1'
            case.mkdir(parents=True)
            for rank in range(2):
                with (case / f'rank{rank:04d}_msprof.csv').open('w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(['iteration', 'duration_us'])
                    writer.writerows((i, 10. + i + rank) for i in range(1, 31))
                clocks = dict(timer=0, clock_align=True,
                              samples=[dict(reference_cycle=1000+i) for i in range(30)])
                (case / f'rank{rank:04d}_clock_samples.json').write_text(json.dumps(clocks))
            runner.verify(args, output)
            measured = json.loads((output / 'kernel_distributions.json').read_text())[0]
            self.assertEqual(measured['timer'], 0)
            self.assertEqual(measured['rank_range_us']['p50'], 1.)
            path = case / 'rank0001_clock_samples.json'
            clocks['timer'] = 1
            path.write_text(json.dumps(clocks))
            with self.assertRaisesRegex(RuntimeError, 'configuration mismatch'):
                runner.verify(args, output)
            clocks['timer'] = 0
            clocks['samples'][0]['reference_cycle'] += 1
            path.write_text(json.dumps(clocks))
            with self.assertRaisesRegex(RuntimeError, 'clock reference mismatch'):
                runner.verify(args, output)

    def test_rank_range_uses_matching_iterations(self):
        runner_path = Path(__file__).resolve().parents[1] / 'scripts/run_megamoe_ep64.py'
        runner_spec = importlib.util.spec_from_file_location('ep64_runner', runner_path)
        runner = importlib.util.module_from_spec(runner_spec)
        runner_spec.loader.exec_module(runner)
        result = runner.summarize_rank_samples([[10., 100.], [20., 102.], [13., 99.]])
        self.assertEqual([r['range_us'] for r in result['iterations']], [10., 3.])
        self.assertEqual(result['rank_range_us']['p50'], 6.5)
        self.assertEqual(result['slowest_rank_us']['p50'], 61.)
        self.assertEqual([r['slowest_rank'] for r in result['iterations']], [1, 1])

    def test_recorder_pairing_and_aligned_export(self):
        raw = RecorderRaw()
        family = len(timer.FIXED_NAMES) + timer.DYNAMIC_NAMES.index('AIC_GMM1_ISSUE')
        begin = 1 + 2 * family
        raw.records(0, [(1, 1000), (begin, 1500), (begin + 1, 2000),
                        (begin, 2500), (begin + 1, 3000), (2, 6000)])
        alignment = dict(reference_cycle=900, offset_cycles=100, release_skew_cycles=20)
        with TemporaryDirectory() as directory:
            self.assertEqual(timer.export_trace(raw, directory, clock_alignment=alignment), 98)
            trace = json.loads((Path(directory) / 'rank0000_timer.json').read_text())
        self.assertEqual(trace['metadata']['timer_protocol'], 4)
        self.assertEqual(trace['metadata']['clock_alignment'], alignment)
        event = next(e for e in trace['traceEvents'] if e['name'] == 'AIC_GMM1_ISSUE_1')
        self.assertEqual((event['ts'], event['dur']), (1.7, .5))

    def test_recorder_rejects_loss_incomplete_state_and_unpaired_events(self):
        for offset, value in [(timer.DROPPED_OFFSET, 1), (timer.STATES_OFFSET, 1),
                              (timer.COUNTS_OFFSET, timer.RECORDS_PER_LANE + 1)]:
            raw = RecorderRaw()
            raw.u32(offset, value)
            with self.assertRaisesRegex(ValueError, 'incomplete/truncated'):
                timer.decode(raw)
        raw = RecorderRaw()
        raw.records(0, [(1, 1000), (4, 2000), (2, 6000)])
        with self.assertRaisesRegex(ValueError, 'unexpected event|unpaired'):
            timer.decode(raw)

    def test_flash_ep64_simulation_routes_balance_across_ep8(self):
        # Load just the pure routing function; the benchmark module imports torch_npu.
        source = Path(__file__).with_name('test_mega_moe.py').read_text(encoding='utf-8')
        function = next(node for node in ast.parse(source).body
                        if isinstance(node, ast.FunctionDef) and node.name == 'balanced_route_ids')
        scope = {}
        exec(compile(ast.Module(body=[function], type_ignores=[]), 'balanced_route_ids', 'exec'), scope)
        generate = scope['balanced_route_ids']
        for bs in (32, 64, 94, 128, 256, 512, 1024, 4096):
            with self.subTest(bs=bs):
                counts = Counter()
                for rank in range(8):
                    rows = generate(bs, 6, 48, 8, rank)
                    self.assertEqual(len(rows), bs)
                    self.assertTrue(all(len(set(row)) == len(row) == 6 for row in rows))
                    counts.update(expert for row in rows for expert in row)
                self.assertEqual(counts, Counter({expert: bs for expert in range(48)}))

    def test_export_preserves_lanes_ranges_and_event_kinds(self):
        raw = Raw()
        raw.event(0, 'AIC_SHARED_GMM1_ISSUE', 1500, 2000)
        raw.event(1, 'AIV_GMM1_PROLOGUE_ISSUE', 2000, 3200)
        raw.event(2, 'AIV_SHARED_GMM2_WAIT', 4500, 5000)
        with TemporaryDirectory() as directory:
            self.assertEqual(timer.export_trace(raw, directory, 12), 99)
            stem = Path(directory) / 'rank0012_timer'
            result = json.loads(stem.with_suffix('.json').read_text())
            self.assertEqual(result['metadata']['timer_protocol'], timer.LEGACY_PROTOCOL_VERSION)
            by_name = {event['name']: event for event in result['traceEvents'] if event['ph'] == 'X'}
            wait = by_name['AIV_SHARED_GMM2_WAIT_0']
            self.assertEqual((wait['cat'], wait['tid'], wait['ts'], wait['dur']), ('native_wait', 2, 3.5, .5))
            self.assertEqual(by_name['AIC_SHARED_GMM1_ISSUE_0']['cat'], 'issue')
            with stem.with_suffix('.csv').open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertIn(('AIV0', '2000', '3200'),
                          {(r['lane'], r['start_cycle'], r['end_cycle']) for r in rows})

    def test_wrong_protocol_or_truncated_capture_is_rejected(self):
        raw = Raw()
        raw.data[timer.VERSION_OFFSET] = 2
        with self.assertRaisesRegex(ValueError, 'timer version'):
            timer.decode(raw)
        raw.data[timer.VERSION_OFFSET] = timer.LEGACY_PROTOCOL_VERSION
        raw.event(2, 'AIV_DISPATCH_ISSUE', 1600, 1800, timer.MAX_DYNAMIC_ITER + 1)
        with self.assertRaisesRegex(ValueError, 'truncated'):
            timer.decode(raw)
        with self.assertRaisesRegex(ValueError, 'int64 values'):
            timer.decode([])

    def test_wrong_lane_and_unpaired_events_are_rejected(self):
        raw = Raw()
        raw.event(0, 'AIV_DISPATCH_ISSUE', 1600, 1800)
        with self.assertRaisesRegex(ValueError, 'unexpected event'):
            timer.decode(raw)
        raw = Raw()
        raw.event(2, 'AIV_DISPATCH_ISSUE', 1600, 0)
        with self.assertRaisesRegex(ValueError, 'invalid .* range'):
            timer.decode(raw)


if __name__ == '__main__':
    unittest.main()
