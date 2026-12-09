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

    def __init__(self, protocol=timer.TIMER_PROTOCOL_VERSION):
        self.size, _, self.names, self.tags, self.clocks, self.counts, self.work, self.work_base = timer._dimensions(protocol)
        self.data = {}
        for lane in range(timer.N_CORE_COUNT):
            base = lane * self.clocks
            self.data.update({base: 1000, base + 1: 6000, base + self.clocks - 1: protocol})
            if protocol >= 10:
                self.data[base + self.clocks - 2] = 1

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        return self.data.get(index, 0)

    def event(self, lane, family, start, end, count=1, tile=0, rows=1, n=0, phase=0, pairs=0, urma=False):
        event_type = self.names.index(family)
        self.data[96 * self.clocks + lane * self.counts + event_type] = count
        offset = lane * self.clocks + (len(timer.FIXED_NAMES) + event_type * timer.MAX_DYNAMIC_ITER) * 2
        self.data[offset], self.data[offset + 1] = start, end
        if family in self.work:
            tag = self.work_base + ((lane // 3) * len(self.work) + self.work.index(family)) * timer.MAX_DYNAMIC_ITER
            self.data[tag] = tile | n << 24 | rows << 40 | phase << 50 | pairs << 52 | int(urma) << 56
        if family in self.tags:
            tag = 96 * (self.clocks + self.counts) + (lane * len(self.tags) + self.tags.index(family)) * timer.MAX_TAGGED_ITER
            self.data[tag] = (tile + 1) * 2 + rows - 1


class TimerTests(unittest.TestCase):
    def test_archived_timer_layouts(self):
        # Fixed fields, dynamic families and tag sidecars in the historical device headers.
        for version, fixed, families, tags in [(3, 6, 17, 0), (4, 7, 18, 4), (5, 6, 27, 0), (6, 6, 27, 0)]:
            with self.subTest(version=version):
                clocks = ((fixed + families * 8192) * 2 + 15) // 16 * 16
                counts = (families + 15) // 16 * 16
                size = 96 * (clocks + counts + tags * 256)

                class Archive(Raw):
                    def __len__(self):
                        return size

                raw = Archive()
                raw.data.clear()
                for lane in range(96):
                    pos = lane * clocks
                    raw.data.update({pos: 100, pos + 1: 900, pos + clocks - 1: version})
                sender = 15
                raw.data[96 * clocks + 2 * counts + sender] = 1
                pos = 2 * clocks + 2 * (fixed + sender * 8192)
                raw.data.update({pos: 200, pos + 1: 300})
                event = next(e for e in timer.decode(raw) if e[4] == 0)
                self.assertEqual(event[3:8], ('AIV_COMBINE_BLOCK' if version == 6 else 'AIV_COMBINE_ISSUE',
                                             0, 200, 300, 0 if version == 6 else None))

    def test_archived_v7_and_v8_work(self):
        for version, families, tags, work in ((7, 25, 6, 0), (8, 18, 3, 4)):
            clocks, counts = ((7 + families * 8192) * 2 + 15) // 16 * 16, 32
            tag_base = 96 * (clocks + counts)
            work_base = tag_base + 96 * tags * 256
            class Archive(Raw):
                def __len__(self):
                    return work_base + 32 * work * 8192
            raw = Archive()
            raw.data.clear()
            lane, core = 5, 1
            for i in range(96):
                pos = i * clocks
                raw.data.update({pos: 100, pos + 1: 900, pos + clocks - 1: version})
            family = 19 if version == 7 else 15
            raw.data[96 * clocks + lane * counts + family] = 1
            pos = lane * clocks + 2 * (7 + family * 8192)
            raw.data.update({pos: 200, pos + 1: 500})
            if version == 7:
                raw.data[tag_base + (lane * tags + 5) * 256] = (11 + 1) * 2
            else:
                raw.data[work_base + (core * work + 3) * 8192] = 11 | 3 << 40 | 1 << 56
            _, events = timer._decode(raw, 0)
            event, = (e for e in events if e[4] == 0)
            self.assertEqual(event[3], 'AIV_COMBINE_PACK_BLOCK' if version == 7 else 'AIV_COMBINE_BLOCK')
            self.assertEqual(event[5:8], (200, 500, 11))
            if version == 8:
                self.assertEqual(event[9]['completion'], 'CQ+MTE3')

    def test_local_urma_preparation_is_distinct_from_mte_completion(self):
        raw = Raw(9)
        raw.event(2, 'AIV_COMBINE_PACK_BLOCK', 1200, 1500, tile=5)
        raw.event(5, 'AIV_COMBINE_BLOCK', 1600, 2000, tile=11)
        with TemporaryDirectory() as directory:
            timer.export_trace(raw, directory, grouped=True)
            with (Path(directory) / 'rank0000_timer.csv').open() as f:
                blocks = {r['family']: (r['pool_m_block'], r['category']) for r in csv.DictReader(f)
                          if r['family'] in ('AIV_COMBINE_BLOCK', 'AIV_COMBINE_PACK_BLOCK')}
            self.assertEqual(blocks, {'AIV_COMBINE_BLOCK': ('11', 'block_send_completion'),
                                      'AIV_COMBINE_PACK_BLOCK': ('5', 'local_payload_preparation')})
            result = json.loads((Path(directory) / 'rank0000_timer.json').read_text())
            self.assertFalse(any(e['name'] == 'KERNEL_TIMING' for e in result['traceEvents']))

    def test_flat_rank_layout_and_legacy_json_conversion(self):
        raw = Raw(9)
        raw.event(5, 'AIV_COMBINE_BLOCK', 1350, 1900, tile=12, rows=3, urma=True)
        raw.event(5, 'AIV_COMBINE_PACK_BLOCK', 1300, 1700, tile=12, rows=3)
        raw.event(2, 'AIV_COMBINE_WAIT', 1150, 1200)
        rank = 17
        align = {'reference_cycle': 950, 'offset_cycles': 100}
        with TemporaryDirectory() as directory:
            path = Path(directory) / f'rank{rank:04d}_timer.json'
            for grouped in (False, True):
                timer.export_trace(raw, directory, rank, align, grouped=grouped)
                trace = json.loads(path.read_text())
                events = trace['traceEvents']
                self.assertEqual({e['pid'] for e in events}, {rank})
                self.assertFalse(any(e['name'] == 'process_name' for e in events))
                labels = [e for e in events if e['name'] == 'thread_name']
                sort = [e['args']['sort_index'] for e in events if e['name'] == 'thread_sort_index']
                self.assertEqual([e['tid'] for e in labels], list(range(32 * 6)))
                self.assertEqual(sort, list(range(32 * 6)))
                for core in range(32):
                    self.assertEqual([e['args']['name'] for e in labels[core*6:core*6+6]],
                                     [f'group_{core:02d}_{t}' for t in (*timer.TRACKS, 'AIV_1_Local_Payload')])
                by_name = {e['name']: e for e in events if e['ph'] != 'M'}
                combine = by_name['AIV_COMBINE_BLOCK_0']
                local = by_name['AIV_COMBINE_PACK_BLOCK_0']
                self.assertEqual((combine['tid'], local['tid']), (10, 11))
                self.assertEqual((local['ts'], local['dur']), (0.45, 0.4))
                if grouped:
                    self.assertFalse(any(n == 'KERNEL_TIMING' or '_WAIT' in n for n in by_name))

            # Old grouped JSON used one PID per core but the same TIDs and event times.
            legacy = json.loads(path.read_text())
            for e in legacy['traceEvents']:
                e['pid'] = rank * 32 + e['tid'] // 6
            legacy['traceEvents'][:0] = [
                dict(ph='M', name='process_name', pid=rank * 32 + core, tid=0,
                     args={'name': f'Rank {rank:04d} · AI Core {core:02d}'}) for core in range(32)]
            path.write_text(json.dumps(legacy))
            converted = timer.flatten_rank_json(path, Path(directory) / 'flat')
            self.assertEqual(json.loads(converted.read_text()), trace)
            self.assertEqual(json.loads(path.read_text()), legacy)

    def test_timer_off_measurement_requires_correct_mode_and_common_clock(self):
        import shutil
        from types import SimpleNamespace
        runner_path = Path(__file__).resolve().parents[1] / 'scripts/run_megamoe_ep64.py'
        runner_spec = importlib.util.spec_from_file_location('ep64_timer_off', runner_path)
        runner = importlib.util.module_from_spec(runner_spec)
        runner_spec.loader.exec_module(runner)
        args = SimpleNamespace(hosts=['node0'], num_processes=2, num_tokens=[32],
                               timer=0, measure_timer=True, clock_align=1, low_latency=1, routing='balanced')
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
            def verify():
                archived = output / 'msprof_json'
                if archived.exists():
                    shutil.rmtree(archived)
                for rank in range(2):
                    exported = case / f'rank{rank:04d}_msprof'
                    exported.mkdir(exist_ok=True)
                    (exported / 'msprof_fixture.json').write_text('{"traceEvents": []}')
                runner.verify(args, output)

            verify()
            measured = json.loads((output / 'kernel_distributions.json').read_text())[0]
            self.assertEqual(measured['timer'], 0)
            self.assertEqual(measured['rank_range_us']['p50'], 1.)
            path = case / 'rank0001_clock_samples.json'
            clocks['timer'] = 1
            path.write_text(json.dumps(clocks))
            with self.assertRaisesRegex(RuntimeError, 'configuration mismatch'):
                verify()
            clocks['timer'] = 0
            clocks['samples'][0]['reference_cycle'] += 1
            path.write_text(json.dumps(clocks))
            with self.assertRaisesRegex(RuntimeError, 'clock reference mismatch'):
                verify()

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

    def test_ep64_forwards_combine_exports_to_all_workers_without_env_file(self):
        from contextlib import redirect_stdout
        from io import StringIO
        import os
        import shlex
        import sys
        from unittest.mock import Mock, patch

        runner_path = Path(__file__).resolve().parents[1] / 'scripts/run_megamoe_ep64.py'
        runner_spec = importlib.util.spec_from_file_location('ep64_combine_env', runner_path)
        runner = importlib.util.module_from_spec(runner_spec)
        runner_spec.loader.exec_module(runner)
        exports = {
            'DG_MEGA_MOE_LL_COMBINE': 'mxfp8',
            'DG_LL_FP8_COMBINE': '1',
            'DG_LL_COMBINE_GMM2_QUANT': '1',
            'DG_LL_COMBINE_CACHE_SCALES': '1',
        }
        hosts = [f'192.0.2.{node}' for node in range(1, 9)]
        cli = ['runner', '--timer', '0', '--hosts', *hosts]
        job = Mock()
        job.poll.return_value = 0
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(sys, 'argv', cli), \
                    patch.dict(os.environ, exports, MEGAMOE_EP64_RESTRICTED_SSH='0', HCCL_IF_IP=hosts[0]), \
                    patch.object(runner, 'DEPLOYMENT', root / 'uninstalled'), patch.object(Path, 'cwd', return_value=root), \
                    patch.object(runner.signal, 'signal'), patch.object(runner, 'prepare_code', return_value=root), \
                    patch.object(runner, 'verify'), patch.object(runner.subprocess, 'Popen', return_value=job) as popen, \
                    patch.object(runner.subprocess, 'run'), redirect_stdout(StringIO()):
                runner.main()
            config_file, = root.glob('*/config.json')
            config = json.loads(config_file.read_text())
        self.assertIsNone(config['env_file'])
        self.assertEqual(popen.call_count, len(hosts))
        for key, value in exports.items():
            self.assertEqual(config['combine_env'][key], value)
        for node, call in enumerate(popen.call_args_list):
            command = call.args[0][-1]
            if node != 0:
                command = shlex.split(command)[-1]
            worker = shlex.split(next(line for line in command.splitlines() if line.startswith('setsid ')))
            env = worker[:worker.index(config['python'])]
            self.assertIn(f'RANK={node}', env)
            for key, value in exports.items():
                self.assertIn(f'{key}={value}', env)
            self.assertNotIn(f'HCCL_IF_IP={hosts[0]}', env)

    def test_fused_clock_callback_without_timer_reset_or_double_alignment(self):
        from contextlib import contextmanager
        from types import MethodType, SimpleNamespace
        source = Path(__file__).with_name('test_mega_moe.py').read_text(encoding='utf-8')
        cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == 'MegaMoECase')
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'run_fused')
        events = []
        backends = []
        class Clock:
            @contextmanager
            def launch(self, _operation):
                events.append('context')
                yield {}, lambda: events.append('sleep')
                events.append('validated')
        def native(*_args, **kwargs):
            backends.append(kwargs['combine_urma'])
            if kwargs['before_launch'] is not None:
                kwargs['before_launch']()
            events.append('kernel')
        scope = dict(deep_gemm=SimpleNamespace(fp8_fp4_mega_moe=native))
        exec(compile(ast.Module(body=[method], type_ignores=[]), 'run_fused', 'exec'), scope)
        case = SimpleNamespace(clock_align=Clock(), y=object(), rms_weight=None, rms_eps=None,
                               transformed_l1_weights=None, transformed_l2_weights=None,
                               transformed_shared_l1_weights=None, transformed_shared_l2_weights=None,
                               buffer=None, activation_clamp=10, combine_urma=False)
        case.run_fused = MethodType(scope['run_fused'], case)
        buffer = SimpleNamespace(zero_=lambda: events.append('zero'))
        self.assertIs(case.run_fused(timer=buffer, combine_urma=True), case.y)
        self.assertEqual(events, ['context', 'sleep', 'kernel', 'validated'])
        events.clear()
        case.run_fused(before_launch=lambda: events.append('supplied'))
        self.assertEqual(events, ['supplied', 'kernel'])
        events.clear()
        case.clock_align = None
        case.run_fused()
        self.assertEqual(events, ['kernel'])
        self.assertEqual(backends, [True, False, False])

    def test_clock_offset_uses_minimum_valid_rtt(self):
        source = TIMER_MODULE.with_name('clock_align.py').read_text(encoding='utf-8')
        function = next(n for n in ast.parse(source).body
                        if isinstance(n, ast.FunctionDef) and n.name == 'estimate_offset')
        scope = {}
        exec(compile(ast.Module(body=[function], type_ignores=[]), 'estimate_offset', 'exec'), scope)
        self.assertEqual(scope['estimate_offset']([(100, 220, 230, 120), (200, 306, 308, 210)]), (102, 4))
        self.assertEqual(scope['estimate_offset']([(200, 100, 104, 210)]), (-103, 3))
        self.assertIsNone(scope['estimate_offset']([(100, 200, 210, 120), (0, 0, 0, 0)]))

    def test_native_trace_supports_shared_clock_reference(self):
        alignment = dict(reference_cycle=900, offset_cycles=100, release_skew_cycles=1)
        with TemporaryDirectory() as directory:
            self.assertEqual(timer.export_trace(Raw(), directory, clock_alignment=alignment), 96)
            trace = json.loads((Path(directory) / 'rank0000_timer.json').read_text())
        self.assertEqual(trace['metadata']['timer_protocol'], timer.TIMER_PROTOCOL_VERSION)
        self.assertEqual(trace['metadata']['clock_alignment'], alignment)
        first = next(e for e in trace['traceEvents'] if e['ph'] in ('X', 'i'))
        self.assertEqual((first['ts'], first['args']['duration_us']), (.2, 5.))

    def test_runner_accepts_trace_with_clock_alignment(self):
        from types import SimpleNamespace
        runner_path = Path(__file__).resolve().parents[1] / 'scripts/run_megamoe_ep64.py'
        runner_spec = importlib.util.spec_from_file_location('ep64_v4', runner_path)
        runner = importlib.util.module_from_spec(runner_spec)
        runner_spec.loader.exec_module(runner)
        args = SimpleNamespace(hosts=['node0'], num_processes=2, num_tokens=[32],
                               timer=1, measure_timer=False, clock_align=1, low_latency=1, routing='balanced')
        alignment = dict(reference_cycle=900, offset_cycles=100, release_skew_cycles=1)
        with TemporaryDirectory() as directory:
            output = Path(directory)
            case = output / 'node00/case001_bs32_shared1'
            for rank in range(2):
                timer.export_trace(Raw(), case, rank=rank, clock_alignment=alignment)
            runner.verify(args, output)
            summary = json.loads((output / 'timer_summary.json').read_text())
            self.assertEqual([row['kernel_us'] for row in summary], [5., 5.])
            self.assertTrue(all(row['clock_alignment'] == alignment for row in summary))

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
        raw = Raw(9)
        raw.event(0, 'AIC_SHARED_GMM1_ISSUE', 1500, 2000)
        raw.event(0, 'AIC_GMM1_WAIT', 1100, 1200)
        raw.event(3, 'AIC_GMM2_WAIT', 1200, 1500)
        raw.data[4], raw.data[5] = 1050, 1100  # Fixed AIC_METADATA_WAIT.
        raw.event(1, 'AIV_GMM1_PROLOGUE_ISSUE', 2000, 3200)
        raw.event(2, 'AIV_SHARED_GMM2_WAIT', 4500, 5000)
        raw.event(2, 'AIV_DISPATCH_BLOCK', 3250, 3900, tile=7, rows=8, pairs=2)
        raw.event(2, 'AIV_SWIGLU_TILE', 3300, 3700, tile=6, n=13, rows=256)
        raw.event(2, 'AIV_SHARED_SWIGLU_TILE', 1700, 2000, tile=0, n=1, rows=17)
        raw.event(2, 'AIV1_SCHED_POLL', 2150, 3050)
        raw.event(5, 'AIV_COMBINE_BLOCK', 3550, 5100, tile=4, phase=2, rows=3, urma=True)
        with TemporaryDirectory() as directory:
            count = timer.export_trace(raw, directory, 12)
            stem = Path(directory) / 'rank0012_timer'
            result = json.loads(stem.with_suffix('.json').read_text())
            with stem.with_suffix('.csv').open(newline='') as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual(count, len(rows))
        self.assertEqual(result['metadata']['raw_event_count'], count)
        self.assertEqual(result['metadata']['kernel_span_us'], 5)
        tracks = [e for e in result['traceEvents'] if e['name'] == 'thread_name']
        self.assertEqual({e['pid'] for e in result['traceEvents']}, {12})
        self.assertEqual([e['tid'] for e in tracks], list(range(160)))
        self.assertEqual([e['args']['name'] for e in tracks[:5]],
                         ['group_00_AIC_0', 'group_00_AIV_0', 'group_00_AIV_1_Dispatch',
                          'group_00_AIV_1_SwiGLU', 'group_00_AIV_1_Combine'])
        order = [e['args']['sort_index'] for e in result['traceEvents'] if e['name'] == 'thread_sort_index']
        self.assertEqual(order, list(range(160)))
        events = [e for e in result['traceEvents'] if e['ph'] in ('X', 'i')]
        self.assertEqual(result['metadata']['visible_event_count'], len(events))
        self.assertFalse(any('_WAIT' in e['name'] for e in events if e['tid'] % 5 == 0))
        self.assertEqual({r['family'] for r in rows if r['lane'] == 'AIC' and r['family'].endswith('_WAIT')},
                         {'AIC_METADATA_WAIT', 'AIC_GMM1_WAIT', 'AIC_GMM2_WAIT'})
        by_name = {e['name']: e for e in events}
        self.assertNotIn('AIV1_SCHED_POLL_0', by_name)
        dispatch = by_name['AIV_DISPATCH_BLOCK_0']
        self.assertEqual((dispatch['tid'], dispatch['ts'], dispatch['dur']), (2, 2.25, 0.65))
        self.assertEqual((dispatch['args']['m_block'], dispatch['args']['dispatch_pairs']), (7, 2))
        self.assertEqual(by_name['AIV_SWIGLU_TILE_0']['args']['n_block'], 13)
        self.assertEqual(by_name['AIV_SHARED_SWIGLU_TILE_0']['tid'], 3)
        combine = by_name['AIV_COMBINE_BLOCK_0']
        self.assertEqual((combine['tid'], combine['args']['pass_id'], combine['args']['completion']), (9, 2, 'CQ+MTE3'))

    def test_archived_v10_passive_markers_and_tile_start_points(self):
        raw = Raw(10)
        raw.event(2, 'AIV_DISPATCH_BLOCK', 1000, 1700, rows=2, pairs=1)
        raw.event(2, 'AIV_SWIGLU_TILE', 1200, 1600, n=2)
        for i, name in enumerate(timer.SEND_MARKERS):
            raw.event(2, name, 1500 + i * 100, 0)  # No end-slot store for instant events.
        with TemporaryDirectory() as tmp:
            timer.export_trace(raw, tmp, grouped=True)
            trace = json.loads((Path(tmp) / 'rank0000_timer.json').read_text())
        self.assertEqual(trace['metadata']['timer_protocol'], 10)
        rows = {e['name']: e for e in trace['traceEvents'] if e['ph'] != 'M'}
        for i, name in enumerate(timer.SEND_MARKERS):
            e = rows[f'{name}_0']
            self.assertEqual((e['ph'], e['s'], e['tid'], e['ts']), ('i', 't', 4, (500 + 100*i)/1000))
            self.assertNotIn('dur', e)
        self.assertEqual(rows['AIV_DISPATCH_BLOCK_0']['cat'], 'issue')
        self.assertEqual(rows['AIV_SWIGLU_TILE_0']['cat'], 'issue')
        self.assertNotIn('AIV_COMBINE_PACK_BLOCK', raw.names)
        self.assertEqual(sum(e['name']=='thread_name' for e in trace['traceEvents']), 160)

    def test_one_bar_and_true_submissions_on_each_active_track(self):
        raw = Raw()
        def repeat(lane, name, stamps):
            raw.event(lane, name, stamps[0], 0, count=len(stamps))
            base = lane*raw.clocks + 2*(len(timer.FIXED_NAMES) + raw.names.index(name)*timer.MAX_DYNAMIC_ITER)
            for i, stamp in enumerate(stamps):
                raw.data[base + 2*i] = stamp
        raw.event(2, 'AIV_DISPATCH_BLOCK', 1050, 1700, rows=3, pairs=1)
        repeat(2, 'AIV_DISPATCH_SUBMIT', [1060, 1610])
        raw.event(2, 'AIV_SWIGLU_TILE', 1200, 1600)
        raw.event(2, 'AIV_SHARED_SWIGLU_TILE', 2000, 2400)
        repeat(2, 'AIV_SWIGLU_SUBMIT', [1250, 1450, 2050])
        repeat(2, 'AIV_COMBINE_URMA_WRITE_QUEUED', [2530, 2800])
        repeat(2, 'AIV_COMBINE_URMA_SUBMIT', [2900])
        repeat(2, 'AIV_COMBINE_URMA_DONE', [3050])
        repeat(2, 'AIV_COMBINE_MTE_SUBMIT', [2600, 2800])
        repeat(2, 'AIV_COMBINE_MTE_DONE', [3250])
        # An unfinished second core must not borrow another core's DONE.
        repeat(5, 'AIV_COMBINE_URMA_SUBMIT', [3000])
        with TemporaryDirectory() as tmp:
            timer.export_trace(raw, tmp, rank=7, grouped=True)
            trace = json.loads((Path(tmp) / 'rank0007_timer.json').read_text())
            with (Path(tmp) / 'rank0007_timer.csv').open() as f:
                csv_rows = list(csv.DictReader(f))
        events = [e for e in trace['traceEvents'] if e['ph'] != 'M']
        bars = {e['name']: e for e in events if e['ph'] == 'X'}
        self.assertEqual(len([e for e in events if e['ph']=='X']), 3)
        for name, tid, start, end, dots in [('Dispatch',2,1050,1700,2),('SwiGLU',3,1200,2400,3),
                                             ('Combine',4,2530,3250,7)]:
            bar = bars[name]
            self.assertEqual((bar['pid'],bar['tid']), (7,tid))
            self.assertAlmostEqual(bar['ts'], (start-1000)/1000)
            self.assertAlmostEqual(bar['dur'], (end-start)/1000)
            self.assertEqual(sum(e['ph']=='i' and e['tid']==tid for e in events),dots)
        self.assertEqual(bars['Dispatch']['args']['dispatch_pairs'],1)
        self.assertEqual(trace['metadata']['visible_event_count'],len(events))
        self.assertEqual(trace['metadata']['raw_event_count'],len(csv_rows))
        self.assertTrue(any(r['family']=='AIV_SHARED_SWIGLU_TILE' for r in csv_rows))

    def test_existing_v10_json_gains_bars_without_changing_clock_alignment(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'rank0007_timer.json'
            trace = dict(metadata=dict(timer_protocol=10,clock_alignment={'offset_cycles':7}), traceEvents=[
                dict(ph='X',name='AIV_DISPATCH_BLOCK_0',pid=7,tid=2,ts=3.25,dur=2.5,args={'dispatch_pairs':1}),
                dict(ph='i',s='t',name='AIV_COMBINE_URMA_SUBMIT_0',pid=7,tid=4,ts=4.0),
                dict(ph='i',s='t',name='AIV_COMBINE_URMA_DONE_0',pid=7,tid=4,ts=7.0)])
            path.write_text(json.dumps(trace))
            out = timer.flatten_rank_json(path, Path(tmp)/'out')
            new = json.loads(out.read_text())
            self.assertEqual(new['metadata']['clock_alignment'], trace['metadata']['clock_alignment'])
            self.assertEqual([(e['name'],e['dur']) for e in new['traceEvents'] if e['ph']=='X'],
                             [('Dispatch',2.5),('Combine',3.0)])
            out2 = timer.flatten_rank_json(out, Path(tmp)/'again')
            self.assertEqual(new,json.loads(out2.read_text()))

    def test_reused_v10_buffer_ignores_stale_fixed_and_dynamic_slots(self):
        raw = Raw()
        # AIC metadata wait and an old dynamic span from a preceding launch.
        raw.data[4], raw.data[5] = 11, 22
        raw.event(0, 'AIC_GMM1_ISSUE', 25, 80, count=0)
        self.assertEqual(len(timer.decode(raw)), timer.N_CORE_COUNT)
        raw.data[raw.clocks - 2] |= 1 << 2
        with self.assertRaisesRegex(ValueError, 'invalid AIC_METADATA_WAIT'):
            timer.decode(raw)

    def test_legacy_dispatch_keeps_issue_semantics(self):
        class Legacy(Raw):
            def __len__(self):
                return timer.V4_BUFFER_SIZE
        raw = Legacy()
        _, _, _, tags, clocks, counts, _, _ = timer._dimensions(4)
        raw.data.clear()
        for lane in range(timer.N_CORE_COUNT):
            pos = lane * clocks
            raw.data.update({pos: 1000, pos + 1: 6000, pos + clocks - 1: 4})
        raw.data[timer.N_CORE_COUNT * clocks + 2 * counts + 1] = 1
        offset = 2 * clocks + 2 * (len(timer.FIXED_NAMES) + timer.MAX_DYNAMIC_ITER)
        raw.data[offset], raw.data[offset + 1] = 1200, 1600
        raw.data[timer.N_CORE_COUNT * (clocks + counts) + (2 * len(tags) + 1) * timer.MAX_TAGGED_ITER] = 17
        with TemporaryDirectory() as directory:
            timer.export_trace(raw, directory)
            result = json.loads((Path(directory) / 'rank0000_timer.json').read_text())
        self.assertEqual(result['metadata']['timer_protocol'], 4)
        issue = next(e for e in result['traceEvents'] if e['name'] == 'AIV_DISPATCH_ISSUE_0')
        self.assertEqual((issue['tid'], issue['cat'], issue['args']['dispatch_rows']), (2, 'issue', 2))

    def test_wrong_protocol_or_truncated_capture_is_rejected(self):
        raw = Raw()
        raw.data[timer.VERSION_OFFSET] = 2
        with self.assertRaisesRegex(ValueError, 'timer version'):
            timer.decode(raw)
        raw.data[timer.VERSION_OFFSET] = timer.TIMER_PROTOCOL_VERSION
        raw.event(2, 'AIV_DISPATCH_BLOCK', 1600, 1800, timer.MAX_DYNAMIC_ITER + 1)
        with self.assertRaisesRegex(ValueError, 'truncated'):
            timer.decode(raw)
        with self.assertRaisesRegex(ValueError, 'int64 values'):
            timer.decode([])

    def test_wrong_lane_and_unpaired_events_are_rejected(self):
        raw = Raw()
        raw.event(0, 'AIV_DISPATCH_BLOCK', 1600, 1800)
        with self.assertRaisesRegex(ValueError, 'unexpected event'):
            timer.decode(raw)
        raw = Raw()
        raw.event(2, 'AIV_DISPATCH_BLOCK', 1600, 0)
        with self.assertRaisesRegex(ValueError, 'invalid .* range'):
            timer.decode(raw)

    def test_gmm_capture_rejects_missing_tile_tag(self):
        raw = Raw()
        raw.event(0, 'AIC_GMM1_ISSUE', 1600, 1800)
        raw.data[timer.N_TIMING_COUNT_END] = 0
        with self.assertRaisesRegex(ValueError, 'invalid .* tile tag'):
            timer.decode(raw)


if __name__ == '__main__':
    unittest.main()
