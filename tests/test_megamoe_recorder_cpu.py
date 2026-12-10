"""验证 TileXR 事件流配对、分段和 v8 标签兼容，不需要 NPU。"""
import importlib.util
import json
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory

spec = importlib.util.spec_from_file_location(
    'recorder_timer', Path(__file__).resolve().parents[1] / 'deep_gemm/mega/timer.py')
timer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(timer)


class RecorderRaw:
    def __init__(self):
        self.data = {}
        for i, value in enumerate((2, 88, 1, timer.LOGICAL_STREAM_COUNT,
                                   timer.RECORDS_PER_SEGMENT, timer.RECORDS_PER_SEGMENT, 16, 0)):
            self.u32(i, value)
        for lane in range(timer.N_CORE_COUNT):
            self.records(lane, [(1, 1000), (2, 6000)])

    def __len__(self):
        return timer.TOTAL_BUFFER_SIZE

    def __getitem__(self, index):
        return self.data.get(index, 0)

    def u32(self, word, value):
        index, half = divmod(word, 2)
        shift = half * 32
        self.data[index] = (self.data.get(index, 0) & ~(0xffffffff << shift)) | (value << shift)

    def records(self, lane, events):
        for segment in range(timer.SEGMENTS_PER_LANE):
            stream = lane * timer.SEGMENTS_PER_LANE + segment
            part = events[segment * timer.RECORDS_PER_SEGMENT:(segment + 1) * timer.RECORDS_PER_SEGMENT]
            self.u32(timer.STATES_OFFSET * 2 + stream * 16, 2 if part else 0)
            self.u32(timer.COUNTS_OFFSET * 2 + stream * 16, len(part))
            for slot, (event, cycle) in enumerate(part):
                pos = stream * timer.RECORDS_PER_SEGMENT + slot
                self.data[timer.TIMESTAMPS_OFFSET + pos] = cycle
                self.u32(timer.EVENT_IDS_OFFSET * 2 + pos, event)

    def event(self, family):
        return 1 + 2 * (len(timer.FIXED_NAMES) + timer.DYNAMIC_NAMES.index(family))


class RecorderTests(unittest.TestCase):
    def test_repeated_markers_keep_tags_and_clock_alignment(self):
        raw = RecorderRaw()
        family = 'AIV_COMBINE_BLOCK'
        event = raw.event(family)
        raw.records(2, [(1, 1000), (event, 2000), (event + 1, 2500),
                        (event, 3000), (event + 1, 4000), (2, 6000)])
        raw.data[timer.FAMILY_COUNTS_OFFSET + 2 * timer.DYNAMIC_ITER_PER_CORE + timer.DYNAMIC_NAMES.index(family)] = 2
        tag = timer.RECORDER_WORK_TAG_BASE + 3 * timer.MAX_DYNAMIC_ITER
        raw.data[tag] = 3 | 8 << 40 | 1 << 50 | 1 << 56
        raw.data[tag + 1] = 7 | 4 << 40 | 2 << 50
        with TemporaryDirectory() as directory:
            timer.export_trace(raw, directory, clock_alignment=dict(reference_cycle=900, offset_cycles=100))
            trace = json.loads((Path(directory) / 'rank0000_timer.json').read_text())
        self.assertEqual(trace['metadata']['timer_protocol'], 9)
        events = [e for e in trace['traceEvents'] if e['name'].startswith(family)]
        self.assertEqual([e['args']['m_block'] for e in events], [3, 7])
        self.assertEqual([e['args']['completion'] for e in events], ['CQ+MTE3', 'MTE3'])
        self.assertEqual((events[0]['ts'], events[0]['dur']), (1.2, .5))

    def test_segment_boundary_preserves_all_intervals(self):
        raw = RecorderRaw()
        events = [(1, 1000)]
        # 四个事件族各 8192 对，跨越 SDK 单 lane 的 65536 marker 边界。
        for family in ('AIC_GMM1_WAIT', 'AIC_GMM2_WAIT', 'AIC_GMM2_ISSUE', 'AIC_SHARED_GMM1_ISSUE'):
            event = raw.event(family)
            for _ in range(timer.MAX_DYNAMIC_ITER):
                events.extend(((event, 2000), (event + 1, 3000)))
            raw.data[timer.FAMILY_COUNTS_OFFSET + timer.DYNAMIC_NAMES.index(family)] = timer.MAX_DYNAMIC_ITER
        # 按时间排序保留同族的起止顺序，包络包含全部区间。
        events = [(1, 1000)] + [(e, 2000 + i) for i, (e, _) in enumerate(events[1:])] + [(2, 100000)]
        raw.records(0, events)
        self.assertEqual(len(timer.decode(raw)), timer.N_CORE_COUNT + 4 * timer.MAX_DYNAMIC_ITER)

    def test_incomplete_overflow_unknown_and_unpaired_are_rejected(self):
        for offset, value in ((timer.STATES_OFFSET, 1), (timer.DROPPED_OFFSET, 1),
                              (timer.COUNTS_OFFSET, timer.RECORDS_PER_SEGMENT + 1)):
            raw = RecorderRaw()
            raw.u32(offset * 2, value)
            with self.assertRaisesRegex(ValueError, 'incomplete/truncated'):
                timer.decode(raw)
        for events in ([(1, 1000), (9999, 3000), (2, 6000)],
                       [(1, 1000), (raw.event('AIC_GMM2_WAIT'), 3000), (2, 6000)]):
            raw = RecorderRaw()
            raw.records(0, events)
            with self.assertRaisesRegex(ValueError, 'invalid Recorder event|unpaired'):
                timer.decode(raw)

    def test_ep64_runner_accepts_v9_trace_with_clock(self):
        from types import SimpleNamespace
        path = Path(__file__).resolve().parents[1] / 'scripts/run_megamoe_ep64.py'
        spec = importlib.util.spec_from_file_location('recorder_runner', path)
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        args = SimpleNamespace(hosts=['node0'], num_processes=2, num_tokens=[32], timer=1,
                               measure_timer=False, clock_align=1, low_latency=1, routing='balanced')
        clock = dict(reference_cycle=900, offset_cycles=100, release_skew_cycles=1)
        with TemporaryDirectory() as directory:
            output = Path(directory)
            case = output / 'node00/case001_bs32_shared1'
            for rank in range(2):
                timer.export_trace(RecorderRaw(), case, rank=rank, clock_alignment=clock)
            runner.verify(args, output)
            summary = json.loads((output / 'timer_summary.json').read_text())
        self.assertEqual([r['kernel_us'] for r in summary], [5., 5.])
        self.assertTrue(all(r['clock_alignment'] == clock for r in summary))


if __name__ == '__main__':
    unittest.main()
