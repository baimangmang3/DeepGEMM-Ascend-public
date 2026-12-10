"""分配 TileXR RecordMarker 计时缓冲并解码；离线兼容 v4/v8，不依赖 torch。"""

import argparse
from array import array
import csv
import json
import struct
from collections import deque
from pathlib import Path
import sys


# Keep in sync with include/deep_gemm/mega_moe_timer.hpp.
TIMER_PROTOCOL_VERSION = 9
LEGACY_PROTOCOL_VERSION = 8
FIXED_NAMES = [
    'KERNEL_TIMING', 'AIV_METADATA', 'AIC_METADATA_WAIT', 'AIC_END_SYNC',
    'AIV_FINAL_CROSS_RANK_WAIT', 'AIV_OUTPUT_SYNC', 'AIV_FINAL_REDUCE_POLL',
]
DYNAMIC_NAMES_V4 = [
    'AIV_DISPATCH_WAIT', 'AIV_DISPATCH_ISSUE', 'AIV_DISPATCH_SYNC',
    'AIV_GMM1_PROLOGUE_ISSUE', 'AIV_GMM2_PROLOGUE_ISSUE', 'AIC_GMM1_WAIT',
    'AIC_GMM2_WAIT', 'AIC_GMM1_ISSUE', 'AIC_GMM2_ISSUE', 'AIC_SHARED_GMM1_ISSUE',
    'AIC_SHARED_GMM2_ISSUE', 'AIV_SWIGLU_ISSUE', 'AIV_SHARED_SWIGLU_ISSUE',
    'AIV_COMBINE_WAIT', 'AIV_SHARED_GMM2_WAIT', 'AIV_COMBINE_ISSUE', 'AIV_REDUCE_ISSUE',
    'AIV1_SCHED_POLL',
]
WORK_FAMILIES = ('AIV_DISPATCH_BLOCK', 'AIV_SWIGLU_TILE', 'AIV_SHARED_SWIGLU_TILE', 'AIV_COMBINE_BLOCK')
LEGACY_ISSUES = ('AIV_DISPATCH_ISSUE', 'AIV_SWIGLU_ISSUE', 'AIV_SHARED_SWIGLU_ISSUE', 'AIV_COMBINE_ISSUE')
_REPLACEMENTS = dict(zip(LEGACY_ISSUES, WORK_FAMILIES))
DYNAMIC_NAMES = [_REPLACEMENTS.get(name, name) for name in DYNAMIC_NAMES_V4]
MAX_DYNAMIC_ITER = 8192
N_CORE_COUNT = 96
COUNTERS_PER_CORE = ((len(FIXED_NAMES) + len(DYNAMIC_NAMES) * MAX_DYNAMIC_ITER) * 2 + 15) // 16 * 16
DYNAMIC_ITER_PER_CORE = (len(DYNAMIC_NAMES) + 15) // 16 * 16
N_TIMING_COUNTER = N_CORE_COUNT * COUNTERS_PER_CORE
N_TIMING_COUNT_END = N_TIMING_COUNTER + N_CORE_COUNT * DYNAMIC_ITER_PER_CORE
MAX_TAGGED_ITER = 256
TAG_FAMILIES_V4 = ('AIV_DISPATCH_WAIT', 'AIV_DISPATCH_ISSUE', 'AIV_DISPATCH_SYNC', 'AIC_GMM1_ISSUE')
TAG_FAMILIES = ('AIV_DISPATCH_WAIT', 'AIV_DISPATCH_SYNC', 'AIC_GMM1_ISSUE')
TAGS_PER_CORE = len(TAG_FAMILIES) * MAX_TAGGED_ITER
V4_BUFFER_SIZE = N_TIMING_COUNT_END + N_CORE_COUNT * len(TAG_FAMILIES_V4) * MAX_TAGGED_ITER
WORK_TAG_BASE = N_TIMING_COUNT_END + N_CORE_COUNT * TAGS_PER_CORE
WORK_TAGS_PER_CORE = len(WORK_FAMILIES) * MAX_DYNAMIC_ITER
V8_BUFFER_SIZE = WORK_TAG_BASE + (N_CORE_COUNT // 3) * WORK_TAGS_PER_CORE
# v9：SDK DeviceView ABI 2，五个分段保留原每类 8192 个区间的最坏容量。
RECORDS_PER_SEGMENT = 65536
MAX_MARKERS_PER_LANE = 2 * (len(FIXED_NAMES) + len(DYNAMIC_NAMES) * MAX_DYNAMIC_ITER)
SEGMENTS_PER_LANE = (MAX_MARKERS_PER_LANE + RECORDS_PER_SEGMENT - 1) // RECORDS_PER_SEGMENT
LOGICAL_STREAM_COUNT = N_CORE_COUNT * SEGMENTS_PER_LANE
TIMESTAMPS_OFFSET = 128 // 8
EVENT_IDS_OFFSET = TIMESTAMPS_OFFSET + LOGICAL_STREAM_COUNT * RECORDS_PER_SEGMENT
COUNTS_OFFSET = EVENT_IDS_OFFSET + LOGICAL_STREAM_COUNT * RECORDS_PER_SEGMENT // 2
DROPPED_OFFSET = COUNTS_OFFSET + LOGICAL_STREAM_COUNT * 8
STATES_OFFSET = DROPPED_OFFSET + LOGICAL_STREAM_COUNT * 8
FAMILY_COUNTS_OFFSET = STATES_OFFSET + LOGICAL_STREAM_COUNT * 8
TAGS_OFFSET = FAMILY_COUNTS_OFFSET + N_CORE_COUNT * DYNAMIC_ITER_PER_CORE
RECORDER_WORK_TAG_BASE = TAGS_OFFSET + N_CORE_COUNT * TAGS_PER_CORE
TOTAL_BUFFER_SIZE = RECORDER_WORK_TAG_BASE + (N_CORE_COUNT // 3) * WORK_TAGS_PER_CORE

VERSION_OFFSET = COUNTERS_PER_CORE - 1
CYCLES_PER_US = 1000  # asc_get_system_cycle uses the 1 GHz system counter.

LANES = ('AIC', 'AIV0', 'AIV1')
TRACKS = ('AIC_0', 'AIV_0', 'AIV_1_Dispatch', 'AIV_1_SwiGLU', 'AIV_1_Combine')
WORK_TRACK = dict(zip(WORK_FAMILIES, (2, 3, 3, 4)))
AIV0_ONLY = {'AIV_METADATA', 'AIV_GMM1_PROLOGUE_ISSUE', 'AIV_GMM2_PROLOGUE_ISSUE'}
AIV_BOTH = {'AIV_REDUCE_ISSUE', 'AIV_FINAL_CROSS_RANK_WAIT', 'AIV_OUTPUT_SYNC', 'AIV_FINAL_REDUCE_POLL'}
ENVELOPES = {'KERNEL_TIMING', 'AIV1_SCHED_POLL', 'AIV_FINAL_REDUCE_POLL'}


def allocate_timer(device):
    import torch

    timer = torch.zeros(TOTAL_BUFFER_SIZE, dtype=torch.int64, device=device)
    base = timer.data_ptr()
    descriptor = struct.pack('<8I7Q', 2, 88, 1, LOGICAL_STREAM_COUNT,
                             RECORDS_PER_SEGMENT, RECORDS_PER_SEGMENT, 16, 0,
                             *(base + offset * 8 for offset in
                               (TIMESTAMPS_OFFSET, EVENT_IDS_OFFSET, COUNTS_OFFSET, DROPPED_OFFSET, STATES_OFFSET)),
                             0, 1)
    header = torch.tensor(list(descriptor), dtype=torch.uint8, device=device)
    timer.view(torch.uint8)[:len(descriptor)].copy_(header)
    return timer


def reset_timer(timer):
    """每次 launch 前只清计数、状态和标签，保留绑定本 tensor 的描述符。"""
    timer[COUNTS_OFFSET:].zero_()



def category(family):
    if family in WORK_FAMILIES:
        return 'completion'
    if family.endswith('_ISSUE'):
        return 'issue'
    if family.endswith('_WAIT'):
        return 'native_wait'
    if family.endswith('_SYNC'):
        return 'native_sync'
    if family.endswith('_POLL'):
        return 'poll_envelope'
    return 'scalar_envelope'


def _work_tag(raw, core, family, index):
    pos = WORK_TAG_BASE + core * WORK_TAGS_PER_CORE + WORK_FAMILIES.index(family) * MAX_DYNAMIC_ITER + index
    tag = int(raw[pos])
    block, n = tag & 0xffffff, (tag >> 24) & 0xffff
    rows, phase, pairs = (tag >> 40) & 0x3ff, (tag >> 50) & 3, (tag >> 52) & 15
    urma = (tag >> 56) & 1
    if tag >> 57 or not 1 <= rows <= 256 or pairs * 2 > rows:
        raise ValueError(f'invalid {family}[{index}] work tag {tag}')
    args = dict(m_block=block, rows=rows)
    if family in ('AIV_SWIGLU_TILE', 'AIV_SHARED_SWIGLU_TILE'):
        args['n_block'] = n
    else:
        args['pass_id'] = phase
        if family == 'AIV_DISPATCH_BLOCK':
            args['dispatch_pairs'] = pairs
        else:
            args['completion'] = 'CQ+MTE3' if urma else 'MTE3'
    return args


def _decode_native(raw, rank):
    if len(raw) not in (V4_BUFFER_SIZE, V8_BUFFER_SIZE):
        raise ValueError(f'rank {rank}: expected {V4_BUFFER_SIZE} or {V8_BUFFER_SIZE} int64 values, got {len(raw)}')
    legacy = len(raw) == V4_BUFFER_SIZE
    protocol = 4 if legacy else LEGACY_PROTOCOL_VERSION
    dynamic = DYNAMIC_NAMES_V4 if legacy else DYNAMIC_NAMES
    tags = TAG_FAMILIES_V4 if legacy else TAG_FAMILIES
    events = []
    for lane in range(N_CORE_COUNT):
        core, lane_idx = divmod(lane, len(LANES))
        base = lane * COUNTERS_PER_CORE
        count_base = N_TIMING_COUNTER + lane * DYNAMIC_ITER_PER_CORE
        version = int(raw[base + VERSION_OFFSET])
        if version != protocol:
            raise ValueError(f'rank {rank} lane {lane}: timer version {version}, expected {protocol}; '
                             'check that the kernel finished and the wheel/JIT headers match the decoder')
        first, last = int(raw[base]), int(raw[base + 1])
        if not 0 < first <= last:
            raise ValueError(f'rank {rank} lane {lane}: invalid kernel clock range {first}, {last}')

        def record(family, index, slot, optional=False):
            start, end = int(raw[base + slot * 2]), int(raw[base + slot * 2 + 1])
            if optional and start == end == 0:
                return
            if not first <= start <= end <= last:
                raise ValueError(f'rank {rank} lane {lane}: invalid {family}[{index}] range {start}, {end}')
            if family.startswith('AIC_'):
                allowed = (0,)
            elif family in AIV0_ONLY:
                allowed = (1,)
            elif family in AIV_BOTH:
                allowed = (1, 2)
            elif family.startswith(('AIV_', 'AIV1_')):
                allowed = (2,)
            else:
                allowed = (0, 1, 2)
            if lane_idx not in allowed:
                raise ValueError(f'rank {rank} lane {lane}: unexpected event {family}')
            tile, rows = None, None
            args = {}
            if family in WORK_FAMILIES:
                args = _work_tag(raw, core, family, index)
                if family != 'AIV_SHARED_SWIGLU_TILE':
                    tile = args['m_block']
                if family == 'AIV_DISPATCH_BLOCK':
                    rows = args['rows']
            elif family in tags and 0 <= index < MAX_TAGGED_ITER:
                tag = int(raw[N_TIMING_COUNT_END + (lane * len(tags) + tags.index(family)) * MAX_TAGGED_ITER + index])
                if tag < 2 or (family != 'AIV_DISPATCH_ISSUE' and tag & 1):
                    raise ValueError(f'rank {rank} lane {lane}: missing or invalid {family}[{index}] tile tag {tag}')
                tile = (tag >> 1) - 1
                if family == 'AIV_DISPATCH_ISSUE':
                    rows = 1 + (tag & 1)
            events.append((rank, core, LANES[lane_idx], family, index, start, end, tile, rows, args))

        for slot, family in enumerate(FIXED_NAMES):
            record(family, -1, slot, optional=slot != 0)
        for event_type, family in enumerate(dynamic):
            count = int(raw[count_base + event_type])
            if not 0 <= count <= MAX_DYNAMIC_ITER:
                raise ValueError(f'rank {rank} lane {lane}: {family} count {count} exceeds capacity '
                                 f'{MAX_DYNAMIC_ITER} or is invalid; refusing a truncated trace')
            offset = len(FIXED_NAMES) + event_type * MAX_DYNAMIC_ITER
            for index in range(count):
                record(family, index, offset + index)
    return protocol, events


def _u32(raw, word):
    return (int(raw[word // 2]) >> (32 * (word % 2))) & 0xffffffff


def _decode_recorder(raw, rank):
    if len(raw) != TOTAL_BUFFER_SIZE:
        raise ValueError(f'rank {rank}: expected {TOTAL_BUFFER_SIZE} int64 values for timer v9')
    header = tuple(_u32(raw, i) for i in range(8))
    if header != (2, 88, 1, LOGICAL_STREAM_COUNT, RECORDS_PER_SEGMENT, RECORDS_PER_SEGMENT, 16, 0):
        raise ValueError(f'rank {rank}: invalid TileXR DeviceView header {header}')
    # 将 SDK 事件流恢复为原区间索引，复用 v8 的 lane、时间范围和标签校验。
    values = {}
    for lane in range(N_CORE_COUNT):
        base = lane * COUNTERS_PER_CORE
        values[base + VERSION_OFFSET] = LEGACY_PROTOCOL_VERSION
        pending = [deque() for _ in range(len(FIXED_NAMES) + len(DYNAMIC_NAMES))]
        started = [0] * len(pending)
        stopped = False
        previous = None
        for segment in range(SEGMENTS_PER_LANE):
            stream = lane * SEGMENTS_PER_LANE + segment
            state = _u32(raw, STATES_OFFSET * 2 + stream * 16)
            count = _u32(raw, COUNTS_OFFSET * 2 + stream * 16)
            dropped = _u32(raw, DROPPED_OFFSET * 2 + stream * 16)
            if state == 0 and count == dropped == 0:
                stopped = True
                continue
            if stopped or state != 2 or dropped or not 0 < count <= RECORDS_PER_SEGMENT:
                raise ValueError(f'rank {rank} lane {lane}: incomplete/truncated Recorder segment {segment}')
            if count < RECORDS_PER_SEGMENT:
                stopped = True
            for slot in range(count):
                pos = stream * RECORDS_PER_SEGMENT + slot
                cycle = int(raw[TIMESTAMPS_OFFSET + pos])
                event = _u32(raw, EVENT_IDS_OFFSET * 2 + pos)
                if not 1 <= event <= 2 * len(pending) or (previous is not None and cycle < previous):
                    raise ValueError(f'rank {rank} lane {lane}: invalid Recorder event {event}')
                previous = cycle
                family, end = divmod(event - 1, 2)
                if not end:
                    index = started[family]
                    if (family < len(FIXED_NAMES) and index) or index >= MAX_DYNAMIC_ITER:
                        raise ValueError(f'rank {rank} lane {lane}: duplicate/overflow Recorder event {event}')
                    started[family] += 1
                    pending[family].append((index, cycle))
                else:
                    if not pending[family]:
                        raise ValueError(f'rank {rank} lane {lane}: unpaired Recorder event {event}')
                    index, start = pending[family].popleft()
                    interval = family if family < len(FIXED_NAMES) else (
                        len(FIXED_NAMES) + (family - len(FIXED_NAMES)) * MAX_DYNAMIC_ITER + index)
                    values[base + interval * 2] = start
                    values[base + interval * 2 + 1] = cycle
        if any(pending):
            raise ValueError(f'rank {rank} lane {lane}: unpaired Recorder start')
        for family, name in enumerate(DYNAMIC_NAMES):
            declared = int(raw[FAMILY_COUNTS_OFFSET + lane * DYNAMIC_ITER_PER_CORE + family])
            if declared != started[len(FIXED_NAMES) + family]:
                raise ValueError(f'rank {rank} lane {lane}: {name} count mismatch or truncated Recorder trace')

    class NativeView:
        def __len__(self):
            return V8_BUFFER_SIZE

        def __getitem__(self, index):
            if N_TIMING_COUNTER <= index < N_TIMING_COUNT_END:
                return raw[FAMILY_COUNTS_OFFSET + index - N_TIMING_COUNTER]
            if N_TIMING_COUNT_END <= index < WORK_TAG_BASE:
                return raw[TAGS_OFFSET + index - N_TIMING_COUNT_END]
            if WORK_TAG_BASE <= index < V8_BUFFER_SIZE:
                return raw[RECORDER_WORK_TAG_BASE + index - WORK_TAG_BASE]
            return values.get(index, 0)

    return TIMER_PROTOCOL_VERSION, _decode_native(NativeView(), rank)[1]


def _decode(raw, rank):
    return _decode_recorder(raw, rank) if len(raw) == TOTAL_BUFFER_SIZE else _decode_native(raw, rank)


def decode(raw, rank=0):
    """Preserve the nine-field event tuple used by offline analysis."""
    return [event[:9] for event in _decode(raw, rank)[1]]


def _track(lane, family):
    if lane == 'AIC':
        return None if family.endswith('_WAIT') else 0
    if lane == 'AIV0':
        return 1
    return WORK_TRACK.get(_REPLACEMENTS.get(family, family))


def export_trace(raw, directory, rank=0, clock_alignment=None):
    """Write a lossless cycle CSV and compact Chrome/Perfetto JSON for one rank."""
    protocol, events = _decode(raw, rank)
    offset = clock_alignment['offset_cycles'] if clock_alignment else 0
    origin = clock_alignment['reference_cycle'] if clock_alignment else min(event[5] for event in events)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    stem = f'rank{rank:04d}_timer'
    with (directory / f'{stem}.csv').open('w', encoding='utf-8', newline='') as out:
        writer = csv.writer(out)
        details = ('m_block', 'n_block', 'pass_id', 'rows', 'dispatch_pairs', 'completion')
        writer.writerow(('rank', 'core', 'lane', 'family', 'local_index', 'start_cycle', 'end_cycle',
                         'routed_tile', 'dispatch_rows', 'category', *details))
        for event in events:
            writer.writerow((*event[:9], category(event[3]), *(event[9].get(k) for k in details)))

    with (directory / f'{stem}.json').open('w', encoding='utf-8') as out:
        # Stream JSON records: don't keep a second full list of Python event objects.
        out.write('{"traceEvents":[')
        for lane in range(N_CORE_COUNT // len(LANES) * len(TRACKS)):
            core, lane_idx = divmod(lane, len(TRACKS))
            label = TRACKS[lane_idx]
            for name, args in (('thread_name', {'name': f'group_{core:02d}_{label}'}),
                               ('thread_sort_index', {'sort_index': lane})):
                if lane or name != 'thread_name':
                    out.write(',')
                json.dump(dict(ph='M', name=name, pid=rank, tid=lane, args=args), out, separators=(',', ':'))
        visible = 0
        for _, core, lane, family, index, start, end, tile, rows, details in events:
            track = _track(lane, family)
            if track is None:
                continue
            name = family if index < 0 else f'{family}_{index}'
            tid = core * len(TRACKS) + track
            duration = (end - start) / CYCLES_PER_US
            event = dict(ph='X', name=name, cat=category(family), pid=rank, tid=tid,
                         ts=(start + offset - origin) / CYCLES_PER_US)
            if family in ENVELOPES:
                # 包络与实际工作重叠，用同轨标记保留区间，避免查看器再堆一层泳道。
                event.update(ph='i', s='t', args={'duration_us': duration})
            else:
                event['dur'] = duration
            if details:
                event['args'] = details
            if tile is not None:
                event.setdefault('args', {})['routed_tile'] = tile
                if rows is not None:
                    event['args']['dispatch_rows'] = rows
            out.write(',')
            json.dump(event, out, separators=(',', ':'))
            visible += 1
        out.write('],"metadata":')
        json.dump(dict(timer_protocol=protocol, cycles_per_us=CYCLES_PER_US,
                       raw_event_count=len(events), visible_event_count=visible,
                       origin_cycle=origin, clock_alignment=clock_alignment,
                       recorder='TileXR RecordMarker + DirectWriter' if protocol == 9 else None,
                       kernel_span_us=(max(event[6] for event in events if event[3] == 'KERNEL_TIMING') -
                                       min(event[5] for event in events if event[3] == 'KERNEL_TIMING')) / CYCLES_PER_US,
                       envelopes='Thread markers carry the full interval in args.duration_us',
                       clock='rank0-calibrated' if clock_alignment else 'rank-relative; not synchronized across ranks',
                       issue='Scalar command issue, not hardware completion',
                       poll='Scalar polling envelopes can include useful work; gaps are not proof of idle hardware',
                       dispatch_sync='payload drain and progress submission; GMM1 issue marks consumer observation',
                       tags=f'Work spans carry full M/N or pass tags. Early issue/wait tags cover {MAX_TAGGED_ITER} records.',
                       index='sequence within this lane and event family, not a global tile ID'),
                  out, separators=(',', ':'))
        out.write('}\n')
    return len(events)


def main():
    parser = argparse.ArgumentParser(description='Decode a little-endian int64 timer buffer without an NPU')
    parser.add_argument('raw', type=Path, help='raw snapshot, e.g. timer.cpu().numpy().tofile(path)')
    parser.add_argument('--out-dir', required=True, type=Path)
    parser.add_argument('--rank', default=0, type=int)
    args = parser.parse_args()
    size = args.raw.stat().st_size
    if size not in (V4_BUFFER_SIZE * 8, V8_BUFFER_SIZE * 8, TOTAL_BUFFER_SIZE * 8):
        parser.error(f'expected a v4, v8 or v{TIMER_PROTOCOL_VERSION} timer buffer')
    raw = array('q')
    with args.raw.open('rb') as stream:
        raw.fromfile(stream, size // 8)
    if sys.byteorder != 'little':
        raw.byteswap()
    print(f'{export_trace(raw, args.out_dir, args.rank)} events written to {args.out_dir}')


if __name__ == '__main__':
    main()
