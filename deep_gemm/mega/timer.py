"""Allocate and decode native MegaMoE traces. The decoder does not require torch."""

import argparse
from array import array
import csv
import json
from pathlib import Path
import sys
import struct


# Keep in sync with include/deep_gemm/mega_moe_timer.hpp.
TIMER_PROTOCOL_VERSION = 4
LEGACY_PROTOCOL_VERSION = 3
FIXED_NAMES = [
    'KERNEL_TIMING', 'AIV_METADATA', 'AIC_METADATA_WAIT', 'AIC_END_SYNC',
    'AIV_FINAL_CROSS_RANK_WAIT', 'AIV_OUTPUT_SYNC',
]
DYNAMIC_NAMES = [
    'AIV_DISPATCH_WAIT', 'AIV_DISPATCH_ISSUE', 'AIV_DISPATCH_SYNC',
    'AIV_GMM1_PROLOGUE_ISSUE', 'AIV_GMM2_PROLOGUE_ISSUE', 'AIC_GMM1_WAIT',
    'AIC_GMM2_WAIT', 'AIC_GMM1_ISSUE', 'AIC_GMM2_ISSUE', 'AIC_SHARED_GMM1_ISSUE',
    'AIC_SHARED_GMM2_ISSUE', 'AIV_SWIGLU_ISSUE', 'AIV_SHARED_SWIGLU_ISSUE',
    'AIV_COMBINE_WAIT', 'AIV_SHARED_GMM2_WAIT', 'AIV_COMBINE_ISSUE', 'AIV_REDUCE_ISSUE',
]
MAX_DYNAMIC_ITER = 8192
N_CORE_COUNT = 96
COUNTERS_PER_CORE = ((len(FIXED_NAMES) + len(DYNAMIC_NAMES) * MAX_DYNAMIC_ITER) * 2 + 15) // 16 * 16
DYNAMIC_ITER_PER_CORE = (len(DYNAMIC_NAMES) + 15) // 16 * 16
N_TIMING_COUNTER = N_CORE_COUNT * COUNTERS_PER_CORE
TOTAL_BUFFER_SIZE = N_TIMING_COUNTER + N_CORE_COUNT * DYNAMIC_ITER_PER_CORE
VERSION_OFFSET = COUNTERS_PER_CORE - 1
CYCLES_PER_US = 1000  # asc_get_system_cycle uses the 1 GHz system counter.

LANES = ('AIC', 'AIV0', 'AIV1')
AIV0_ONLY = {'AIV_METADATA', 'AIV_GMM1_PROLOGUE_ISSUE', 'AIV_GMM2_PROLOGUE_ISSUE'}
AIV_BOTH = {'AIV_REDUCE_ISSUE', 'AIV_FINAL_CROSS_RANK_WAIT', 'AIV_OUTPUT_SYNC'}


LEGACY_BUFFER_SIZE = TOTAL_BUFFER_SIZE
RECORDS_PER_LANE = 65536
TIMESTAMPS_OFFSET = 128
EVENT_IDS_OFFSET = TIMESTAMPS_OFFSET + N_CORE_COUNT * RECORDS_PER_LANE * 8
COUNTS_OFFSET = EVENT_IDS_OFFSET + N_CORE_COUNT * RECORDS_PER_LANE * 4
DROPPED_OFFSET = COUNTS_OFFSET + N_CORE_COUNT * 64
STATES_OFFSET = DROPPED_OFFSET + N_CORE_COUNT * 64
TOTAL_BUFFER_SIZE = (STATES_OFFSET + N_CORE_COUNT * 64) // 8
RECORDER_PROTOCOL_VERSION = TIMER_PROTOCOL_VERSION


def allocate_timer(device):
    """分配 TileXR ABI 2 缓冲区。native 每次 launch 清状态，禁止对整个 Tensor zero_。"""
    import torch

    timer = torch.empty(TOTAL_BUFFER_SIZE, dtype=torch.int64, device=device)
    base = timer.data_ptr()
    descriptor = struct.pack('<8I7Q', 2, 88, 1, N_CORE_COUNT, RECORDS_PER_LANE,
                             RECORDS_PER_LANE, 16, 0,
                             *(base + offset for offset in (TIMESTAMPS_OFFSET, EVENT_IDS_OFFSET,
                                                            COUNTS_OFFSET, DROPPED_OFFSET, STATES_OFFSET)),
                             0, 1)
    header = struct.unpack('<11q', descriptor)
    timer[:11].copy_(torch.tensor(header, dtype=torch.int64))
    return timer


def category(family):
    if family.endswith('_ISSUE'):
        return 'issue'
    if family.endswith('_WAIT'):
        return 'native_wait'
    if family.endswith('_SYNC'):
        return 'native_sync'
    return 'scalar_envelope'


def decode_v3(raw, rank=0):
    if len(raw) != LEGACY_BUFFER_SIZE:
        raise ValueError(f'rank {rank}: expected {LEGACY_BUFFER_SIZE} int64 values for timer v{LEGACY_PROTOCOL_VERSION}, got {len(raw)}')
    events = []
    for lane in range(N_CORE_COUNT):
        core, lane_idx = divmod(lane, len(LANES))
        base = lane * COUNTERS_PER_CORE
        count_base = N_TIMING_COUNTER + lane * DYNAMIC_ITER_PER_CORE
        version = int(raw[base + VERSION_OFFSET])
        if version != LEGACY_PROTOCOL_VERSION:
            raise ValueError(f'rank {rank} lane {lane}: timer version {version}, expected {LEGACY_PROTOCOL_VERSION}; '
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
            elif family.startswith('AIV_'):
                allowed = (2,)
            else:
                allowed = (0, 1, 2)
            if lane_idx not in allowed:
                raise ValueError(f'rank {rank} lane {lane}: unexpected event {family}')
            events.append((rank, core, LANES[lane_idx], family, index, start, end))

        for slot, family in enumerate(FIXED_NAMES):
            record(family, -1, slot, optional=slot != 0)
        for event_type, family in enumerate(DYNAMIC_NAMES):
            count = int(raw[count_base + event_type])
            if not 0 <= count <= MAX_DYNAMIC_ITER:
                raise ValueError(f'rank {rank} lane {lane}: {family} count {count} exceeds capacity '
                                 f'{MAX_DYNAMIC_ITER} or is invalid; refusing a truncated trace')
            offset = len(FIXED_NAMES) + event_type * MAX_DYNAMIC_ITER
            for index in range(count):
                record(family, index, offset + index)
    return events


def decode_recorder(raw, rank=0):
    """校验完整提交、零丢点、事件配对及 lane 归属；拒绝截断 trace。"""
    def u32(byte):
        return (int(raw[byte // 8]) >> (32 * ((byte % 8) // 4))) & 0xffffffff

    if [u32(i * 4) for i in range(8)] != [2, 88, 1, N_CORE_COUNT, RECORDS_PER_LANE,
                                                        RECORDS_PER_LANE, 16, 0]:
        raise ValueError(f'rank {rank}: invalid TileXR DeviceView ABI/layout')
    events = []
    families = FIXED_NAMES + DYNAMIC_NAMES
    for lane in range(N_CORE_COUNT):
        count = u32(COUNTS_OFFSET + lane * 64)
        lost = u32(DROPPED_OFFSET + lane * 64)
        state = u32(STATES_OFFSET + lane * 64)
        if state != 2 or lost or not 2 <= count <= RECORDS_PER_LANE:
            raise ValueError(f'rank {rank} lane {lane}: incomplete/truncated Recorder trace '
                             f'(state={state}, count={count}, dropped={lost})')
        core, lane_idx = divmod(lane, len(LANES))
        pending = {family: [] for family in families}
        indices = {family: 0 for family in families}
        first = last = previous = 0
        lane_events = []
        for slot in range(count):
            cycle = int(raw[TIMESTAMPS_OFFSET // 8 + lane * RECORDS_PER_LANE + slot])
            event_id = u32(EVENT_IDS_OFFSET + (lane * RECORDS_PER_LANE + slot) * 4)
            if not 1 <= event_id <= 2 * len(families) or cycle <= 0 or cycle < previous:
                raise ValueError(f'rank {rank} lane {lane}: invalid event/timestamp at {slot}')
            family = families[(event_id - 1) // 2]
            allowed = ((0,) if family.startswith('AIC_') else
                       (1,) if family in AIV0_ONLY else (1, 2) if family in AIV_BOTH else
                       (2,) if family.startswith('AIV_') else (0, 1, 2))
            if lane_idx not in allowed:
                raise ValueError(f'rank {rank} lane {lane}: unexpected event {family}')
            if event_id % 2:
                index = -1 if family in FIXED_NAMES else indices[family]
                indices[family] += 1
                pending[family].append((cycle, index))
            else:
                if not pending[family]:
                    raise ValueError(f'rank {rank} lane {lane}: unpaired end {family}')
                start, index = pending[family].pop()
                lane_events.append((rank, core, LANES[lane_idx], family, index, start, cycle))
            if slot == 0:
                if event_id != 1:
                    raise ValueError(f'rank {rank} lane {lane}: missing kernel begin')
                first = cycle
            if slot == count - 1:
                if event_id != 2:
                    raise ValueError(f'rank {rank} lane {lane}: missing kernel end')
                last = cycle
            previous = cycle
        if any(pending.values()) or indices['KERNEL_TIMING'] != 1:
            raise ValueError(f'rank {rank} lane {lane}: unpaired/repeated kernel events')
        for event in lane_events:
            if not first <= event[-2] <= event[-1] <= last:
                raise ValueError(f'rank {rank} lane {lane}: event outside kernel range')
        events.extend(lane_events)
    return events


def decode(raw, rank=0):
    if len(raw) == TOTAL_BUFFER_SIZE:
        return decode_recorder(raw, rank)
    if len(raw) == LEGACY_BUFFER_SIZE:
        return decode_v3(raw, rank)
    raise ValueError(f'rank {rank}: invalid int64 values count {len(raw)}')

def export_trace(raw, directory, rank=0, clock_alignment=None):
    """Write a lossless cycle CSV and compact Chrome/Perfetto JSON for one rank."""
    events = decode(raw, rank)
    protocol = RECORDER_PROTOCOL_VERSION if len(raw) == TOTAL_BUFFER_SIZE else LEGACY_PROTOCOL_VERSION
    offset = clock_alignment['offset_cycles'] if clock_alignment else 0
    origin = clock_alignment['reference_cycle'] if clock_alignment else min(event[-2] for event in events)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    stem = f'rank{rank:04d}_timer'
    with (directory / f'{stem}.csv').open('w', encoding='utf-8', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(('rank', 'core', 'lane', 'family', 'local_index', 'start_cycle', 'end_cycle', 'category'))
        for event in events:
            writer.writerow((*event, category(event[3])))

    with (directory / f'{stem}.json').open('w', encoding='utf-8') as out:
        # Stream JSON records: don't keep a second full list of Python event objects.
        out.write('{"traceEvents":[')
        for lane in range(N_CORE_COUNT):
            core, lane_idx = divmod(lane, len(LANES))
            json.dump(dict(ph='M', name='thread_name', pid=rank, tid=lane,
                           args={'name': f'{LANES[lane_idx]} {core:02d}'}), out, separators=(',', ':'))
            out.write(',')
        for i, (_, core, lane, family, index, start, end) in enumerate(events):
            if i:
                out.write(',')
            name = family if index < 0 else f'{family}_{index}'
            json.dump(dict(ph='X', name=name, cat=category(family), pid=rank,
                           tid=core * len(LANES) + LANES.index(lane),
                           ts=(start + offset - origin) / CYCLES_PER_US,
                           dur=(end - start) / CYCLES_PER_US), out, separators=(',', ':'))
        out.write('],"metadata":')
        json.dump(dict(timer_protocol=protocol, cycles_per_us=CYCLES_PER_US,
                       recorder_batch=256 if protocol == 4 else None,
                       clock_alignment=clock_alignment,
                       origin_cycle=origin, clock='rank0-calibrated' if clock_alignment else 'rank-relative; not synchronized across ranks',
                       issue='Scalar command issue, not hardware completion',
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
    if args.raw.stat().st_size not in (TOTAL_BUFFER_SIZE * 8, LEGACY_BUFFER_SIZE * 8):
        parser.error(f'expected {TOTAL_BUFFER_SIZE * 8} bytes (v4) or {LEGACY_BUFFER_SIZE * 8} bytes (v3)')
    raw = array('q')
    with args.raw.open('rb') as stream:
        raw.fromfile(stream, args.raw.stat().st_size // 8)
    if sys.byteorder != 'little':
        raw.byteswap()
    print(f'{export_trace(raw, args.out_dir, args.rank)} events written to {args.out_dir}')


if __name__ == '__main__':
    main()
