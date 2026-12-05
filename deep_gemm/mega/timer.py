"""Allocate and decode native MegaMoE traces. The decoder does not require torch."""

import argparse
from array import array
import csv
import json
from pathlib import Path
import sys


# Keep in sync with include/deep_gemm/mega_moe_timer.hpp.
TIMER_PROTOCOL_VERSION = 6
FIXED_NAMES = [
    'KERNEL_TIMING', 'AIV_METADATA', 'AIC_METADATA_WAIT', 'AIC_END_SYNC',
    'AIV_FINAL_CROSS_RANK_WAIT', 'AIV_OUTPUT_SYNC',
]
DYNAMIC_NAMES_V3 = [
    'AIV_DISPATCH_WAIT', 'AIV_DISPATCH_ISSUE', 'AIV_DISPATCH_SYNC',
    'AIV_GMM1_PROLOGUE_ISSUE', 'AIV_GMM2_PROLOGUE_ISSUE', 'AIC_GMM1_WAIT',
    'AIC_GMM2_WAIT', 'AIC_GMM1_ISSUE', 'AIC_GMM2_ISSUE', 'AIC_SHARED_GMM1_ISSUE',
    'AIC_SHARED_GMM2_ISSUE', 'AIV_SWIGLU_ISSUE', 'AIV_SHARED_SWIGLU_ISSUE',
    'AIV_COMBINE_WAIT', 'AIV_SHARED_GMM2_WAIT', 'AIV_COMBINE_ISSUE', 'AIV_REDUCE_ISSUE',
]
DYNAMIC_NAMES_V5 = DYNAMIC_NAMES_V3 + [
    'AIV_COMBINE_LOAD_ISSUE', 'AIV_COMBINE_QUANT_ISSUE', 'AIV_COMBINE_PUSH_ISSUE',
    'AIV_COMBINE_RECV_ISSUE', 'AIV_COMBINE_DEQUANT_REDUCE_ISSUE', 'AIV_COMBINE_WRITEBACK_ISSUE',
    'AIV_COMBINE_QUANT_READY_WAIT', 'AIV_COMBINE_QUANT_VECTOR',
    'AIV_COMBINE_REDUCE_READY_WAIT', 'AIV_COMBINE_REDUCE_VECTOR',
]
BLOCK_SEND = 'AIV_COMBINE_BLOCK'
DYNAMIC_NAMES = [BLOCK_SEND if name == 'AIV_COMBINE_ISSUE' else name for name in DYNAMIC_NAMES_V5]
MAX_DYNAMIC_ITER = 8192
N_CORE_COUNT = 96


def _strides(names):
    clocks = (len(FIXED_NAMES) + len(names) * MAX_DYNAMIC_ITER) * 2
    return (clocks + 15) // 16 * 16, (len(names) + 15) // 16 * 16


COUNTERS_PER_CORE, DYNAMIC_ITER_PER_CORE = _strides(DYNAMIC_NAMES)
V3_COUNTERS, V3_COUNTS = _strides(DYNAMIC_NAMES_V3)
V3_BUFFER_SIZE = N_CORE_COUNT * (V3_COUNTERS + V3_COUNTS)
N_TIMING_COUNTER = N_CORE_COUNT * COUNTERS_PER_CORE
TOTAL_BUFFER_SIZE = N_TIMING_COUNTER + N_CORE_COUNT * DYNAMIC_ITER_PER_CORE
VERSION_OFFSET = COUNTERS_PER_CORE - 1
CYCLES_PER_US = 1000  # asc_get_system_cycle uses the 1 GHz system counter.

LANES = ('AIC', 'AIV0', 'AIV1')
AIV0_ONLY = {'AIV_METADATA', 'AIV_GMM1_PROLOGUE_ISSUE', 'AIV_GMM2_PROLOGUE_ISSUE'}
AIV_BOTH = {
    'AIV_REDUCE_ISSUE', 'AIV_FINAL_CROSS_RANK_WAIT', 'AIV_OUTPUT_SYNC',
    'AIV_COMBINE_RECV_ISSUE', 'AIV_COMBINE_DEQUANT_REDUCE_ISSUE', 'AIV_COMBINE_WRITEBACK_ISSUE',
    'AIV_COMBINE_REDUCE_READY_WAIT', 'AIV_COMBINE_REDUCE_VECTOR',
}
COMBINE_TRACKS = {
    BLOCK_SEND: (5, 'M block send complete'),
    'AIV_COMBINE_LOAD_ISSUE': (1, 'sender load'),
    'AIV_COMBINE_QUANT_ISSUE': (3, 'quantize issue'),
    'AIV_COMBINE_QUANT_VECTOR': (4, 'quantize completion'),
    'AIV_COMBINE_PUSH_ISSUE': (5, 'matrix-row send'),
    'AIV_COMBINE_RECV_ISSUE': (6, 'receiver load'),
    'AIV_COMBINE_DEQUANT_REDUCE_ISSUE': (8, 'dequantize/reduce issue'),
    'AIV_COMBINE_REDUCE_VECTOR': (9, 'reduce completion'),
    'AIV_COMBINE_WRITEBACK_ISSUE': (10, 'output writeback'),
}


def allocate_timer(device):
    import torch

    return torch.zeros(TOTAL_BUFFER_SIZE, dtype=torch.int64, device=device)


def category(family):
    if family == BLOCK_SEND:
        return 'block_send_completion'
    if family.endswith('_VECTOR'):
        return 'diagnostic_vector_completion'
    if family.endswith('_ISSUE'):
        return 'issue'
    if family.endswith('_WAIT'):
        return 'native_wait'
    if family.endswith('_SYNC'):
        return 'native_sync'
    return 'scalar_envelope'


def _raw_layout(raw, rank):
    if len(raw) == V3_BUFFER_SIZE:
        counters, counts, versions = V3_COUNTERS, V3_COUNTS, (3,)
    elif len(raw) == TOTAL_BUFFER_SIZE:
        counters, counts, versions = COUNTERS_PER_CORE, DYNAMIC_ITER_PER_CORE, (5, TIMER_PROTOCOL_VERSION)
    else:
        raise ValueError(f'rank {rank}: expected {V3_BUFFER_SIZE} or {TOTAL_BUFFER_SIZE} int64 values, got {len(raw)}')
    version = int(raw[counters - 1])
    if version not in versions:
        raise ValueError(f'rank {rank}: unsupported timer version {version} for buffer size {len(raw)}')
    return version, counters, counts


def decode(raw, rank=0):
    version, counters, counts = _raw_layout(raw, rank)
    dynamic_names = {3: DYNAMIC_NAMES_V3, 5: DYNAMIC_NAMES_V5, 6: DYNAMIC_NAMES}[version]
    events = []
    for lane in range(N_CORE_COUNT):
        core, lane_idx = divmod(lane, len(LANES))
        base = lane * counters
        count_base = N_CORE_COUNT * counters + lane * counts
        lane_version = int(raw[base + counters - 1])
        if lane_version != version:
            raise ValueError(f'rank {rank} lane {lane}: timer version {lane_version}, expected {version}; '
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
        for event_type, family in enumerate(dynamic_names):
            count = int(raw[count_base + event_type])
            if not 0 <= count <= MAX_DYNAMIC_ITER:
                raise ValueError(f'rank {rank} lane {lane}: {family} count {count} exceeds capacity '
                                 f'{MAX_DYNAMIC_ITER} or is invalid; refusing a truncated trace')
            offset = len(FIXED_NAMES) + event_type * MAX_DYNAMIC_ITER
            for index in range(count):
                record(family, index, offset + index, optional=family == BLOCK_SEND)
    return events


def export_trace(raw, directory, rank=0, *, grouped=False):
    """Write a lossless cycle CSV and a full or core-grouped Perfetto view."""
    events = decode(raw, rank)
    version, _, _ = _raw_layout(raw, rank)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    stem = f'rank{rank:04d}_timer'
    with (directory / f'{stem}.csv').open('w', encoding='utf-8', newline='') as out:
        writer = csv.writer(out)
        header = ('rank', 'core', 'lane', 'family', 'local_index', 'start_cycle', 'end_cycle', 'category')
        if version == 6:
            header += ('pool_m_block',)
        writer.writerow((*header, 'timer_protocol'))
        for event in events:
            row = (*event, category(event[3]))
            if version == 6:
                row += (event[4] if event[3] == BLOCK_SEND else '',)
            writer.writerow((*row, version))

    write_trace_json(events, directory / f'{stem}.json', rank, version, grouped=grouped)
    return len(events)


def write_trace_json(events, path, rank, version, *, grouped):
    origin = min(event[-2] for event in events)
    cores = N_CORE_COUNT // len(LANES)
    slots = 1 + max(slot for slot, _ in COMBINE_TRACKS.values())
    stride = 1 + len(LANES) * slots

    def track_ids(core, lane_index, slot=0):
        if not grouped:
            return rank, core * len(LANES) + lane_index
        pid = (1 + rank * cores + core) * stride
        # Reserve the first three thread IDs for the three main lanes.
        order = lane_index if slot == 0 else len(LANES) + lane_index * (slots - 1) + slot - 1
        return pid, pid + 1 + order

    with path.open('w', encoding='utf-8') as out:
        # Stream JSON records: don't keep a second full list of Python event objects.
        out.write('{"traceEvents":[')
        separator = ''

        def write_event(record):
            nonlocal separator
            out.write(separator)
            separator = ','
            json.dump(record, out, separators=(',', ':'))

        def metadata(kind, pid, tid, **args):
            write_event(dict(ph='M', name=kind, pid=pid, tid=tid, args=args))

        tracks = {(core, lane_index, 0, lane) for core in range(cores) for lane_index, lane in enumerate(LANES)}
        if grouped:
            for _, core, lane, family, *_ in events:
                if family in COMBINE_TRACKS:
                    slot, label = COMBINE_TRACKS[family]
                    tracks.add((core, LANES.index(lane), slot, f'Detail · {lane} · {slot:02d} {label}'))
            for core in range(cores):
                pid, _ = track_ids(core, 0)
                metadata('process_name', pid, 0, name=f'Rank {rank:04d} · AI Core {core:02d}')
                metadata('process_sort_index', pid, 0, sort_index=rank * cores + core)
        for core, lane_index, slot, label in sorted(tracks, key=lambda t: track_ids(*t[:3])):
            pid, tid = track_ids(core, lane_index, slot)
            metadata('thread_name', pid, tid, name=label if grouped else f'{label} {core:02d}')
            metadata('thread_sort_index', pid, tid, sort_index=tid - pid - 1 if grouped else tid)
        visible_count = 0
        for _, core, lane, family, index, start, end in events:
            if grouped and (family == 'KERNEL_TIMING' or family.endswith('_WAIT')):
                continue
            name = family if index < 0 else f'{family}_{index}'
            track = COMBINE_TRACKS.get(family, (0, ''))[0]
            pid, tid = track_ids(core, LANES.index(lane), track)
            args = dict(event_family=family, lane_iteration=index) if track else {}
            if family == BLOCK_SEND:
                args = dict(event_family=family, pool_m_block=index)
            write_event(dict(ph='X', name=name, cat=category(family), pid=pid, tid=tid, args=args,
                             ts=(start - origin) / CYCLES_PER_US, dur=(end - start) / CYCLES_PER_US))
            visible_count += 1
        out.write('],"metadata":')
        json.dump(dict(timer_protocol=version, cycles_per_us=CYCLES_PER_US,
                       rank=rank, origin_cycle=origin, clock='rank-relative; not synchronized across ranks',
                       issue='Scalar command issue, not hardware completion',
                       vector_completion='Diagnostic PIPE_V -> PIPE_S wait after draining dependencies; serializes overlap',
                       index='AIV_COMBINE_BLOCK uses the rank-local routed pool M-block ID; other events use lane-local sequence'),
                  out, separators=(',', ':'))
        out.write('}\n')
    return visible_count


def regroup_csv(path, out_dir):
    events = []
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        version = 6 if 'pool_m_block' in (reader.fieldnames or ()) else None
        for row in reader:
            if 'timer_protocol' in row:
                row_version = int(row['timer_protocol'])
                if row_version not in (3, 5, 6) or version not in (None, row_version):
                    raise ValueError('Inconsistent timer protocol in CSV')
                version = row_version
            events.append((int(row['rank']), int(row['core']), row['lane'], row['family'],
                           int(row['local_index']), int(row['start_cycle']), int(row['end_cycle'])))
    if not events or len({event[0] for event in events}) != 1:
        raise ValueError('Expected a nonempty, single-rank timer CSV')
    out_dir.mkdir(parents=True, exist_ok=True)
    return write_trace_json(events, out_dir / path.with_suffix('.json').name, events[0][0], version, grouped=True)


def main():
    parser = argparse.ArgumentParser(description='Export a timer v3/v5/v6 buffer or regroup its cycle CSV')
    parser.add_argument('raw', type=Path, help='little-endian int64 snapshot or rank timer .csv')
    parser.add_argument('--out-dir', required=True, type=Path)
    parser.add_argument('--rank', default=0, type=int)
    parser.add_argument('--grouped', action='store_true', help='group raw events by AI Core and hide wait intervals')
    args = parser.parse_args()
    if args.raw.suffix.lower() == '.csv':
        print(f'{regroup_csv(args.raw, args.out_dir)} events written to {args.out_dir}')
        return
    size = args.raw.stat().st_size
    if size not in (V3_BUFFER_SIZE * 8, TOTAL_BUFFER_SIZE * 8):
        parser.error(f'unrecognized raw timer size: {size} bytes')
    raw = array('q')
    with args.raw.open('rb') as stream:
        raw.fromfile(stream, size // 8)
    if sys.byteorder != 'little':
        raw.byteswap()
    print(f'{export_trace(raw, args.out_dir, args.rank, grouped=args.grouped)} events written to {args.out_dir}')


if __name__ == '__main__':
    main()
