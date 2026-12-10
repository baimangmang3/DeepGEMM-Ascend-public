"""Allocate and decode native MegaMoE traces. The decoder does not require torch."""

import argparse
from array import array
import csv
import json
from pathlib import Path
import sys


# Keep in sync with include/deep_gemm/mega_moe_timer.hpp.
TIMER_PROTOCOL_VERSION = 11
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
DYNAMIC_NAMES_V8 = [_REPLACEMENTS.get(name, name) for name in DYNAMIC_NAMES_V4]
WORK_FAMILIES += ('AIV_COMBINE_PACK_BLOCK',)
RECEIVER_FAMILIES = ('AIV_COMBINE_RECV_ISSUE', 'AIV_COMBINE_DEQUANT_REDUCE_ISSUE',
                     'AIV_COMBINE_WRITEBACK_ISSUE', 'AIV_COMBINE_REDUCE_READY_WAIT', 'AIV_COMBINE_REDUCE_VECTOR')
DYNAMIC_NAMES_V9 = DYNAMIC_NAMES_V8 + ['AIV_COMBINE_PACK_BLOCK', *RECEIVER_FAMILIES]
SEND_MARKERS = ('AIV_COMBINE_MTE_SUBMIT', 'AIV_COMBINE_MTE_DONE', 'AIV_COMBINE_URMA_SUBMIT', 'AIV_COMBINE_URMA_DONE')
DYNAMIC_NAMES_V10 = [SEND_MARKERS[0] if n == 'AIV_COMBINE_BLOCK' else n for n in DYNAMIC_NAMES_V8
                 if n not in ('AIV_COMBINE_WAIT', 'AIV_SHARED_GMM2_WAIT')] + list(SEND_MARKERS[1:])
ISSUE_TRACK = {'AIV_DISPATCH_SUBMIT': 2, 'AIV_SWIGLU_SUBMIT': 3, 'AIV_COMBINE_URMA_WRITE_QUEUED': 4}
POINTS = (*SEND_MARKERS, *ISSUE_TRACK)
DYNAMIC_NAMES = [{'AIV_DISPATCH_WAIT': 'AIV_DISPATCH_SUBMIT', 'AIV_DISPATCH_SYNC': 'AIV_SWIGLU_SUBMIT'}.get(n, n)
                 for n in DYNAMIC_NAMES_V10] + ['AIV_COMBINE_URMA_WRITE_QUEUED']
MAX_DYNAMIC_ITER = 8192
N_CORE_COUNT = 96
COUNTERS_PER_CORE = ((len(FIXED_NAMES) + len(DYNAMIC_NAMES) * MAX_DYNAMIC_ITER) * 2 + 15) // 16 * 16
DYNAMIC_ITER_PER_CORE = (len(DYNAMIC_NAMES) + 15) // 16 * 16
N_TIMING_COUNTER = N_CORE_COUNT * COUNTERS_PER_CORE
N_TIMING_COUNT_END = N_TIMING_COUNTER + N_CORE_COUNT * DYNAMIC_ITER_PER_CORE
MAX_TAGGED_ITER = 256
TAG_FAMILIES_V4 = ('AIV_DISPATCH_WAIT', 'AIV_DISPATCH_ISSUE', 'AIV_DISPATCH_SYNC', 'AIC_GMM1_ISSUE')
TAG_FAMILIES_V8 = ('AIV_DISPATCH_WAIT', 'AIV_DISPATCH_SYNC', 'AIC_GMM1_ISSUE')
TAG_FAMILIES = ('AIC_GMM1_ISSUE',)
TAGS_PER_CORE = len(TAG_FAMILIES) * MAX_TAGGED_ITER
WORK_TAG_BASE = N_TIMING_COUNT_END + N_CORE_COUNT * TAGS_PER_CORE
WORK_TAGS_PER_CORE = 3 * MAX_DYNAMIC_ITER
TOTAL_BUFFER_SIZE = WORK_TAG_BASE + (N_CORE_COUNT // 3) * WORK_TAGS_PER_CORE
VERSION_OFFSET = COUNTERS_PER_CORE - 1
CYCLES_PER_US = 1000  # asc_get_system_cycle uses the 1 GHz system counter.

LANES = ('AIC', 'AIV0', 'AIV1')
TRACKS = ('AIC_0', 'AIV_0', 'AIV_1_Dispatch', 'AIV_1_SwiGLU', 'AIV_1_Combine')
WORK_TRACK = dict(zip(WORK_FAMILIES, (2, 3, 3, 4, 5)))
AIV0_ONLY = {'AIV_METADATA', 'AIV_GMM1_PROLOGUE_ISSUE', 'AIV_GMM2_PROLOGUE_ISSUE'}
AIV_BOTH = {'AIV_REDUCE_ISSUE', 'AIV_FINAL_CROSS_RANK_WAIT', 'AIV_OUTPUT_SYNC', 'AIV_FINAL_REDUCE_POLL'}
ENVELOPES = {'KERNEL_TIMING', 'AIV1_SCHED_POLL', 'AIV_FINAL_REDUCE_POLL'}


AIV_BOTH.update(RECEIVER_FAMILIES)


def allocate_timer(device):
    import torch

    return torch.zeros(TOTAL_BUFFER_SIZE, dtype=torch.int64, device=device)


def category(family, protocol=TIMER_PROTOCOL_VERSION):
    if family in ISSUE_TRACK:
        return 'issue'
    if family in SEND_MARKERS:
        return 'submit' if family.endswith('_SUBMIT') else 'observed_completion'
    if protocol >= 10 and family in WORK_FAMILIES[:3]:
        return 'issue'

    if family == 'AIV_COMBINE_BLOCK':
        return 'block_send_completion'
    if family == 'AIV_COMBINE_PACK_BLOCK':
        return 'local_payload_preparation'
    if family.endswith('_VECTOR'):
        return 'diagnostic_vector_completion'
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


def _work_tag(raw, core, family, index, base, work):
    pos = base + core * len(work) * MAX_DYNAMIC_ITER + work.index(family) * MAX_DYNAMIC_ITER + index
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


# v3/v5/v6 were recorded on the MXFP8 MTE branch; v4 is the POD/URMA layout.
_legacy_dyn = DYNAMIC_NAMES_V4[:17] + ['AIV_COMBINE_LOAD_ISSUE', 'AIV_COMBINE_QUANT_ISSUE',
    'AIV_COMBINE_PUSH_ISSUE', 'AIV_COMBINE_RECV_ISSUE', 'AIV_COMBINE_DEQUANT_REDUCE_ISSUE',
    'AIV_COMBINE_WRITEBACK_ISSUE', 'AIV_COMBINE_QUANT_READY_WAIT', 'AIV_COMBINE_QUANT_VECTOR',
    'AIV_COMBINE_REDUCE_READY_WAIT', 'AIV_COMBINE_REDUCE_VECTOR']
_SCHEMAS = {3: (FIXED_NAMES[:-1], DYNAMIC_NAMES_V4[:17], ()),
            4: (FIXED_NAMES, DYNAMIC_NAMES_V4, TAG_FAMILIES_V4),
            5: (FIXED_NAMES[:-1], _legacy_dyn, ()),
            6: (FIXED_NAMES[:-1], ['AIV_COMBINE_BLOCK' if s == 'AIV_COMBINE_ISSUE' else s for s in _legacy_dyn], ()),
            7: (FIXED_NAMES, DYNAMIC_NAMES_V4 + ['AIV_COMBINE_BLOCK', 'AIV_COMBINE_PACK_BLOCK', *RECEIVER_FAMILIES],
                TAG_FAMILIES_V4 + ('AIV_COMBINE_BLOCK', 'AIV_COMBINE_PACK_BLOCK')),
            8: (FIXED_NAMES, DYNAMIC_NAMES_V8, TAG_FAMILIES_V8),
            9: (FIXED_NAMES, DYNAMIC_NAMES_V9, TAG_FAMILIES_V8),
            10: (FIXED_NAMES, DYNAMIC_NAMES_V10, TAG_FAMILIES_V8),
            11: (FIXED_NAMES, DYNAMIC_NAMES, TAG_FAMILIES)}


def _dimensions(version):
    fixed, dynamic, tags = _SCHEMAS[version]
    work = {8: WORK_FAMILIES[:4], 9: WORK_FAMILIES, 10: WORK_FAMILIES[:3], 11: WORK_FAMILIES[:3]}.get(version, ())
    clocks = ((len(fixed) + len(dynamic) * MAX_DYNAMIC_ITER) * 2 + 15) // 16 * 16
    counts = (len(dynamic) + 15) // 16 * 16
    work_base = N_CORE_COUNT * (clocks + counts + len(tags) * MAX_TAGGED_ITER)
    size = work_base + N_CORE_COUNT // 3 * len(work) * MAX_DYNAMIC_ITER
    return size, fixed, dynamic, tags, clocks, counts, work, work_base


V4_BUFFER_SIZE = _dimensions(4)[0]


def _layout(raw, rank):
    for version in _SCHEMAS:
        size, *layout = _dimensions(version)
        if len(raw) == size and raw[layout[3] - 1] == version:
            return (version, *layout)
    raise ValueError(f'rank {rank}: unsupported timer version or size ({len(raw)} int64 values)')


def _decode(raw, rank):
    protocol, fixed, dynamic, tags, clocks, counts, work, work_base = _layout(raw, rank)
    events = []
    for lane in range(N_CORE_COUNT):
        core, lane_idx = divmod(lane, len(LANES))
        base = lane * clocks
        count_base = N_CORE_COUNT * clocks + lane * counts
        version = int(raw[base + clocks - 1])
        if version != protocol:
            raise ValueError(f'rank {rank} lane {lane}: timer version {version}, expected {protocol}; '
                             'check that the kernel finished and the wheel/JIT headers match the decoder')
        first, last = int(raw[base]), int(raw[base + 1])
        if not 0 < first <= last:
            raise ValueError(f'rank {rank} lane {lane}: invalid kernel clock range {first}, {last}')

        def record(family, index, slot, optional=False):
            start, end = int(raw[base + slot * 2]), int(raw[base + slot * 2 + 1])
            if family in POINTS:
                end = start  # One clock read and one GM timestamp per marker.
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
            if family in work:
                args = _work_tag(raw, core, family, index, work_base, work)
                if family != 'AIV_SHARED_SWIGLU_TILE':
                    tile = args['m_block']
                if family == 'AIV_DISPATCH_BLOCK':
                    rows = args['rows']
            elif family in tags and 0 <= index < MAX_TAGGED_ITER:
                tag = int(raw[N_CORE_COUNT * (clocks + counts) + (lane * len(tags) + tags.index(family)) * MAX_TAGGED_ITER + index])
                if tag < 2 or (family != 'AIV_DISPATCH_ISSUE' and tag & 1):
                    raise ValueError(f'rank {rank} lane {lane}: missing or invalid {family}[{index}] tile tag {tag}')
                tile = (tag >> 1) - 1
                if family == 'AIV_DISPATCH_ISSUE':
                    rows = 1 + (tag & 1)
            if protocol == 6 and family == 'AIV_COMBINE_BLOCK':
                tile = index
            events.append((rank, core, LANES[lane_idx], family, index, start, end, tile, rows, args))

        fixed_mask = int(raw[base + clocks - 2]) if protocol >= 10 else None
        if fixed_mask is not None and (not fixed_mask & 1 or fixed_mask >> len(fixed)):
            raise ValueError(f'rank {rank} lane {lane}: invalid fixed-event mask {fixed_mask}')
        for slot, family in enumerate(fixed):
            if fixed_mask is None or fixed_mask & (1 << slot):
                record(family, -1, slot, optional=fixed_mask is None and slot != 0)
        for event_type, family in enumerate(dynamic):
            count = int(raw[count_base + event_type])
            if not 0 <= count <= MAX_DYNAMIC_ITER:
                raise ValueError(f'rank {rank} lane {lane}: {family} count {count} exceeds capacity '
                                 f'{MAX_DYNAMIC_ITER} or is invalid; refusing a truncated trace')
            offset = len(fixed) + event_type * MAX_DYNAMIC_ITER
            for index in range(count):
                record(family, index, offset + index, optional=protocol == 6 and family == 'AIV_COMBINE_BLOCK')
    return protocol, events


def decode(raw, rank=0):
    """Preserve the nine-field event tuple used by offline analysis."""
    return [event[:9] for event in _decode(raw, rank)[1]]


def _track(lane, family):
    if family in ISSUE_TRACK:
        return ISSUE_TRACK[family]
    if family in SEND_MARKERS:
        return 4
    if lane == 'AIC':
        return None if family.endswith('_WAIT') else 0
    if lane == 'AIV0':
        return 1
    return WORK_TRACK.get(_REPLACEMENTS.get(family, family))


def export_trace(raw, directory, rank=0, clock_alignment=None, *, grouped=False):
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
                         'routed_tile', 'dispatch_rows', 'category', 'pool_m_block', 'timer_protocol', *details))
        for event in events:
            writer.writerow((*event[:9], category(event[3], protocol),
                             event[7] if event[3] in ('AIV_COMBINE_BLOCK', 'AIV_COMBINE_PACK_BLOCK') else None,
                             protocol, *(event[9].get(k) for k in details)))

    write_json(events, directory / f'{stem}.json', rank, protocol, offset, origin, clock_alignment, grouped)
    return len(events)


# Each output bar represents elapsed wall time on this rank/core, including scheduler gaps.
# Make two host-side passes so the bar precedes its same-track points, even at equal timestamps.
STAGES = ('Dispatch', 'SwiGLU', 'Combine')
STAGE_FOR = {**{n: 0 for n in ('AIV_DISPATCH_BLOCK', 'AIV_DISPATCH_SUBMIT')},
             **{n: 1 for n in ('AIV_SWIGLU_TILE', 'AIV_SHARED_SWIGLU_TILE', 'AIV_SWIGLU_SUBMIT')},
             **{n: 2 for n in (*SEND_MARKERS, 'AIV_COMBINE_URMA_WRITE_QUEUED')}}
STAGE_LAYOUT = 'one_bar_with_issue_points'


def stage_view(records, protocol):
    if protocol < 10:
        yield from records()
        return

    def identify(e):
        name, _, index = e['name'].rpartition('_')
        return name if index.isdigit() and name in STAGE_FOR else None

    spans = {}
    for e in records():
        name = identify(e)
        if name is None:
            continue
        stage = STAGE_FOR[name]
        key = (e['pid'], e['tid'], stage)
        span = spans.setdefault(key, [None, None, 0, {}, {}])
        t = e['ts']
        if not name.endswith('_DONE'):
            span[0] = t if span[0] is None else min(span[0], t)
        if name in WORK_FAMILIES[:3]:
            end = t + e['dur']
            span[1] = end if span[1] is None else max(span[1], end)
            span[2] += e.get('args', {}).get('dispatch_pairs', 0)
        elif stage == 2:
            transport = 'URMA' if '_URMA_' in name else 'MTE'
            last = span[4] if name.endswith('_DONE') else span[3]
            last[transport] = max(last.get(transport, t), t)
    for (pid, tid, stage), (start, end, pairs, issued, done) in sorted(spans.items()):
        if stage == 2:
            # A transport's DONE is an observation upper bound. Never borrow the other
            # transport's completion or the kernel end to complete an incomplete trace.
            if not issued or any(k not in done or done[k] < t for k, t in issued.items()):
                continue
            end = max(done[k] for k in issued)
        if start is None or end is None or end < start:
            continue
        args = {'end_boundary': 'observed completion' if stage == 2 else 'last command issued'}
        if stage == 0:
            args['dispatch_pairs'] = pairs
        yield dict(ph='X', name=STAGES[stage], cat='stage_elapsed', pid=pid, tid=tid,
                   ts=start, dur=end-start, args=args)

    for e in records():
        name = identify(e)
        if name in WORK_FAMILIES[:3]:
            if protocol >= 11:
                continue  # The CSV retains block/tile intervals. Actual submissions have their own points.
            # Archived v10 has only the first issue per nonempty block/tile.
            e = dict(e, ph='i', s='t')
            e.pop('dur')
        yield e


def write_json(events, path, rank, protocol, offset, origin, clock_alignment, grouped):
    # Match upstream: one PID per rank, consecutive TIDs per AI core. In v9 the local
    # preparation span overlaps Combine, so give it a sixth track only if captured.
    tracks = TRACKS + (('AIV_1_Local_Payload',) if any(e[3] == 'AIV_COMBINE_PACK_BLOCK' for e in events) else ())
    with path.open('w', encoding='utf-8') as out:
        # Stream JSON records: don't keep a second full list of Python event objects.
        out.write('{"traceEvents":[')
        first = True
        def emit(record):
            nonlocal first
            if not first:
                out.write(',')
            json.dump(record, out, separators=(',', ':'))
            first = False

        cores = N_CORE_COUNT // len(LANES)
        for lane in range(cores * len(tracks)):
            core, track = divmod(lane, len(tracks))
            for name, args in (('thread_name', {'name': f'group_{core:02d}_{tracks[track]}'}),
                               ('thread_sort_index', {'sort_index': lane})):
                emit(dict(ph='M', name=name, pid=rank, tid=lane, args=args))
        def records():
            for _, core, lane, family, index, start, end, tile, rows, details in events:
                track = _track(lane, family)
                if grouped and (family == 'KERNEL_TIMING' or family.endswith('_WAIT')):
                    continue
                if track is None:
                    continue
                name = family if index < 0 else f'{family}_{index}'
                tid = core * len(tracks) + track
                duration = (end - start) / CYCLES_PER_US
                event = dict(ph='X', name=name, cat=category(family, protocol), pid=rank, tid=tid,
                             ts=(start + offset - origin) / CYCLES_PER_US)
                if family in POINTS:
                    event.update(ph='i', s='t')
                elif family in ENVELOPES:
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
                yield event

        visible = 0
        for event in stage_view(records, protocol):
            emit(event)
            visible += 1
        out.write('],"metadata":')
        json.dump(dict(timer_protocol=protocol, cycles_per_us=CYCLES_PER_US,
                       raw_event_count=len(events), visible_event_count=visible,
                       stage_layout=STAGE_LAYOUT if protocol >= 10 else 'legacy',
                       origin_cycle=origin, clock_alignment=clock_alignment,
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
    return visible


def regroup_csv(path, out_dir):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        rows = csv.DictReader(f)
        events, versions = [], set()
        for row in rows:
            versions.add(int(row.get('timer_protocol') or (8 if 'completion' in row else 4 if 'routed_tile' in row else 3)))
            tile = row.get('routed_tile') or row.get('pool_m_block')
            events.append((int(row['rank']), int(row['core']), row['lane'], row['family'],
                           int(row['local_index']), int(row['start_cycle']), int(row['end_cycle']),
                           int(tile) if tile else None, int(row['dispatch_rows']) if row.get('dispatch_rows') else None,
                           {k: (v if k == 'completion' else int(v)) for k, v in row.items() if v and
                            k in ('m_block', 'n_block', 'pass_id', 'rows', 'dispatch_pairs', 'completion')}))
    if not events or len(versions) != 1 or len({e[0] for e in events}) != 1:
        raise ValueError('Expected a nonempty single-rank CSV of one timer version')
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True, parents=True)
    return write_json(events, out_dir / Path(path).with_suffix('.json').name, events[0][0],
                      versions.pop(), 0, min(e[5] for e in events), None, True)


def flatten_rank_json(path, out_dir):
    """Regroup a previously exported single-rank JSON without changing its clock alignment."""
    dest = out_dir / path.name
    if dest.resolve() == path.resolve():
        raise ValueError('Choose a different output directory to keep the input JSON')
    with path.open(encoding='utf-8-sig') as f:
        trace = json.load(f)
    if 'timer_protocol' not in trace.get('metadata', {}):
        raise ValueError('Expected a MegaMoE rank timer JSON')
    events = trace['traceEvents']
    pids = {e['pid'] for e in events}
    cores = N_CORE_COUNT // len(LANES)
    groups = {e['pid']: e['args']['name'] for e in events if e['ph'] == 'M' and e['name'] == 'process_name'}
    if groups:
        ranks = {pid // cores for pid in pids}
        if len(ranks) != 1 or pids != groups.keys() or any(
                name != f'Rank {pid // cores:04d} · AI Core {pid % cores:02d}' for pid, name in groups.items()):
            raise ValueError('Expected the per-core groups of a single MegaMoE rank')
        rank = ranks.pop()
        # The old exporter already numbered the threads consecutively across this rank.
        trace['traceEvents'] = [e for e in events if not (e['ph'] == 'M' and e['name'] == 'process_name')]
        for e in trace['traceEvents']:
            e['pid'] = rank
    elif len(pids) != 1:
        raise ValueError('Expected a single MegaMoE rank')
    meta = trace['metadata']
    if meta['timer_protocol'] >= 10 and meta.get('stage_layout') != STAGE_LAYOUT:
        original = trace['traceEvents']
        def records():
            return (e for e in original if e['ph'] != 'M')
        trace['traceEvents'] = [e for e in original if e['ph'] == 'M']
        signals = list(stage_view(records, meta['timer_protocol']))
        trace['traceEvents'].extend(signals)
        meta.update(stage_layout=STAGE_LAYOUT, visible_event_count=len(signals))
    out_dir.mkdir(exist_ok=True, parents=True)
    with dest.open('w', encoding='utf-8') as f:
        json.dump(trace, f, separators=(',', ':'))
        f.write('\n')
    return dest


def main():
    parser = argparse.ArgumentParser(description='Export or regroup a MegaMoE rank trace without an NPU')
    parser.add_argument('raw', type=Path, help='little-endian int64 snapshot, cycle CSV or rank timer JSON')
    parser.add_argument('--out-dir', required=True, type=Path)
    parser.add_argument('--rank', default=0, type=int)
    parser.add_argument('--grouped', action='store_true', help='hide KERNEL_TIMING and WAIT events in the raw snapshot JSON view')
    args = parser.parse_args()
    if args.raw.suffix.lower() == '.json':
        print(flatten_rank_json(args.raw, args.out_dir))
        return
    if args.raw.suffix.lower() == '.csv':
        return regroup_csv(args.raw, args.out_dir)
    if args.raw.stat().st_size % 8:
        parser.error(f'expected exactly {TOTAL_BUFFER_SIZE * 8} bytes for protocol v{TIMER_PROTOCOL_VERSION}')
    raw = array('q')
    with args.raw.open('rb') as stream:
        raw.fromfile(stream, args.raw.stat().st_size // 8)
    if sys.byteorder != 'little':
        raw.byteswap()
    print(f'{export_trace(raw, args.out_dir, args.rank, grouped=args.grouped)} events written to {args.out_dir}')


if __name__ == '__main__':
    main()
