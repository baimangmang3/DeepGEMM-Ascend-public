"""Run one clock-aligned BS256 balanced A/B on eight eight-device nodes."""

import argparse
import json
import os
import statistics
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing
import torch_npu  # Registers the NPU device and HCCL backend.

import deep_gemm as dg
from deep_gemm.mega.clock_align import ClockAlign
from deep_gemm.mega.timer import (
    COUNTERS_PER_CORE, CYCLES_PER_US, N_CORE_COUNT, TIMER_PROTOCOL_VERSION, allocate_timer, export_trace,
)
from test_mega_moe import MegaMoECase


MODEL = dict(hidden=5120, intermediate_hidden=2304, num_experts=384, num_topk=6, num_shared_experts=1)
ARMS = ('flat', 'packed-urma')


def set_arm(arm):
    os.environ['DG_M128_PACKED_URMA_PEERS'] = '1' if arm == 'packed-urma' else '0'


def write_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


@torch.inference_mode()
def run_case(group, local_rank, output, samples, warmups, smoke):
    rank = group.rank()
    hosts = [r // 8 for r in range(64)]
    use_urma = smoke != 'mte'
    union = dict(union_sync='v5-m128', union_port_ids=hosts) if use_urma else {}
    base = dg.SymmBuffer(group, num_max_tokens_per_rank=256, **MODEL, **union)
    case = MegaMoECase(group, num_max_tokens_per_rank=256, **MODEL,
                       activation_clamp=10.0, with_baseline=False, base=base, routing='balanced')
    case.create_inputs(256)
    set_arm(smoke or 'packed-urma')
    row_counts = base.prepare_combine_urma(hosts) if use_urma else None
    stats = torch.empty(6, dtype=torch.int32, device=case.y.device)
    timer = allocate_timer(case.y.device)
    clock = ClockAlign(group, 200_000)
    if smoke:
        set_arm(smoke)
        stats.zero_()
        if row_counts is not None:
            row_counts.fill_(-1)
        if local_rank == 0:
            print(f'{smoke} first aligned forward: rank {rank}', flush=True)
        with clock.launch(f'smoke/{smoke}') as (alignment, before_launch):
            case.run_fused(low_latency=True, combine_urma=use_urma, timer=timer,
                           before_launch=before_launch, cumulative_local_expert_recv_stats=stats)
        torch.npu.synchronize()
        valid = stats.cpu().tolist() == [256] * 6 and torch.isfinite(case.y).all().item()
        if row_counts is not None:
            remote = row_counts.cpu().tolist()
            valid = valid and min(remote) >= 0 and sum(remote) == 1344
        check = torch.tensor([int(valid)], dtype=torch.int32, device=case.y.device)
        dist.all_reduce(check, op=dist.ReduceOp.MIN, group=group)
        if not check.item():
            raise RuntimeError(f'{smoke} smoke correctness failed on rank {rank}')
        export_trace(timer.cpu().numpy(), output / smoke, rank=rank, clock_alignment=alignment)
        if rank == 0:
            print(f'{smoke} smoke passed on 64 ranks', flush=True)
        dist.barrier(group)
        case.destroy()
        base.destroy()
        return
    arms = ARMS
    gather = torch.empty(64, dtype=torch.int64, device=case.y.device)

    if local_rank == 0:
        dg._C.set_dry_run(True)
        try:
            for arm in arms:
                set_arm(arm)
                case.run_fused(low_latency=True, combine_urma=True, timer=timer)
        finally:
            dg._C.set_dry_run(False)
    dist.barrier(group)

    reference = None
    rows = {arm: [] for arm in arms}
    worst = {}
    for pass_index, order in enumerate((arms, arms[::-1])):
        for arm in order:
            set_arm(arm)
            if local_rank == 0:
                print(f'{arm} pass {pass_index} warm-up: rank {rank}', flush=True)
            for _ in range(warmups):
                case.run_fused(low_latency=True, combine_urma=True)
            torch.npu.synchronize()
            for iteration in range(samples):
                stats.zero_()
                row_counts.fill_(-1)
                with clock.launch(f'{arm}/{pass_index}/{iteration}') as (alignment, before_launch):
                    case.run_fused(low_latency=True, combine_urma=True, timer=timer,
                                   before_launch=before_launch, cumulative_local_expert_recv_stats=stats)
                current = case.y.view(torch.int16).cpu()
                if reference is None:
                    reference = current.clone()
                valid = torch.equal(current, reference) and torch.isfinite(case.y).all().item()
                counts = stats.cpu().tolist()
                remote = row_counts.cpu().tolist()
                check = torch.tensor([int(valid and counts == [256] * 6 and min(remote) >= 0 and sum(remote) == 1344)],
                                     dtype=torch.int32, device=case.y.device)
                dist.all_reduce(check, op=dist.ReduceOp.MIN, group=group)
                if not check.item():
                    raise RuntimeError(f'{arm} correctness failed: rank={rank}, BF16={valid}, counts={counts}, URMA={sum(remote)}')
                raw = timer.cpu().numpy()
                timing = raw[:N_CORE_COUNT * COUNTERS_PER_CORE].reshape(N_CORE_COUNT, COUNTERS_PER_CORE)
                span = int(timing[:, 1].max() - timing[:, 0].min())
                if span <= 0 or (timing[:, 0] <= 0).any():
                    raise RuntimeError(f'{arm} invalid timer on rank {rank}')
                current_span = torch.tensor([span], dtype=torch.int64, device=case.y.device)
                dist.all_gather_into_tensor(gather, current_span, group=group)
                cohort = gather.cpu().tolist()
                record = dict(pass_index=pass_index, iteration=iteration, rank_min_us=min(cohort) / CYCLES_PER_US,
                              rank_max_us=max(cohort) / CYCLES_PER_US, slowest_rank=cohort.index(max(cohort)))
                rows[arm].append(record)
                if arm not in worst or record['rank_max_us'] > worst[arm][1]['cohort_rank_max_us']:
                    worst[arm] = (raw.copy(), dict(alignment, capture='worst_measured_iteration',
                                                  pass_index=pass_index, iteration=iteration,
                                                  cohort_rank_max_us=record['rank_max_us']))
            if rank == 0:
                print(f'{arm} pass {pass_index} passed {samples} timed forwards on 64 ranks', flush=True)
    for arm, (raw, alignment) in worst.items():
        export_trace(raw, output / arm, rank=rank, clock_alignment=alignment)
    if rank == 0:
        summary = {}
        for arm, records in rows.items():
            maxima = [entry['rank_max_us'] for entry in records]
            summary[arm] = dict(p50_us=statistics.median(maxima),
                                p95_us=statistics.quantiles(maxima, n=100, method='inclusive')[94],
                                samples=len(maxima))
        write_json(output / 'iterations.json', rows)
        write_json(output / 'summary.json', dict(ep=64, bs=256, routing='balanced', ranks_passed=64,
                                                 timer_protocol=TIMER_PROTOCOL_VERSION, arms=summary))
    dist.barrier(group)
    case.destroy()
    base.destroy()


def worker(local_rank, args):
    rank = args.node_rank * 8 + local_rank
    torch.set_num_threads(1)
    torch.npu.set_device(local_rank)
    dist.init_process_group('hccl', rank=rank, world_size=64, timeout=timedelta(seconds=300))
    try:
        probe = torch.tensor([rank + 1], dtype=torch.int32, device='npu')
        dist.all_reduce(probe)
        if probe.item() != 64 * 65 // 2:
            raise RuntimeError(f'HCCL rendezvous returned an invalid rank sum on rank {rank}')
        run_case(dist.group.WORLD, local_rank, args.output, args.samples, args.warmups,
                 args.smoke)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--node-rank', type=int, required=True, choices=range(8))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--samples', type=int, default=15, help='timed forwards per arm per pass')
    parser.add_argument('--warmups', type=int, default=10)
    parser.add_argument('--smoke', choices=('mte', *ARMS),
                        help='run one aligned diagnostic forward')
    args = parser.parse_args()
    if args.samples < 1 or args.warmups < 0:
        parser.error('samples must be positive and warmups must be nonnegative')
    args.output.mkdir(parents=True, exist_ok=True)
    torch.multiprocessing.spawn(worker, args=(args,), nprocs=8, join=True)
