"""One EP64 node. The local OpenSSH controller starts all eight workers."""
import argparse
import csv
from functools import partial
import os
from pathlib import Path


def select(mode):
    # The host reads this at every launch, including dry runs.
    os.environ['DG_EP64_B0_VARIANT'] = str(mode)


def check_writes(path, remote):
    # AIV1 owns the same rows during Dispatch and Combine. The counter
    # excludes checkpoint NOPs and includes ordinary and prepared WRITEs.
    expected = [0] * 32
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            if row['family'] == 'AIV_DISPATCH_BLOCK':
                expected[int(row['core'])] += int(row['rows'])
            elif row['family'] == 'AIV_COMBINE_BLOCK':
                expected[int(row['core'])] -= int(row['rows'])
    if expected != remote:
        raise RuntimeError(f'{path}: remote WRITE count mismatch: expected {expected}, got {remote}')


def run(local_rank, args):
    import torch
    import torch.distributed as dist
    import test_mega_moe as mm

    rank, world, group = mm.init_dist(local_rank, 8)
    if world != 64:
        raise ValueError(f'Expected EP64, got EP{world}')
    if Path(mm.deep_gemm._C.__file__).resolve().parent != Path.cwd() / 'deep_gemm':
        raise RuntimeError('Expected the extension from the staged source')
    clock = mm.ClockAlign(group, args.lead_us) if args.lead_us else None
    case = mm.MegaMoECase(group, 5120, 2304, 384, 6, args.bs, 1, activation_clamp=10.,
                          with_baseline=False, routing=args.routing)
    timer = mm.allocate_timer(case.buffer.buffer.device)
    try:
        case.create_inputs(args.bs)
        # Same JIT cache on each node, one cold compilation per variant and timer mode.
        mm.deep_gemm._C.set_dry_run(True)
        try:
            for i, mode in enumerate(args.modes):
                for traced in (0, 1):
                    if local_rank == 2 * i + traced:
                        select(mode)
                        case.run_fused(low_latency=True, timer=timer if traced else None)
        finally:
            mm.deep_gemm._C.set_dry_run(False)
        dist.barrier(group)
        case.clock_align = clock

        # Change the inputs and reuse both banks. Always compare with mode 0 on
        # these exact tensors, including the timer-on binary, before profiling.
        for seed in (1, 0):
            case.create_inputs(args.bs, seed_offset=seed)
            expected = None
            for mode in args.modes:
                select(mode)
                for traced in (False, True):
                    case.y.fill_(float('nan'))
                    y = case.run_fused(low_latency=True, timer=timer if traced else None)
                    bits = y.view(torch.int16).cpu()
                    if expected is None:
                        expected = bits.clone()
                    passed = torch.equal(bits, expected) and torch.isfinite(bits.view(torch.bfloat16)).all().item()
                    bad = torch.tensor([int(not passed)], dtype=torch.int32, device=y.device)
                    dist.all_reduce(bad, group=group)
                    if bad.item():
                        raise RuntimeError(f'BF16 mismatch: rank={rank} seed={seed} mode={mode} '
                                           f'timer={traced} local_pass={passed}')

        for mode in args.modes:
            select(mode)
            path = args.out / str(mode)
            path.mkdir(parents=True, exist_ok=True)
            if rank == 0:
                print(f'BS={args.bs} mode={mode} BF16 checks passed, profiling', flush=True)
            dist.barrier(group)
            sample = path / f'rank{rank:04d}_msprof.csv'
            mm.bench_msprof(partial(case.run_fused, low_latency=True), kernel_names='mega_moe_impl',
                            num_warmups=10, num_tests=30, barrier_comm_profiling=True,
                            backend='fast', sample_csv=sample)
            if not torch.equal(expected, case.y.view(torch.int16).cpu()):
                raise RuntimeError(f'Rank {rank} changed output during mode {mode} profiling')
            dist.barrier(group)
            for _ in range(10):
                case.run_fused(low_latency=True, timer=timer)
            alignment = None
            if clock:
                with clock.launch('EP64 first wave') as (alignment, before_launch):
                    case.run_fused(low_latency=True, timer=timer, before_launch=before_launch)
            else:
                case.run_fused(low_latency=True, timer=timer)
            if not torch.equal(expected, case.y.view(torch.int16).cpu()):
                raise RuntimeError(f'Rank {rank} changed output during mode {mode} trace')
            mm.export_trace(timer.cpu().numpy(), path, rank=rank, clock_alignment=alignment)
            check_writes(path / f'rank{rank:04d}_timer.csv', case.buffer._combine_urma_rows.cpu().tolist())
            dist.barrier(group)
    finally:
        case.destroy()
        dist.destroy_process_group()


if __name__ == '__main__':
    import torch.multiprocessing

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--bs', type=int, required=True)
    parser.add_argument('--modes', nargs='+', type=int, required=True)
    parser.add_argument('--routing', required=True)
    parser.add_argument('--lead-us', type=int, required=True)
    options = parser.parse_args()
    if options.modes[0] != 0 or len(options.modes) > 4 or not 1 <= options.bs <= 32:
        parser.error('Expected baseline first, at most four modes and 1..32 tokens')
    torch.multiprocessing.spawn(run, args=(options,), nprocs=8)
