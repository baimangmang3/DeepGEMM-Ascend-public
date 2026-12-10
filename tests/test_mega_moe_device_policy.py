"""EP32/64 integration check: keep one 1024-token buffer across ragged V0/V5/MTE launches."""
import argparse
import os

import torch
import torch.distributed as dist

import deep_gemm
from deep_gemm.testing.envs import init_dist
from test_mega_moe import MegaMoECase


def run(local_rank, args):
    rank, world, group = init_dist(local_rank, args.num_processes)
    if args.num_processes != 8 or world not in (32, 64):
        raise ValueError('This test requires four or eight hosts with eight ranks each')
    experts = world * 6
    options = {'combine_urma': True} if world == 32 else {}
    case = MegaMoECase(group, 5120, 2304, experts, 6, 1024, 1, with_baseline=False, routing='balanced')
    auto = case.buffer
    ref = deep_gemm.SymmBuffer(group, experts, 1024, 6, 5120, 2304, num_shared_experts=1)
    try:
        # Rank zero stays empty. The maximum moves across hosts, including consecutive
        # changes of mode on the same allocation. The first call uses the official API.
        cases = [(256, 1), (512, 2), (32, 1), (768, 0), (1024, 2), (192, 0), (0, 0), (64, 1), (512, 2)]
        for step, (maximum, backend) in enumerate(cases):
            owner = (step * 9 + 7) % (world - 1) + 1
            tokens = maximum if rank == owner else (0 if rank % 8 == 0 else min(maximum, rank % 31))
            if step == len(cases) - 1:
                tokens = maximum  # A balanced full wave also exercises the V5 Lag candidate.
            case.buffer = auto
            case.create_inputs(tokens, seed_offset=step + 1)
            y = torch.empty_like(case.y)
            deep_gemm.fp8_fp4_mega_moe(y, case.transformed_l1_weights, case.transformed_l2_weights, auto,
                                       shared_l1_weights=case.transformed_shared_l1_weights,
                                       shared_l2_weights=case.transformed_shared_l2_weights,
                                       activation_clamp=case.activation_clamp, **options)
            observed = auto.handle._last_batch_decision().cpu().tolist()
            writes = auto.handle._combine_urma_rows.sum()
            remote = ((case.topk_idx // 6 // 8) != (rank // 8)).sum() if backend else torch.zeros_like(writes)
            case.buffer = ref
            case.create_inputs(tokens, seed_offset=step + 1)
            expected = case.run_fused(low_latency=True, combine_urma=False)
            violations = torch.tensor([observed != [maximum, backend], not torch.equal(y, expected),
                                       not bool(torch.isfinite(y).all())], device=y.device, dtype=torch.int64)
            totals = torch.stack((writes, remote)).long()
            dist.all_reduce(violations, group=group)
            dist.all_reduce(totals, group=group)
            if violations.any() or totals[0] != totals[1]:
                raise AssertionError((step, maximum, backend, observed, violations.tolist(), totals.tolist()))
            if rank == 0:
                print(f'max_bs={maximum} backend={("mte", "v0", "v5")[backend]} '
                      f'URMA_WRITEs={totals[0].item()} output/decision matched on {world} ranks', flush=True)
    finally:
        case.buffer = auto
        ref.destroy()
        case.destroy()
        dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-processes', type=int, default=8)
    args = parser.parse_args()
    os.environ['DEEP_GEMM_POD_UNION_URMA_MIN_TOKENS'] = '32'
    torch.multiprocessing.spawn(run, args=(args,), nprocs=args.num_processes)
