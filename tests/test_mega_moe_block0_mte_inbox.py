"""Compare MegaMoE block-0 MTE inbox with MTE pull on EP8 or 8x8 EP64."""

import argparse
import os


LOCAL_RANKS = 8
HIDDEN, INTERMEDIATE, TOPK, SHARED = 5120, 2304, 6, 1
LOCAL_EXPERTS = 6
MAX_BLOCK0_ROWS = 256


def experts_for_world(world):
    if world not in (8, 64):
        raise ValueError('use EP8 on one node or EP64 on eight nodes with eight devices each')
    return world * LOCAL_EXPERTS


def check_expert0_rows(counts):
    if any(not 0 <= count <= MAX_BLOCK0_ROWS for count in counts):
        raise ValueError(f"each target's expert 0 must receive at most {MAX_BLOCK0_ROWS} rows, got {counts}")
    return counts


def copy_inputs(case, buffer, tokens):
    buffer.x[:tokens].copy_(case.x[0])
    buffer.x_sf[:tokens].copy_(case.x[1])
    buffer.topk_idx[:tokens].copy_(case.topk_idx)
    buffer.topk_weights[:tokens].copy_(case.topk_weights)


def verify_case(case, inbox, tokens, seed_offset, mask_expert0):
    import torch
    import torch.distributed as dist

    baseline = case.buffer
    group = baseline.group
    world = group.size()
    case.create_inputs(tokens, seed_offset=seed_offset)
    if mask_expert0:
        case.topk_idx.masked_fill_(case.topk_idx.remainder(LOCAL_EXPERTS) == 0, -1)
        baseline.topk_idx[:tokens].copy_(case.topk_idx)
    copy_inputs(case, inbox, tokens)

    routes = case.topk_idx.cpu().flatten()
    totals = torch.bincount(routes[routes >= 0], minlength=baseline.num_experts).to(device=case.y.device, dtype=torch.int32)
    dist.all_reduce(totals, group=group)
    totals = totals.reshape(world, LOCAL_EXPERTS)
    expert0_rows = check_expert0_rows(totals[:, 0].cpu().tolist())
    assert expert0_rows == [0 if mask_expert0 else tokens] * world, expert0_rows
    expected = totals[group.rank()]

    outputs = []
    try:
        for buffer in (baseline, inbox):
            case.buffer = buffer
            out = torch.full_like(case.y, float('nan'))
            received = torch.zeros_like(expected)
            case.run_fused(received, out=out, low_latency=True)
            torch.npu.synchronize()
            assert torch.isfinite(out).all().item(), f'nonfinite BF16 output on rank {group.rank()}'
            assert torch.equal(received, expected), f'expert counts differ on rank {group.rank()}'
            outputs.append(out.view(torch.int16))
    finally:
        case.buffer = baseline
    assert torch.equal(*outputs), f'block-0 MTE inbox changes BF16 output on rank {group.rank()}'
    dist.barrier(group)


def worker(local_rank, args):
    import torch
    import torch.distributed as dist

    import deep_gemm
    from deep_gemm.mega.pod_union_policy import select_pod_union_flash_policy
    from deep_gemm.testing.envs import init_dist
    from test_mega_moe import MegaMoECase

    rank, world, group = init_dist(local_rank, LOCAL_RANKS)
    owners = []
    try:
        experts = experts_for_world(world)
        rank_hosts = [r // LOCAL_RANKS for r in range(world)]
        cases = [
            (tokens, select_pod_union_flash_policy(
                tokens, ep=world, local_ranks=LOCAL_RANKS, hidden=HIDDEN,
                intermediate_hidden=INTERMEDIATE, experts=experts, topk=TOPK,
                shared=SHARED, low_latency=True,
            )) for tokens in args.num_tokens
        ]
        if any(policy.union_sync is not None for _, policy in cases):
            raise ValueError('the selected Combine policy uses POD Union, which is incompatible with block-0 MTE inbox')
        for inbox_enabled in (False, True):
            owners.append(deep_gemm.SymmBuffer(
                group, experts, max(args.num_tokens), TOPK, HIDDEN, INTERMEDIATE,
                num_shared_experts=SHARED, block0_mte_inbox=inbox_enabled,
            ))
        if any(policy.combine_urma for _, policy in cases):
            for buffer in owners:
                buffer.prepare_combine_urma(rank_hosts)

        for tokens, policy in cases:
            case = MegaMoECase(group, HIDDEN, INTERMEDIATE, experts, TOPK, tokens, SHARED,
                               activation_clamp=10, with_baseline=False, routing='balanced', base=owners[0])
            inbox = None
            try:
                inbox = deep_gemm.SymmBuffer(group, experts, tokens, TOPK, HIDDEN, INTERMEDIATE,
                                             num_shared_experts=SHARED, base=owners[1])
                case.combine_urma = policy.combine_urma
                verify_case(case, inbox, tokens, seed_offset=0, mask_expert0=False)
                if tokens == 32:
                    verify_case(case, inbox, tokens, seed_offset=0, mask_expert0=True)
                verify_case(case, inbox, tokens, seed_offset=1, mask_expert0=False)
                if rank == 0:
                    print(f'EP{world} BS{tokens} Combine={policy.backend} passed BF16 and expert count checks', flush=True)
            finally:
                if inbox is not None:
                    inbox.destroy()
                case.destroy()
                torch.npu.empty_cache()
            dist.barrier(group)
    finally:
        for buffer in reversed(owners):
            buffer.destroy()
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-tokens', type=int, nargs='+', default=[32, 64, 128, 256])
    args = parser.parse_args()
    if any(not 1 <= tokens <= MAX_BLOCK0_ROWS for tokens in args.num_tokens):
        parser.error('--num-tokens must be in 1..256 for this balanced fixture')
    if os.environ.get('WORLD_SIZE', '1') not in ('1', '8'):
        parser.error('WORLD_SIZE is the number of nodes, use 1 or 8 with eight devices on each node')

    import torch.multiprocessing

    torch.multiprocessing.spawn(worker, args=(args,), nprocs=LOCAL_RANKS)


if __name__ == '__main__':
    main()
