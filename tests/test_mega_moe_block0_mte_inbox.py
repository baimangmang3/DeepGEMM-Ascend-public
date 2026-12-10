"""Compare the opt-in MegaMoE block-0 MTE inbox with MTE pull on one EP8 node."""

import argparse
import os


EP = 8
HIDDEN, INTERMEDIATE, EXPERTS, TOPK, SHARED = 5120, 2304, 48, 6, 1
LOCAL_EXPERTS = EXPERTS // EP
MAX_BLOCK0_ROWS = 256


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
    case.create_inputs(tokens, seed_offset=seed_offset)
    if mask_expert0:
        case.topk_idx.masked_fill_(case.topk_idx.remainder(LOCAL_EXPERTS) == 0, -1)
        baseline.topk_idx[:tokens].copy_(case.topk_idx)
    copy_inputs(case, inbox, tokens)

    routes = case.topk_idx.cpu().flatten()
    totals = torch.bincount(routes[routes >= 0], minlength=EXPERTS).to(device=case.y.device, dtype=torch.int32)
    dist.all_reduce(totals, group=group)
    totals = totals.reshape(EP, LOCAL_EXPERTS)
    expert0_rows = check_expert0_rows(totals[:, 0].cpu().tolist())
    assert expert0_rows == [0 if mask_expert0 else tokens] * EP, expert0_rows
    expected = totals[group.rank()]

    outputs = []
    try:
        for buffer in (baseline, inbox):
            case.buffer = buffer
            out = torch.full_like(case.y, float('nan'))
            received = torch.zeros_like(expected)
            case.run_fused(received, out=out, low_latency=True, combine_urma=False)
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
    from deep_gemm.testing.envs import init_dist
    from test_mega_moe import MegaMoECase, benchmark

    rank, world, group = init_dist(local_rank, EP)
    try:
        assert world == EP
        for tokens in args.num_tokens:
            case = MegaMoECase(group, HIDDEN, INTERMEDIATE, EXPERTS, TOPK, tokens, SHARED,
                               activation_clamp=10, with_baseline=False, routing='balanced')
            inbox = None
            baseline = case.buffer
            try:
                inbox = deep_gemm.SymmBuffer(group, EXPERTS, tokens, TOPK, HIDDEN, INTERMEDIATE,
                                             num_shared_experts=SHARED, block0_mte_inbox=True)
                verify_case(case, inbox, tokens, seed_offset=0, mask_expert0=False)
                if tokens == 32:
                    verify_case(case, inbox, tokens, seed_offset=0, mask_expert0=True)
                verify_case(case, inbox, tokens, seed_offset=1, mask_expert0=False)
                if rank == 0:
                    print(f'BS{tokens} passed BF16 and expert count checks on all ranks', flush=True)

                if args.bench:
                    case.create_inputs(tokens)
                    copy_inputs(case, inbox, tokens)
                    for name, buffer in (('MTE pull', baseline), ('block-0 MTE inbox', inbox)):
                        case.buffer = buffer
                        result = benchmark(case, skip_baseline_timing=True, low_latency=True)
                        if rank == 0:
                            print(f'BS{tokens} {name} | {result}', flush=True)
            finally:
                case.buffer = baseline
                if inbox is not None:
                    inbox.destroy()
                case.destroy()
                torch.npu.empty_cache()
            dist.barrier(group)
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-tokens', type=int, nargs='+', default=[32, 64, 128, 256])
    parser.add_argument('--bench', action='store_true', help='Also run the existing untraced fused benchmark')
    args = parser.parse_args()
    if any(not 1 <= tokens <= MAX_BLOCK0_ROWS for tokens in args.num_tokens):
        parser.error('--num-tokens must be in 1..256 for this balanced EP8 fixture')
    if os.environ.get('WORLD_SIZE', '1') != '1':
        parser.error('run this test on a single node with eight devices')

    import torch.multiprocessing

    torch.multiprocessing.spawn(worker, args=(args,), nprocs=EP)


if __name__ == '__main__':
    main()
