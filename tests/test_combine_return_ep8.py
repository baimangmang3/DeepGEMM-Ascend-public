"""EP8 NPU regression for packed and row-wise URMA returns on one LL buffer.

Run from the repository with python tests/test_combine_return_ep8.py on one 8-card host.
"""
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from deep_gemm.testing.envs import init_dist
from test_mega_moe import MegaMoECase


def worker(local_rank):
    rank, world, group = init_dist(local_rank, 8)
    assert world == 8, f"expected one EP8 group, got EP{world}"
    refs = []
    cases = [(127, False), (128, True), (512, False), (513, True),
             (128 if rank % 2 else 64, False), (64 if rank % 2 else 128, True)]
    try:
        # Separate HT and LL allocations. Within LL, reuse both banks across
        # packed/row-wise layouts and across different per-rank batch sizes.
        for low_latency in (False, True):
            case = MegaMoECase(group, 5120, 2304, 48, 6, 1024, num_shared_experts=1,
                               with_baseline=False, routing="balanced")
            try:
                rows = case.buffer._combine_urma_rows
                assert not low_latency or rows is not None, "EP8 URMA channels were not prepared"
                for _ in range(2 if low_latency else 1):
                    for case_id, (bs, masked) in enumerate(cases):
                        case.create_inputs(bs, seed_offset=case_id)
                        if masked:
                            case.buffer.topk_idx[:bs:3, 1] = -1
                        dist.barrier(group)
                        out = case.run_fused(low_latency=low_latency).cpu()
                        assert torch.isfinite(out).all() and out.abs().max() > 0, (rank, bs, low_latency)
                        bits = out.view(torch.int16)
                        if low_latency:
                            assert torch.equal(refs[case_id], bits), (rank, bs, masked, "LL/HT output mismatch")
                            assert int(rows.cpu().sum()) > 0, (rank, bs, "no URMA return rows")
                        else:
                            refs.append(bits.clone())
                dist.barrier(group)
            finally:
                case.destroy()
        dist.barrier(group)
        if rank == 0:
            print("PASS EP8: LL returns match HT MTE across pack thresholds, mixed BS and bank reuse", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(worker, nprocs=8)
