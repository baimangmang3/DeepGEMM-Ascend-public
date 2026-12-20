"""EP8 NPU regression for packed URMA returns, including backend and bank reuse.

Run from the repository with python tests/test_combine_return_ep8.py on one 8-card host.
"""
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from deep_gemm.testing.envs import init_dist
from test_mega_moe import MegaMoECase


def worker(local_rank):
    rank, _, group = init_dist(local_rank, 8)
    case = MegaMoECase(group, 5120, 2304, 48, 6, 1024, num_shared_experts=1,
                       with_baseline=False, routing="balanced")
    rows = case.buffer._combine_urma_rows
    assert rows is not None
    refs = {}
    cases = [(127, False), (128, True), (512, False), (513, True),
             (128 if rank % 2 else 64, False)]
    try:
        # Keep one allocation at capacity 1024. The second pass changes both the
        # route layout and the active rows, and revisits both banks several times.
        for low_latency in (False, True, False, True):
            for case_id, (bs, masked) in enumerate(cases):
                case.create_inputs(bs, seed_offset=bs)
                if masked:
                    case.buffer.topk_idx[:bs:3, 1] = -1
                dist.barrier(group)
                out = case.run_fused(low_latency=low_latency).cpu()
                assert torch.isfinite(out).all() and out.abs().max() > 0
                bits = out.view(torch.int16)
                if case_id not in refs:
                    refs[case_id] = bits.clone()
                else:
                    assert torch.equal(refs[case_id], bits), (rank, bs, low_latency)
                if low_latency:
                    assert int(rows.cpu().sum()) > 0, (rank, bs)
        dist.barrier(group)
        if rank == 0:
            print("PASS EP8: MTE and URMA outputs match for all ranks and all batch sizes", flush=True)
    finally:
        case.destroy()
        dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(worker, nprocs=8)
