"""MegaMoE integration examples. Run one scenario per torchrun job (see the guide)."""

import argparse
import os

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401  # register the NPU backend

import deep_gemm_pod as pod


H, I = 5120, 2304
FP8, FP4 = torch.float8_e4m3fn, torch.int8  # FP4 stores two E2M1 values per byte


def synthetic_weights(local_experts):
    """Return raw (weight, scale) pairs. Shared FP8 weights omit the expert axis."""
    shared = local_experts is None
    batch = () if shared else (local_experts,)
    pairs = []
    for n, k in ((2 * I, H), (H, I)):
        # E4M3 1.0 or two E2M1 1.0 values. Two E8M0 scales per int16.
        w = torch.full((*batch, n, k if shared else k // 2), 0x38 if shared else 0x22,
                       device="npu", dtype=torch.uint8).view(FP8 if shared else FP4)
        sf = torch.full((*batch, n, k // 64), 0x7979, device="npu", dtype=torch.int16)
        pairs.append((w, sf))
    return pairs


class Layer:
    def __init__(self, group, capacity, *, dtype=FP8, experts=384, topk=6, base=None):
        self.buf = pod.SymmBuffer(
            group, experts, capacity, topk, H, I, num_shared_experts=1,
            input_dtype=dtype, base=base,
        )
        self.a4 = dtype == FP4
        # In a model, pass this layer's original checkpoint pairs to transform_weights.
        self.routed = self.buf.transform_weights(*synthetic_weights(experts // group.size()))
        self.shared = self.buf.transform_weights(*synthetic_weights(None))

    def fill(self, rows, valid, *, scale=121):
        """Stand in for mHC and Gate. Refresh every input before using shared scratch."""
        b = self.buf
        if not 0 <= valid <= rows <= b.num_max_tokens_per_rank:
            raise ValueError("Expected 0 <= valid <= rows <= capacity")
        q = b.mhc_outputs(rows, use_a4=self.a4)
        q["y_fp8"].view(torch.uint8).fill_(0x38)
        q["y_fp8_routed_sf"].fill_(scale * 257)
        if self.a4:
            q["y_fp4"].fill_(0x22)
            q["y_routed_sf"].fill_(scale * 257)

        # Each token selects distinct experts. Padded routes are ignored.
        k, ep = b.num_topk, b.group.size()
        j = torch.arange(valid * k, dtype=torch.int64) + b.group.rank() * k
        ids = (j % ep) * (b.num_experts // ep) + (j // ep) % (b.num_experts // ep)
        b.topk_idx[:rows].fill_(-1)
        b.topk_weights[:rows].zero_()
        b.topk_idx[:valid].copy_(ids.reshape(valid, k).to("npu"))
        b.topk_weights[:valid].fill_(1.0 / k)
        if valid < rows:
            q["y_fp8"][valid:].view(torch.uint8).zero_()
            if self.a4:
                q["y_fp4"][valid:].zero_()

    def launch(self, y, *, ll):
        b = self.buf
        pod.fp8_fp4_mega_moe(
            y, *self.routed, b, *self.shared, low_latency=ll,
            y_fp4=b.x_A4[:y.size(0)] if self.a4 else None,
        )

    def run(self, rows, *, ll):
        self.fill(rows, rows)
        y = torch.full((rows, H), float("nan"), device="npu", dtype=torch.bfloat16)
        self.launch(y, ll=ll)
        check(y)
        return y


def check(y):
    if not torch.isfinite(y).all().item() or not y.ne(0).any().item():
        raise RuntimeError("Expected finite, nonzero output for the synthetic input")


def decode(group):
    layer = Layer(group, 1024)
    for rows in (32, 28 + group.rank() % 8, 128, 1024, 32):
        layer.run(rows, ll=True)


def prefill(group):
    layer = Layer(group, 16384)
    for rows in (2048, 4096, 8192, 16384):
        layer.run(rows, ll=False)


def mixed(group):
    a8 = Layer(group, 1024, dtype=FP8)
    a4 = Layer(group, 1024, dtype=FP4)
    first = a8.run(32, ll=True)
    first_a4 = a4.run(64, ll=True)
    a4.run(128, ll=True)
    torch.testing.assert_close(a8.run(32, ll=True), first, rtol=0, atol=0)
    torch.testing.assert_close(a4.run(64, ll=True), first_a4, rtol=0, atol=0)


def speculative(group):
    target = Layer(group, 1024, dtype=FP8)
    draft = Layer(group, 64, dtype=FP8, experts=256, topk=4, base=target.buf)
    assert target.buf.handle is draft.buf.handle
    first = target.run(256, ll=True)
    draft.run(32, ll=True)
    draft.run(16, ll=True)
    torch.testing.assert_close(target.run(256, ll=True), first, rtol=0, atol=0)


def graphs(group):
    buckets = (32, 64, 128)
    layer = Layer(group, max(buckets))
    captured = {}
    for rows in buckets:
        y = layer.run(rows, ll=True)  # compile and warm up outside capture
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            layer.launch(y, ll=True)
        captured[rows] = graph, y

    # The scheduler supplies a group-wide upper bound; valid rows can differ.
    for upper, scale in ((32, 121), (35, 120), (95, 121), (30, 120)):
        rows = next(size for size in buckets if size >= upper)
        valid = upper - group.rank() % 4
        graph, y = captured[rows]
        reference = torch.empty_like(y)
        layer.fill(rows, valid, scale=scale)
        layer.launch(reference, ll=True)
        layer.fill(rows, valid, scale=scale)
        y.fill_(float("nan"))
        graph.replay()
        check(y[:valid])
        torch.testing.assert_close(y[:valid], reference[:valid], rtol=0, atol=0)
        # Consume y[:valid] before reusing this bucket, or clone it.


CASES = {fn.__name__: fn for fn in (decode, prefill, mixed, speculative, graphs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    args = parser.parse_args()
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    try:
        group = dist.group.WORLD
        if group.size() not in (8, 16, 32, 64):
            raise ValueError("Use EP8, EP16, EP32 or EP64 for these examples")
        pod.set_num_sms(32)
        CASES[args.case](group)
        torch.npu.synchronize()
        dist.barrier()
        if group.rank() == 0:
            print(f"{args.case}: PASS (EP{group.size()})", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
