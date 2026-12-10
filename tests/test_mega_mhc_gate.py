"""Check the one-launch MegaMHC + MegaGate Decode path on Ascend 950DT."""

import argparse
from statistics import median

import torch
import torch_npu  # noqa: F401

import deep_gemm
from test_mega_mhc import make_inputs, make_outputs


def check_outputs(expected, actual):
    for name in expected:
        reference, value = expected[name], actual[name]
        if reference.dtype == torch.float8_e4m3fn:
            reference, value = reference.view(torch.uint8), value.view(torch.uint8)
        torch.testing.assert_close(value.cpu(), reference.cpu(), rtol=0, atol=0, msg=name)


def capture(fn):
    fn()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        fn()
    return graph


def run_case(*, hash_routing, replicas, profile):
    rows, hidden, experts, topk = 32, 5120, 384, 6
    inputs, _ = make_inputs(rows, hidden, seed=23)
    reference, candidate = (make_outputs(inputs, "row") for _ in range(2))
    for outputs in (reference, candidate):
        outputs["ids"] = torch.empty((rows, topk), device="npu", dtype=torch.int64)
        outputs["weights"] = torch.empty((rows, topk), device="npu", dtype=torch.float32)
    row = torch.arange(rows, device="npu")
    logical_expert = torch.arange(experts, device="npu", dtype=torch.int32)
    valid = row % 3 != 2 if hash_routing or replicas else torch.ones_like(row, dtype=torch.bool)
    map_table, counts = None, None
    if replicas:
        map_table = torch.stack((logical_expert, experts + logical_expert % 32), dim=1)
        counts = (1 + (logical_expert < 32)).int()
    hash_ids = None
    if hash_routing:
        hash_ids = (row[:, None] * 3 + torch.arange(topk, device="npu")) % experts
        hash_ids = hash_ids.masked_fill(~valid[:, None], -1)

    gate_weight = torch.randn((experts, hidden), device="npu", dtype=torch.bfloat16) * 0.015
    bias = None if hash_routing else torch.randn((experts,), device="npu") * 0.01
    gate_args = dict(routed_scaling_factor=1.5, ep_rank=0, bias=bias,
                     hash_topk_ids=hash_ids, to_physical_map=map_table, logical_count=counts)
    routing = deep_gemm.MegaMhcGateRouting(
        gate_weight, topk, mask=valid, out=(candidate["ids"], candidate["weights"]), **gate_args)

    def mhc_outputs(out):
        return {name: tensor for name, tensor in out.items() if name not in ("ids", "weights")}

    reference_mhc = mhc_outputs(reference)
    candidate_mhc = mhc_outputs(candidate)

    def split():
        deep_gemm.mega_mhc(**inputs, **reference_mhc)
        deep_gemm.bf16_mega_gate(reference_mhc["y_bf16"], gate_weight, topk, valid_token_mask=valid,
                                 out=(reference["ids"], reference["weights"]), **gate_args)

    def fused():
        deep_gemm.mega_mhc(**inputs, **candidate_mhc, gate=routing)

    split()
    fused()
    check_outputs(reference, candidate)
    graph_split = capture(split)
    graph_fused = capture(fused)
    for _ in range(5):
        inputs["x"].mul_(-1)
        graph_split.replay()
        graph_fused.replay()
        check_outputs(reference, candidate)
    print(f"exact eager and graph replay parity, hash={hash_routing}, replicas={replicas}", flush=True)

    if profile:
        # Time consecutive graph replays of each variant after both were warmed.
        def time_graph(graph, trials=60):
            start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(trials):
                graph.replay()
            end.record()
            end.synchronize()
            return start.elapsed_time(end) * 1000 / trials

        split_us, fused_us = [], []
        for _ in range(5):
            split_us.append(time_graph(graph_split))
            fused_us.extend((time_graph(graph_fused), time_graph(graph_fused)))
            split_us.append(time_graph(graph_split))
        print(f"graph replay median: split={median(split_us):.3f}us fused={median(fused_us):.3f}us", flush=True)

        from deep_gemm.testing import bench_msprof

        split_names = ["mega_mhc_kernel", "mega_gate_impl"]
        fused_name = "mega_mhc_gate_kernel"
        split_profile = bench_msprof(graph_split.replay, kernel_names=split_names, flush_l2=False)
        fused_profile = bench_msprof(graph_fused.replay, kernel_names=fused_name, flush_l2=False)
        print(f"device kernels: split={[round(kernel.dur_us, 3) for kernel in split_profile]}us "
              f"fused={fused_profile.dur_us:.3f}us", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    torch.npu.set_device(0)
    available_cores = deep_gemm.get_num_sms()
    selected_cores = deep_gemm.get_mega_mhc_num_ai_cores()
    if selected_cores == 0:
        raise RuntimeError(f"At least 24 AICs required, runtime exposes {available_cores}")
    # Keep the standalone Gate comparison on the fused Gate's launch geometry.
    deep_gemm.set_num_sms(selected_cores)
    print(f"using {selected_cores} AICs of {available_cores} available", flush=True)
    torch.manual_seed(23)
    for hash_routing, replicas in ((False, False), (False, True), (True, True)):
        run_case(hash_routing=hash_routing, replicas=replicas, profile=args.profile and not replicas)
