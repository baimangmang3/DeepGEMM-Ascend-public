#!/usr/bin/env python3
"""Run on two hosts with torchrun --nproc-per-node=8 --nnodes=2."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import socket
import statistics

from model import (BS, BUFFER_BYTES, SOURCE_BYTES, PAYLOAD_PER_RANK,
                   CASES, WORDS, WORKERS, payload, expected,
                   validate_plan, distribution, aggregate)


def trace_events(ticks, rank, mode, info):
    events = []
    offset, origin = info["offset_cycles"], info["reference_cycle"]
    scale = info.get("cycles_per_us", 1000)
    for worker, lane in enumerate(ticks):
        is_urma = worker < CASES[mode]
        labels = ["INIT"]
        if is_urma:
            for _ in range(2):
                labels += ["WQE_BUFFER_WAIT", "WQE_BUILD", "SQ_COPY_ISSUE",
                           "SQ_COPY_WAIT", "DOORBELL"]
            labels += ["CQ_WAIT"]
        else:
            for _ in range(3):
                labels += ["MTE2_ISSUE", "MTE2_TO_MTE3_WAIT", "MTE3_ISSUE"]
            labels += ["MTE3_DRAIN"]
        count = len(labels) - 1
        boundaries = [lane[0], *lane[2:2 + count], lane[1]]
        if len(boundaries) != len(labels) + 1 or any(v <= 0 for v in boundaries):
            raise ValueError("incomplete stage trace")
        if any(b < a for a, b in zip(boundaries, boundaries[1:])):
            raise ValueError("unordered stage trace")
        for label, start, end in zip(labels, boundaries, boundaries[1:]):
            events.append(dict(name=label, cat="URMA" if is_urma else "MEM",
                               ph="X", pid=rank, tid=1000 + rank * WORKERS + worker,
                               args=dict(rank=rank, worker=worker),
                               ts=(start + offset - origin) / scale,
                               dur=(end - start) / scale))
    return events


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--clock-backend", choices=["deepgemm", "tilexr"], default="deepgemm")
    p.add_argument("--clock-endpoint", default="127.0.0.1:10067")
    p.add_argument("--clock-domain", type=int, default=100)
    p.add_argument("--clock-transport", choices=["auto", "memory", "urma", "rdma"], default="memory")
    p.add_argument("--lead-us", type=int, default=200000)
    p.add_argument("--warmups", type=int, default=10)
    p.add_argument("--samples", type=int, default=30)
    p.add_argument("--profile-samples", type=int, default=1)
    a = p.parse_args()
    if a.warmups < 0 or a.samples < 1 or a.profile_samples < 1 or not 1000 <= a.lead_us <= 10000000:
        p.error("invalid sampling count or lead time")
    if a.clock_transport == "rdma":
        p.error("RDMA calibration needs explicit NIC options, unsupported by this minimal runner")
    return a


def main():
    args = arguments()
    plan = validate_plan()
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    # Imports stay below dry-run so CPU preparation needs no NPU dependencies.
    import torch
    import torch_npu  # noqa: F401
    import torch.distributed as dist
    import deep_gemm
    from deep_gemm import _C
    from alignment import create
    from datetime import timedelta

    local = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local)
    dist.init_process_group("hccl", timeout=timedelta(seconds=120))
    group = dist.group.WORLD
    rank = group.rank()
    if group.size() != 16 or int(os.environ["LOCAL_WORLD_SIZE"]) != 8:
        raise RuntimeError("requires two hosts, each with exactly eight local ranks")

    def gather(value):
        result = [None] * 16
        dist.all_gather_object(result, value)
        return result

    hosts = gather(socket.gethostname())
    if len(set(hosts)) != 2 or len(set(hosts[:8])) != 1 or len(set(hosts[8:])) != 1:
        raise RuntimeError("requires contiguous host ranks 0..7 and 8..15")
    # Exclusive rank directories avoid overwriting prior results.
    out = args.output / f"rank{rank:02d}"
    out.mkdir(parents=True, exist_ok=False)
    comm = group._get_backend(torch.device("npu", local)).get_hccl_comm_name(rank)
    arena = _C.SymmBuffer(rank, 16, comm, BUFFER_BYTES)
    arena._prepare_combine_urma([0] * 8 + [1] * 8)
    ticks = torch.empty((WORKERS, WORDS), dtype=torch.int64, device="npu")
    align = create(args, group)
    _C._ep16_send_warmup()  # Compile both specializations before scheduling deadlines.
    stream = torch.npu.current_stream()
    event_start, event_end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    manifest = dict(spec=plan, arguments={k: str(v) if isinstance(v, Path) else v
                                        for k, v in vars(args).items()},
                    rank=rank, host=hosts[rank], clock_backend=args.clock_backend,
                    clock_package=getattr(align, "metadata", None),
                    torch=torch.__version__, torch_npu=torch_npu.__version__,
                    deep_gemm=deep_gemm.__file__,
                    source_sha256={
                        "tests/ep16_send/run.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                        "tests/ep16_send/model.py": hashlib.sha256(Path(__file__).with_name("model.py").read_bytes()).hexdigest(),
                        "tests/ep16_send/alignment.py": hashlib.sha256(Path(__file__).with_name("alignment.py").read_bytes()).hexdigest(),
                        "deep_gemm/include/deep_gemm/ep16_send.hpp": hashlib.sha256(
                            (Path(deep_gemm.__file__).resolve().parent / "include/deep_gemm/ep16_send.hpp").read_bytes()
                        ).hexdigest(),
                    })
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    summaries = []

    def round_once(mode, iteration, profile):
        data = b"".join(payload(rank, token, iteration) for token in range(BS))
        source = torch.tensor(list(data), dtype=torch.int8, device="npu")
        reference = torch.tensor(list(expected(rank, iteration)), dtype=torch.int8)
        arena.buffer[:SOURCE_BYTES].copy_(source)
        arena.buffer[SOURCE_BYTES:].zero_()
        ticks.zero_()
        stream.synchronize()
        dist.barrier()
        with align.launch(f"{mode}/{iteration}") as (info, before):
            before()
            event_start.record(stream)
            _C._ep16_send(arena, rank, CASES[mode], ticks, profile)
            event_end.record(stream)
        stream.synchronize()
        # Sending completion plus all-rank rendezvous precedes receive validation.
        dist.barrier()
        raw = ticks.cpu().tolist()
        ok = bool(torch.equal(arena.buffer[SOURCE_BYTES:].cpu(), reference))
        complete = all(row[0] > 0 and row[1] > row[0] for row in raw)
        offset = info["offset_cycles"]
        scale = info.get("cycles_per_us", 1000)
        row = dict(rank=rank, iteration=iteration, valid=ok and complete,
                   start=min(t[0] for t in raw) + offset,
                   end=max(t[1] for t in raw) + offset,
                   event_us=event_start.elapsed_time(event_end) * 1000,
                   **dict(info, cycles_per_us=scale))
        all_rows = gather(row)
        if not all(r["valid"] for r in all_rows):
            (out / f"{mode}-failed{iteration}.json").write_text(json.dumps(
                dict(rank_samples=all_rows, ticks=raw), indent=2))
        metrics = aggregate(all_rows, scale)
        metrics.update(urma_gbps_per_rank=metrics["gbps_per_rank"] * CASES[mode] / WORKERS,
                       mem_gbps_per_rank=metrics["gbps_per_rank"] * (WORKERS - CASES[mode]) / WORKERS)
        return row, metrics, raw

    try:
        for mode in CASES:
            for iteration in range(args.warmups):
                round_once(mode, iteration, False)
            performance = []
            with (out / f"{mode}.jsonl").open("x") as log:
                for iteration in range(args.samples):
                    row, metrics, raw = round_once(mode, iteration + args.warmups, False)
                    performance.append(metrics)
                    log.write(json.dumps(dict(rank_sample=row, metrics=metrics, ticks=raw)) + "\n")
                    log.flush()
            prof = []
            for iteration in range(args.profile_samples):
                row, metrics, raw = round_once(mode, iteration + args.warmups + args.samples, True)
                prof.append(metrics)
                (out / f"{mode}-profile{iteration}.json").write_text(json.dumps(
                    dict(rank_sample=row, metrics=metrics, ticks=raw), indent=2))
                trace = trace_events(raw, rank, mode, row)
                (out / f"{mode}-trace{iteration}.json").write_text(json.dumps(
                    dict(traceEvents=trace, displayTimeUnit="us")))
            summary = dict(case=mode, status="PASS", samples=args.samples,
                           bytes_per_rank=PAYLOAD_PER_RANK,
                           performance={key: distribution([m[key] for m in performance])
                                        for key in ("global_us", "gbps_per_rank", "event_max_us")},
                           profile_global_us=distribution([m["global_us"] for m in prof]),
                           profile_overhead_ratio=statistics.median(m["global_us"] for m in prof) /
                           statistics.median(m["global_us"] for m in performance))
            summaries.append(summary)
            if rank == 0:
                print(json.dumps(summary), flush=True)
        (out / "summary.json").write_text(json.dumps(summaries, indent=2))
        with (out / "summary.csv").open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["case", "status", "p50_us", "p95_us", "p50_gbps_per_rank"])
            writer.writeheader()
            for row in summaries:
                writer.writerow(dict(case=row["case"], status=row["status"],
                                     p50_us=row["performance"]["global_us"]["p50"],
                                     p95_us=row["performance"]["global_us"]["p95"],
                                     p50_gbps_per_rank=row["performance"]["gbps_per_rank"]["p50"]))
    finally:
        if hasattr(align, "close"):
            align.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
