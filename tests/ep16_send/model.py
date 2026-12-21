"""Fixed EP16 workload and statistics, importable without torch/CANN."""
import math
from collections import Counter

WORLD, BS, TOPK, ROW_BYTES = 16, 64, 6, 5120
WORKERS, ROWS, WORDS = 16, 12, 64
SOURCE_BYTES = BS * ROW_BYTES
BUFFER_BYTES = (BS + WORKERS * ROWS) * ROW_BYTES
PAYLOAD_PER_RANK = WORKERS * ROWS * ROW_BYTES
CASES = {"mem": 0, "urma": 16, "hybrid": 8}


def routes(rank, worker):
    peer = (8 ^ (rank & 8)) + ((rank + worker) & 7)
    first = (worker // 8) * ROWS
    for ordinal in range(first, first + ROWS):
        token = (peer + ordinal * WORLD) // TOPK
        destination = SOURCE_BYTES + ((rank % 8) * 24 + ordinal) * ROW_BYTES
        yield peer, token, destination


def payload(rank, token, iteration):
    # Vary every byte, token, sender and iteration. Values fit signed int8.
    return bytes((rank * 17 + token * 7 + byte * 13 + (byte // 251) * 19 +
                  iteration * 23) % 127 + 1 for byte in range(ROW_BYTES))


def expected(rank, iteration):
    result = bytearray(BUFFER_BYTES - SOURCE_BYTES)
    covered = set()
    for sender in range(WORLD):
        for worker in range(WORKERS):
            for peer, token, dest in routes(sender, worker):
                if peer == rank:
                    offset = dest - SOURCE_BYTES
                    if offset in covered:
                        raise ValueError("duplicate destination")
                    covered.add(offset)
                    result[offset:offset + ROW_BYTES] = payload(sender, token, iteration)
    if len(covered) != WORKERS * ROWS:
        raise ValueError("incomplete receive coverage")
    return bytes(result)


def validate_plan():
    for rank in range(WORLD):
        targets = [[(token * TOPK + choice) % WORLD for choice in range(TOPK)]
                   for token in range(BS)]
        assert all(len(set(row)) == TOPK for row in targets)
        planned = Counter((peer, token) for worker in range(WORKERS)
                          for peer, token, _ in routes(rank, worker))
        reference = Counter((peer, token) for token, peers in enumerate(targets)
                            for peer in peers if peer // 8 != rank // 8)
        assert planned == reference and sum(planned.values()) == 192
        for mode, count in CASES.items():
            ledger = Counter()
            for worker in range(WORKERS):
                for peer, _, _ in routes(rank, worker):
                    ledger[(peer, "urma" if worker < count else "mem")] += ROW_BYTES
            assert sum(ledger.values()) == PAYLOAD_PER_RANK
            if mode == "hybrid":
                assert set(ledger.values()) == {12 * ROW_BYTES}
    return {"world": WORLD, "bs_per_rank": BS, "topk": TOPK, "row_bytes": ROW_BYTES,
            "bytes_per_rank": PAYLOAD_PER_RANK, "total_bytes": WORLD * PAYLOAD_PER_RANK,
            "cases": CASES, "active_workers": WORKERS, "routes_per_rank": 192}


def distribution(values):
    ordered = sorted(values)
    def quantile(q):
        pos = (len(ordered) - 1) * q
        lo = math.floor(pos)
        return ordered[lo] + (ordered[math.ceil(pos)] - ordered[lo]) * (pos - lo)
    if not ordered or not all(math.isfinite(v) and v > 0 for v in ordered):
        raise ValueError("invalid distribution")
    return {"p50": quantile(.5), "p95": quantile(.95),
            "min": ordered[0], "max": ordered[-1]}


def aggregate(rows, cycles_per_us):
    if len(rows) != WORLD or {r["rank"] for r in rows} != set(range(WORLD)):
        raise ValueError("need exactly 16 distinct ranks")
    if len({r["reference_cycle"] for r in rows}) != 1:
        raise ValueError("inconsistent release reference")
    if len({r["cycles_per_us"] for r in rows}) != 1 or cycles_per_us <= 0:
        raise ValueError("inconsistent clock frequency")
    if any(not r["valid"] or not math.isfinite(r["event_us"]) or r["event_us"] <= 0 for r in rows):
        raise ValueError("invalid rank sample")
    starts, ends = [r["start"] for r in rows], [r["end"] for r in rows]
    duration_us = (max(ends) - min(starts)) / cycles_per_us
    if duration_us <= 0 or any(e <= s for s, e in zip(starts, ends)):
        raise ValueError("invalid transfer interval")
    bw = PAYLOAD_PER_RANK / (duration_us * 1000)
    return {"global_us": duration_us, "gbps_per_rank": bw,
            "aggregate_gbps": bw * WORLD,
            "event_max_us": max(r["event_us"] for r in rows),
            "start_skew_us": (max(starts) - min(starts)) / cycles_per_us,
            "release_skew_us": (max(r["release_cycle"] for r in rows) -
                                min(r["release_cycle"] for r in rows)) / cycles_per_us,
            "error_bound_max_us": max(r["error_bound_cycles"] for r in rows) / cycles_per_us}
