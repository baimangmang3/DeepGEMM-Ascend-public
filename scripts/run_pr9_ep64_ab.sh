#!/usr/bin/env bash
# Run inside the installed 180 deepep_test deployment.
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
candidate=$(git -C "$repo" rev-parse --verify '55e37499ffab29ee912ce8687af42f76336f27f7^{commit}')
baseline=$(git -C "$repo" rev-parse --verify '25aacae86bba3b6d25b891f071eb57b9ee682b0c^{commit}')
batch_sizes=(8 16 32 64 128 256 512 1024)
if [[ ! -x /opt/deepgemm-ep64/bin/python3 || ! -f /opt/deepgemm-ep64/etc/worker-env.sh ]]; then
    echo 'Run inside deepep_test with the installed EP64 deployment.' >&2
    exit 1
fi

output=$(mktemp -d "$PWD/megamoe_pr9_ab_$(date +%m%d%H%M)_XXXXXXXX")
printf 'PR9 A/B results: %s\n' "$output"

run_variant() {
    local variant=$1 revision=$2 checkout=$output/$1-source
    git clone --quiet --shared --no-checkout "$repo" "$checkout"
    git -C "$checkout" checkout --quiet --detach "$revision"
    printf 'PR9 %s: %s\n' "$variant" "$revision"
    # The shared cwd lets the existing launcher allocate distinct remote run names.
    bash "$checkout/scripts/launch_megamoe_ep64.sh" --timer 0 --LL 1 --routing balanced \
        --bs "${batch_sizes[@]}" 2>&1 | tee "$output/$variant.log"
}

run_variant before "$baseline"
run_variant after "$candidate"

/usr/bin/python3 - "$output" "$baseline" "$candidate" "${batch_sizes[@]}" <<'PY'
import csv
import json
import math
import re
import sys
from pathlib import Path

output = Path(sys.argv[1])
baseline, candidate = sys.argv[2:4]
batch_sizes = list(map(int, sys.argv[4:]))
metrics = ("p50", "p95", "p99")
paths = {bs: {256: "v0", 512: "v5", 1024: "v5"}.get(bs, "mte") for bs in batch_sizes}
before_wire = dict.fromkeys(batch_sizes, "bf16")
after_wire = {bs: "mxfp8" if path == "mte" else "bf16" for bs, path in paths.items()}
receipt = re.compile(r"PR9 check BS=(\d+) rank=(\d+) activation=(\w+) Combine=(\w+) wire=(\w+)")


def audit(variant, revision, expected_activation, expected_wire):
    logs = (output / f"{variant}.log").read_text(errors="replace")
    prefix = str(Path.cwd() / "megamoe_ep64_timer0_")
    runs = [Path(line) for line in logs.splitlines() if line.startswith(prefix)]
    if len(runs) != 1:
        raise SystemExit(f"{variant}: expected one result directory, found {len(runs)}")
    run, = runs
    (output / f"{variant}.path").write_text(str(run) + "\n")
    config = json.loads((run / "config.json").read_text())
    code = json.loads((run / "code_sync.json").read_text())
    if code["commit"] != revision:
        raise SystemExit(f"{variant}: unexpected source commit")
    if (config["timer"], config["combine_policy"], config["low_latency"], config["routing"],
            config["num_tokens"], config["clock_align"], config["num_processes"], len(config["hosts"])) != (
            0, "auto", 1, "balanced", batch_sizes, 1, 8, 8):
        raise SystemExit(f"{variant}: unexpected EP64 benchmark settings")

    ranks = set()
    for node in range(8):
        log = run / f"node{node:02d}.log"
        for bs, rank, activation, transport, wire in receipt.findall(log.read_text(errors="replace")):
            key = (int(bs), int(rank))
            expected = (expected_activation, paths.get(key[0]), expected_wire.get(key[0]))
            if key in ranks or key[1] // 8 != node or (activation, transport, wire) != expected:
                raise SystemExit(f"{variant}: unexpected format or rank receipt {key} in {log}")
            ranks.add(key)
    if ranks != {(bs, rank) for bs in batch_sizes for rank in range(64)}:
        raise SystemExit(f"{variant}: missing BS/rank validation receipts")

    timings = {}
    with (run / "rank_max_percentiles.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            bs = int(row["tokens_per_rank"])
            values = [float(row[f"{metric}_us"]) for metric in metrics]
            if (bs in timings or (int(row["ranks"]), int(row["iterations"])) != (64, 30)
                    or any(not math.isfinite(value) or value <= 0 for value in values)):
                raise SystemExit(f"{variant}: invalid EP64 measurements for BS {bs}")
            timings[bs] = values
    if timings.keys() != set(batch_sizes):
        raise SystemExit(f"{variant}: missing BS data")
    settings = {key: value for key, value in config.items() if key not in ("repo", "run_dir")}
    return settings, timings


before_settings, before = audit("before", baseline, "a8w4", before_wire)
after_settings, after = audit("after", candidate, "a4w4", after_wire)
if before_settings != after_settings:
    raise SystemExit("PR9 A/B used different EP64 settings")

table = output / "pr9_ab_comparison.csv"
with table.open("x", newline="") as stream:
    writer = csv.writer(stream)
    columns = [f"{metric}_{suffix}" for metric in metrics
               for suffix in ("before_us", "after_us", "gain_pct")]
    writer.writerow(["tokens_per_rank", "combine", "before_wire", "after_wire", "ranks", "iterations", *columns])
    print("Before: A8W4 | After: A4W4 | Both use PR7 automatic Combine selection")
    print("BS/rank  Combine    Wire before -> after    P50 before -> after (%)        "
          "P95 before -> after (%)        P99 before -> after (%)")
    for bs in batch_sizes:
        row, cells = [], []
        for old, new in zip(before[bs], after[bs]):
            gain = 100 * (1 - new / old)
            row.extend([f"{old:.6f}", f"{new:.6f}", f"{gain:.3f}"])
            cells.append(f"{old:8.3f} -> {new:8.3f} ({gain:+6.2f}%)")
        writer.writerow([bs, paths[bs], before_wire[bs], after_wire[bs], 64, 30, *row])
        print(f"{bs:7d}  {paths[bs]:7s}  {before_wire[bs]:>7s} -> {after_wire[bs]:7s}  " + "   ".join(cells))
print(f"Latency gain (positive = faster, durations in us): {table}")
PY
