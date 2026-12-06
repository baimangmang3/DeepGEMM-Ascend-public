#!/usr/bin/env bash
# Run inside the deployed deepep_test container, from the desired results directory.
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
candidate=$(git -C "$repo" rev-parse --verify 'b3dd758ab397f5cbcd1ca8615a9647022039a645^{commit}')
baseline=$(git -C "$repo" rev-parse --verify "$candidate^")
batch_sizes=(8 16 32 33 64 128 256 512 1024)
args=(--timer 0 --LL 1 --routing balanced --bs "${batch_sizes[@]}")

if [[ ! -x /opt/deepgemm-ep64/bin/python3 || ! -f /opt/deepgemm-ep64/etc/worker-env.sh ]]; then
    echo 'Run inside deepep_test with the installed EP64 deployment.' >&2
    exit 1
fi

output=$(mktemp -d "$PWD/megamoe_pr3_ab_$(date +%m%d%H%M)_XXXXXXXX")
printf 'PR3 A/B results: %s\n' "$output"

run_variant() {
    local variant=$1 revision=$2 directory checkout
    directory=$output/$variant
    checkout=$directory/source
    mkdir "$directory"
    git clone --quiet --shared --no-checkout "$repo" "$checkout"
    git -C "$checkout" checkout --quiet --detach "$revision"
    printf 'PR3 %s: %s\n' "$variant" "$revision"
    (
        cd "$directory"
        bash "$checkout/scripts/launch_megamoe_ep64.sh" "${args[@]}"
    ) 2>&1 | tee "$directory/launcher.log"
}

run_variant before "$baseline"
run_variant after "$candidate"

/usr/bin/python3 - "$output" "$baseline" "$candidate" "${batch_sizes[@]}" <<'PY'
import csv
import json
import math
import sys
from pathlib import Path

root = Path(sys.argv[1])
baseline, candidate = sys.argv[2:4]
batch_sizes = list(map(int, sys.argv[4:]))
metrics = ("p50", "p95", "p99")


def read_run(variant, revision):
    reports = list((root / variant).glob("megamoe_ep64_timer0*/rank_max_percentiles.csv"))
    if len(reports) != 1:
        raise SystemExit(f"{variant}: expected one rank_max_percentiles.csv, found {len(reports)}")
    report, = reports
    config = json.loads((report.parent / "config.json").read_text())
    receipt = json.loads((report.parent / "code_sync.json").read_text())
    if receipt["commit"] != revision:
        raise SystemExit(f"{variant}: benchmark did not load {revision}")
    if (config["timer"], config["low_latency"], config["routing"], config["num_tokens"]) != (
        0, 1, "balanced", batch_sizes
    ):
        raise SystemExit(f"{variant}: unexpected benchmark configuration")

    rows = {}
    with report.open(newline="") as stream:
        for row in csv.DictReader(stream):
            bs = int(row["tokens_per_rank"])
            values = [float(row[f"{metric}_us"]) for metric in metrics]
            if (bs in rows or int(row["ranks"]) != 64 or int(row["iterations"]) != 30
                    or any(not math.isfinite(value) or value <= 0 for value in values)):
                raise SystemExit(f"{variant}: invalid EP64 measurement at BS {bs}")
            rows[bs] = values
    if set(rows) != set(batch_sizes):
        raise SystemExit(f"{variant}: measured batch sizes differ from the requested matrix")
    settings = {key: value for key, value in config.items() if key not in ("repo", "run_dir")}
    return settings, rows


before_config, before = read_run("before", baseline)
after_config, after = read_run("after", candidate)
if before_config != after_config:
    raise SystemExit("The two runs used different benchmark settings")

output = root / "pr3_ab_comparison.csv"
with output.open("x", newline="") as stream:
    writer = csv.writer(stream)
    columns = [f"{metric}_{suffix}" for metric in metrics
               for suffix in ("before_us", "after_us", "reduction_pct")]
    writer.writerow(["tokens_per_rank", *columns])
    print("BS/rank   P50 before -> after (reduction)    P95 before -> after (reduction)    P99 before -> after (reduction)")
    for bs in batch_sizes:
        values, cells = [], []
        for old, new in zip(before[bs], after[bs]):
            reduction = 100 * (1 - new / old)
            values.extend((f"{old:.6f}", f"{new:.6f}", f"{reduction:.3f}"))
            cells.append(f"{old:8.3f} -> {new:8.3f} ({reduction:+6.2f}%)")
        writer.writerow([bs, *values])
        print(f"{bs:7d}   " + "   ".join(cells))
print(f"Latency reduction (positive = faster, durations in us): {output}")
PY
