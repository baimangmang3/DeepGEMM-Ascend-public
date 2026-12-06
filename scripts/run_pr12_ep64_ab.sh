#!/usr/bin/env bash
# Run inside the installed 180 deepep_test deployment.
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
candidate=$(git -C "$repo" rev-parse --verify 'a9346f8d9e89b5ea4325644c9fe0ae4e3c549304^{commit}')
baseline=$(git -C "$repo" rev-parse --verify "$candidate^")
batch_sizes=(8 16 32 64 128 256 512 1024)
if [[ ! -x /opt/deepgemm-ep64/bin/python3 || ! -f /opt/deepgemm-ep64/etc/worker-env.sh ]]; then
    echo 'Run inside deepep_test with the installed EP64 deployment.' >&2
    exit 1
fi

output=$(mktemp -d "$PWD/megamoe_pr12_ab_$(date +%m%d%H%M)_XXXXXXXX")
printf 'PR12 A/B results: %s\n' "$output"

run_variant() {
    local variant=$1 revision=$2 checkout=$output/$1-source
    git clone --quiet --shared --no-checkout "$repo" "$checkout"
    git -C "$checkout" checkout --quiet --detach "$revision"
    printf 'PR12 %s: %s\n' "$variant" "$revision"
    # Use the same results cwd so the existing allocator produces distinct worker run names.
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
receipt = re.compile(r"PR12 check BS=(\d+) rank=(\d+) Combine=([\w-]+) output_sha256=([0-9a-f]{64})")


def audit(variant, revision):
    log = (output / f"{variant}.log").read_text(errors="replace")
    prefix = str(Path.cwd() / "megamoe_ep64_timer0_")
    runs = [Path(line) for line in log.splitlines() if line.startswith(prefix)]
    if len(runs) != 1:
        raise SystemExit(f"{variant}: expected one result directory, found {len(runs)}")
    run, = runs
    (output / f"{variant}.path").write_text(str(run) + "\n")
    config = json.loads((run / "config.json").read_text())
    code = json.loads((run / "code_sync.json").read_text())
    if code["commit"] != revision:
        raise SystemExit(f"{variant}: launched a different commit")
    if (config["timer"], config["combine_policy"], config["low_latency"], config["routing"],
            config["num_tokens"], config["clock_align"], config["num_processes"], len(config["hosts"])) != (
            0, "auto", 1, "balanced", batch_sizes, 1, 8, 8):
        raise SystemExit(f"{variant}: unexpected EP64 benchmark setup")

    expected_paths = {256: "v0" if variant == "before" else "v5-m128", 512: "v5", 1024: "v5"}
    paths, hashes = {}, {}
    for node in range(8):
        log_path = run / f"node{node:02d}.log"
        for bs, rank, backend, digest in receipt.findall(log_path.read_text(errors="replace")):
            key = (int(bs), int(rank))
            if key in hashes or backend != expected_paths.get(key[0], "mte") or key[1] // 8 != node:
                raise SystemExit(f"{variant}: unexpected output receipt for {key}, Combine={backend}, in {log_path}")
            hashes[key] = digest
            paths[key[0]] = backend
    if hashes.keys() != {(bs, rank) for bs in batch_sizes for rank in range(64)}:
        raise SystemExit(f"{variant}: missing rank output receipts in {run}")

    scores = {}
    with (run / "rank_max_percentiles.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            bs = int(row["tokens_per_rank"])
            values = [float(row[f"{metric}_us"]) for metric in metrics]
            if (bs in scores or (int(row["ranks"]), int(row["iterations"])) != (64, 30)
                    or any(not math.isfinite(value) or value <= 0 for value in values)):
                raise SystemExit(f"{variant}: invalid EP64 performance samples at BS {bs}")
            scores[bs] = values
    if scores.keys() != paths.keys():
        raise SystemExit(f"{variant}: performance samples do not cover every BS")

    settings = {key: value for key, value in config.items() if key not in ("repo", "run_dir")}
    return settings, paths, hashes, scores


before_settings, before_paths, before_hashes, before = audit("before", baseline)
after_settings, after_paths, after_hashes, after = audit("after", candidate)
if before_settings != after_settings:
    raise SystemExit("PR12 A/B used different EP64 settings")
if before_hashes != after_hashes:
    differences = [key for key, digest in before_hashes.items() if after_hashes[key] != digest]
    raise SystemExit(f"PR12 output differs on {len(differences)} BS/rank pairs; first pairs: {differences[:8]}")

table = output / "pr12_ab_comparison.csv"
with table.open("x", newline="") as stream:
    writer = csv.writer(stream)
    columns = [f"{metric}_{suffix}" for metric in metrics
               for suffix in ("before_us", "after_us", "gain_pct")]
    writer.writerow(["tokens_per_rank", "combine_before", "combine_after", "bitwise_equal_ranks", *columns])
    print("PR12 EP64 balanced | before = develop/main | after = develop/main + PR12")
    print("BS/rank  Combine before -> after  Equal    P50 before -> after (%)         P95 before -> after (%)         P99 before -> after (%)")
    for bs in batch_sizes:
        row, cells = [], []
        for old, new in zip(before[bs], after[bs]):
            gain = 100 * (1 - new / old)
            row.extend([f"{old:.6f}", f"{new:.6f}", f"{gain:.3f}"])
            cells.append(f"{old:8.3f} -> {new:8.3f} ({gain:+6.2f}%)")
        writer.writerow([bs, before_paths[bs], after_paths[bs], 64, *row])
        path_change = f"{before_paths[bs]} -> {after_paths[bs]}"
        print(f"{bs:7d}  {path_change:23s}  64/64  " + "   ".join(cells))
print(f"Latency gain (positive = faster, durations in us): {table}")
PY
