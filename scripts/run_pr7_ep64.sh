#!/usr/bin/env bash
# Run inside the installed 180 deepep_test deployment.
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
batch_sizes=(32 64 128 256 512 1024)
timer=0
if (( $# )); then
    if [[ $# != 2 || $1 != --timer || ( $2 != 0 && $2 != 1 ) ]]; then
        echo 'Usage: bash scripts/run_pr7_ep64.sh [--timer 0|1]' >&2
        exit 2
    fi
    timer=$2
fi
if [[ ! -x /opt/deepgemm-ep64/bin/python3 || ! -f /opt/deepgemm-ep64/etc/worker-env.sh ]]; then
    echo 'Run inside deepep_test with the installed EP64 deployment.' >&2
    exit 1
fi

output=$(mktemp -d "$PWD/megamoe_pr7_$(date +%m%d%H%M)_XXXXXXXX")
revision=$(git -C "$repo" rev-parse HEAD)
policies=(auto)
if [[ $timer == 0 ]]; then
    policies+=(auto-mte128 mte)
fi
printf 'PR7 results: %s\n' "$output"
mkdir "$output/source"
for policy in "${policies[@]}"; do
    checkout=$output/source/$policy
    git clone --quiet --shared --no-checkout "$repo" "$checkout"
    git -C "$checkout" checkout --quiet --detach "$revision"
    if [[ $policy != auto ]]; then
        printf '%s\n' "$policy" >"$checkout/tests/ep64-combine-policy.default"
        git -C "$checkout" -c user.name='EP64 test' -c user.email='ep64-test@localhost' -c commit.gpgsign=false \
            commit -qm "Set the PR7 benchmark Combine policy to $policy" -- tests/ep64-combine-policy.default
    fi
    git -C "$checkout" rev-parse HEAD >"$output/$policy.commit"
    printf 'Running PR7 policy %s\n' "$policy"
    # Use the same results cwd so the existing launcher also allocates distinct remote run names.
    bash "$checkout/scripts/launch_megamoe_ep64.sh" --timer "$timer" --LL 1 --routing balanced \
        --bs "${batch_sizes[@]}" 2>&1 | tee "$output/$policy.log"
done

/usr/bin/python3 - "$output" "$timer" "${policies[@]}" <<'PY'
import csv
import json
import math
import re
import sys
from pathlib import Path

output, timer = Path(sys.argv[1]), int(sys.argv[2])
modes = sys.argv[3:]
automatic = {32: "mte", 64: "mte", 128: "v0", 256: "v0", 512: "v5", 1024: "v5"}
expected = {
    "auto": automatic,
    "auto-mte128": automatic | {128: "mte"},
    "mte": dict.fromkeys(automatic, "mte"),
}
metrics = ("p50", "p95", "p99")


def audit(mode):
    # The launcher prints its absolute result directory before packaging.
    logs = (output / f"{mode}.log").read_text(errors="replace")
    prefix = str(Path.cwd() / f"megamoe_ep64_timer{timer}_")
    runs = [Path(line) for line in logs.splitlines() if line.startswith(prefix)]
    if len(runs) != 1:
        raise SystemExit(f"{mode}: expected one launcher result directory, found {len(runs)}")
    run, = runs
    config = json.loads((run / "config.json").read_text())
    commit = json.loads((run / "code_sync.json").read_text())["commit"]
    if commit != (output / f"{mode}.commit").read_text().strip():
        raise SystemExit(f"{mode}: launched the wrong source snapshot")
    if (config["combine_policy"], config["timer"], config["routing"], config["low_latency"],
            config["num_tokens"], config["num_processes"], len(config["hosts"])) != (
            mode, timer, "balanced", 1, list(automatic), 8, 8):
        raise SystemExit(f"{mode}: unexpected EP64 run settings in {run}")

    wanted = list(expected[mode].items())
    checks = [(bs, backend) for bs, backend in wanted if backend != "mte"]
    for node in range(8):
        log = run / f"node{node:02d}.log"
        contents = log.read_text(errors="replace")
        paths = [(int(bs), backend) for bs, backend in
                 re.findall(r"tokens= *(\d+)[^\r\n]*?\| Combine=(mte|v0|v5) \|", contents)]
        passes = [(int(bs), backend) for bs, backend in
                  re.findall(r"BS=(\d+) Combine=(v0|v5): PASS Base MTE vs URMA \(64/64 ranks,", contents)]
        if paths != wanted or passes != checks:
            raise SystemExit(f"{mode}: unexpected paths or missing 64-rank validation in {log}")

    samples = {}
    if timer == 0:
        with (run / "rank_max_percentiles.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                bs = int(row["tokens_per_rank"])
                values = {metric: float(row[f"{metric}_us"]) for metric in metrics}
                if (bs in samples or (int(row["ranks"]), int(row["iterations"])) != (64, 30)
                        or any(not math.isfinite(value) or value <= 0 for value in values.values())):
                    raise SystemExit(f"{mode}: invalid EP64 sample at BS {bs}")
                samples[bs] = values
        if samples.keys() != automatic.keys():
            raise SystemExit(f"{mode}: performance CSV does not cover the requested BS matrix")

    report = {
        "commit": commit,
        "combine_policy": mode,
        "clock_align": config["clock_align"],
        "clock_align_lead_us": config["clock_align_lead_us"],
        "cases": {bs: {"combine": backend, "mte_reference_passed": True if (bs, backend) in checks else None,
                       **samples.get(bs, {})} for bs, backend in paths},
    }
    (run / "pr7_verification.json").write_text(json.dumps(report, indent=2) + "\n")
    (output / f"{mode}.path").write_text(str(run) + "\n")
    settings = {key: value for key, value in config.items() if key not in ("repo", "run_dir", "combine_policy")}
    return settings, report


runs = {mode: audit(mode) for mode in modes}
settings, auto = runs["auto"]
if timer == 1:
    print(json.dumps(auto, indent=2))
    sys.exit()
if any(config != settings for config, _ in runs.values()):
    raise SystemExit("PR7 policies ran with different EP64 settings")

table = output / "pr7_ab_comparison.csv"
with table.open("x", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["tokens_per_rank", "policy", "combine", *(f"{metric}_us" for metric in metrics),
                     *(f"{metric}_gain_vs_mte_pct" for metric in metrics),
                     *(f"{metric}_gain_vs_auto_pct" for metric in metrics)])
    print("BS/rank  Policy       Combine    P50(us)    P95(us)    P99(us)   "
          "P50/P95/P99 gain vs MTE (%)    P50/P95/P99 gain vs auto (%)")
    for bs in automatic:
        mte = runs["mte"][1]["cases"][bs]
        compare = auto["cases"][bs]
        for mode in modes:
            case = runs[mode][1]["cases"][bs]
            values = [case[metric] for metric in metrics]
            vs_mte = [100 * (1 - case[metric] / mte[metric]) for metric in metrics]
            vs_auto = [100 * (1 - case[metric] / compare[metric]) for metric in metrics]
            writer.writerow([bs, mode, case["combine"], *(f"{x:.6f}" for x in values),
                             *(f"{x:.3f}" for x in vs_mte + vs_auto)])
            timings = "  ".join(f"{value:9.3f}" for value in values)
            gains = "    ".join("/".join(f"{value:+6.2f}" for value in group) for group in (vs_mte, vs_auto))
            print(f"{bs:7d}  {mode:11s}  {case['combine']:7s}  {timings}    {gains}")
print(f"Latency gain (positive = faster): {table}")
PY
