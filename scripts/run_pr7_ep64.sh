#!/usr/bin/env bash
# Run inside the installed 180 deepep_test deployment.
set -euo pipefail

scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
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
printf 'PR7 results: %s\n' "$output"
cd "$output"
bash "$scripts/launch_megamoe_ep64.sh" --timer "$timer" --LL 1 --routing balanced --bs "${batch_sizes[@]}"

/usr/bin/python3 - "$timer" <<'PY'
import json
import re
import sys
from pathlib import Path

run, = Path.cwd().glob(f"megamoe_ep64_timer{sys.argv[1]}_*")
expected = {32: "mte", 64: "mte", 128: "v0", 256: "v0", 512: "v5", 1024: "v5"}
checked = {bs: backend for bs, backend in expected.items() if backend != "mte"}
for node in range(8):
    log = run / f"node{node:02d}.log"
    contents = log.read_text(errors="replace")
    policies = [(int(bs), backend) for bs, backend in
                re.findall(r"tokens= *(\d+)[^\r\n]*?\| Combine=(mte|v0|v5) \|", contents)]
    passes = [(int(bs), backend) for bs, backend in
              re.findall(r"BS=(\d+) Combine=(v0|v5): PASS Base MTE vs URMA \(64/64 ranks,", contents)]
    if policies != list(expected.items()) or passes != list(checked.items()):
        raise SystemExit(f"Unexpected Combine policies or missing 64-rank validation in {log}")

report = {
    "commit": json.loads((run / "code_sync.json").read_text())["commit"],
    "cases": {bs: {"combine": backend, "mte_reference_passed": True if bs in checked else None}
              for bs, backend in expected.items()},
}
(run / "pr7_verification.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
PY
