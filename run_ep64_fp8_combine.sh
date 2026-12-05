#!/usr/bin/env bash
# From node0: [SKIP_BUILD=1] [ENABLE_TIMER=1] bash run_ep64_fp8_combine.sh --quant-ab
set -eo pipefail

hosts=(141.61.54.180 141.61.54.176 141.61.54.172 141.61.54.168
       141.61.54.220 141.61.54.216 141.61.54.212 141.61.54.208)
self=$(realpath "$0")
repo=${REPO_DIR:-$(git -C "$(dirname "$self")" rev-parse --show-toplevel)}
python=${PY_BIN:-/usr/local/python3.12.13/bin/python}
cann=${CANN_ENV:-/usr/local/Ascend/cann-9.3.0.P257/set_env.sh}
runtime=${WORKER_RUNTIME:-container}
container=${CONTAINER_NAME:-deepep_test}
timer=${ENABLE_TIMER:-0}
skip=${SKIP_BUILD:-0}
port=${BASE_PORT:-29600}
read -ra batches <<< "${BS_LIST:-256 1024}"

on_node() {
    local node=$1 inner cmd
    shift
    printf -v inner '%q ' env "REPO_DIR=$repo" "PY_BIN=$python" "CANN_ENV=$cann" \
        "BS_LIST=${batches[*]}" "ENABLE_TIMER=$timer" "SKIP_BUILD=$skip" "BASE_PORT=$port" \
        "ROUTING=${ROUTING:-balanced}" "PROFILE_SYNC=${PROFILE_SYNC:-0}" bash "$self" "$@"
    if [[ $runtime == host ]]; then printf -v cmd 'bash -lc %q' "$inner"
    else printf -v cmd 'docker exec %q bash -lc %q' "$container" "$inner"; fi
    ssh -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=no "${hosts[node]}" "$cmd"
}

environment() {
    source "$cann"
    cd "$repo"
    export PATH="$(dirname "$python"):$PATH" PYTHONPATH="$repo:$repo/tests:$repo/scripts${PYTHONPATH:+:$PYTHONPATH}"
    export http_proxy=http://141.1.171.5:55667 https_proxy=http://141.1.171.5:55667
    local peers
    peers=$(IFS=,; echo "${hosts[*]}")
    export no_proxy="localhost,127.0.0.1,::1,$peers${no_proxy:+,$no_proxy}" NO_PROXY="localhost,127.0.0.1,::1,$peers${NO_PROXY:+,$NO_PROXY}"
    export DG_JIT_CACHE_DIR=/tmp/dg_jit_cache_ep64
}

prepare() {
    environment
    mkdir -p "$repo/ep64_logs"
    exec 9>"$repo/ep64_logs/.build.lock"
    if [[ $skip == 0 ]]; then flock -x 9; else flock -s 9; fi
    if [[ $skip == 0 ]]; then
        local dep toolchain
        for dep in third-party/deep-jit third-party/magic_enum; do
            [[ -d $dep/include ]] || git submodule update --init -- "$dep"
        done
        toolchain="${ASCEND_HOME_PATH}/tools/hcc/bin/$(uname -m)-target-linux-gnu"
        if [[ -z ${CXX:-} && -x $toolchain-g++ ]] && ! c++ -std=c++20 -E -x c++ - >/dev/null 2>&1 <<< '#include <format>'; then
            export CXX="$toolchain-g++" CC="${CC:-$toolchain-gcc}"
            if [[ -f /usr/include/elfutils/libdwfl.h ]]; then export CPATH="${CPATH:+$CPATH:}/usr/include"; fi
        fi
        DG_SKIP_BUILD=0 DG_USE_LOCAL_VERSION=0 "$python" setup.py build_ext --inplace --force
    fi
    local ext
    ext=$("$python" -c 'from pathlib import Path; import deep_gemm; p=Path(deep_gemm._C.__file__).resolve(); assert p.parent==Path.cwd()/"deep_gemm",p; print(p)')
    if ! LC_ALL=C grep -aFqs DG_LL_COMBINE_STAGED_QUANT "$ext" || LC_ALL=C grep -aFqs DG_LL_COMBINE_SEND_REPLAY "$ext"; then
        echo "Use SKIP_BUILD=0 to build PR #1's native extension in $repo" >&2
        return 1
    fi
}

worker() {
    local node=$1 phase=$2 run=$3 step=0 shim=/tmp/dg_stdlib_shim tmp
    environment
    if [[ -f /usr/include/c++/12/bits/stl_pair.h ]]; then
        mkdir -p "$shim/bits"
        tmp=$(mktemp "$shim/bits/.stl_pair.XXXXXXXX")
        sed 's/pair\& operator=(const pair\&) = delete;/\/\/ patched for bisheng c++20/' /usr/include/c++/12/bits/stl_pair.h > "$tmp"
        chmod 644 "$tmp" && mv -f "$tmp" "$shim/bits/stl_pair.h"
        export CPLUS_INCLUDE_PATH="$shim${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
    fi
    [[ $phase == grouped ]] || step=1
    export MASTER_ADDR="${hosts[0]}" MASTER_PORT="$((port+step))" WORLD_SIZE=8 RANK="$node"
    export DG_HCCL_LAYER=hybrid HCCL_OP_EXPANSION_MODE=AIV HCCL_CONNECT_TIMEOUT=1200 EP_DISABLE_BARRIER_PROFILING=0
    export DG_MEGA_MOE_LL_COMBINE=mxfp8 DG_LL_FP8_COMBINE=1 DG_LL_COMBINE_OPTIMIZED_SEND=1 DG_LL_COMBINE_GROUPED_QUANT=1
    export DG_LL_COMBINE_STAGED_QUANT="$step" DG_LL_COMBINE_PROFILE_SYNC="${PROFILE_SYNC:-0}"
    local dir pid
    printf -v dir '%s/%s/node%02d' "$run" "$phase" "$node"
    mkdir -p "$dir"
    setsid timeout -k 20s 3600 "$python" -u "$run/worker.py" "$dir" "$timer" "${ROUTING:-balanced}" "${batches[@]}" &
    pid=$!
    echo "$pid" > "$dir/worker.pid"
    trap 'kill -TERM -- "-$pid" 2>/dev/null || true' HUP INT TERM
    if [[ -e $run/STOP ]]; then kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true; fi
    local rc=0
    wait "$pid" || rc=$?
    rm -f "$dir/worker.pid"
    return "$rc"
}

write_driver() {
    cat > "$1/worker.py" <<'PY'
import os
import sys
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
import deep_gemm
from test_mega_moe import MegaMoECase, benchmark, init_dist, sync_before_forward
from deep_gemm.mega.timer import allocate_timer, export_trace


def check_pair(case):
    # In PR #1's H5120/shared1 layout, combine_input ends at shared_l2_acts.data.
    # Each BF16 slot row is 10240 bytes, a multiple of the 512-byte GM alignment.
    buf = case.buffer
    cap, h, k = buf.num_max_tokens_per_rank, buf.hidden, buf.num_topk
    row_bytes = 2 * h
    end = buf.shared_l2_acts.data_ptr() - buf.buffer.data_ptr()
    start = end - (k + 1) * cap * row_bytes
    assert h == 5120 and buf.num_shared_experts == 1 and 0 <= start < end <= buf.buffer.numel() and start % 512 == 0
    rows = buf.buffer.narrow(0, start, k * cap * row_bytes).view(torch.uint8).reshape(k, cap, row_bytes)
    valid = case.topk_idx.cpu() >= 0
    snapshots = []
    for flag, poison in [('0', 0x55), ('1', 0xaa)]:
        torch.npu.synchronize()
        dist.barrier(buf.group)
        rows.fill_(poison)
        y = torch.full_like(case.y, float('nan'))
        torch.npu.synchronize()
        dist.barrier(buf.group)
        with patch.dict(os.environ, DG_LL_COMBINE_STAGED_QUANT=flag):
            case.run_fused(out=y, low_latency=True)
        torch.npu.synchronize()
        dist.barrier(buf.group)
        wire = rows.cpu()[:, :y.size(0), :h+h//32].transpose(0, 1)[valid]
        snapshots.append((wire, y.cpu()))
    (a, x), (b, y) = snapshots
    counts = torch.tensor([(a[:, :h] != b[:, :h]).sum().item(), (a[:, h:] != b[:, h:]).sum().item(),
                           (x.view(torch.int16) != y.view(torch.int16)).sum().item(),
                           (~x.isfinite()).sum().item(), (~y.isfinite()).sum().item()], dtype=torch.int64, device=case.y.device)
    dist.all_reduce(counts, group=buf.group)
    if counts.any().item():
        raise RuntimeError(f'BS{y.size(0)} grouped/staged global mismatch [data, scales, output, grouped_nonfinite, staged_nonfinite]={counts.tolist()}')
    if buf.group.rank() == 0:
        print(f'BS{y.size(0)} grouped/staged data, scales and final output match on all 64 ranks', flush=True)


def test(local_rank, directory, timed, routing, batches):
    rank, world, group = init_dist(local_rank, 8)
    assert world == 64
    cap = max(batches)
    base = deep_gemm.SymmBuffer(group, 384, cap, 6, 5120, 2304, num_shared_experts=1)
    case = MegaMoECase(group, 5120, 2304, 384, 6, cap, 1, activation_clamp=10, with_baseline=False, base=base, routing=routing)
    timer = allocate_timer(base.buffer.device) if timed else None
    grouped = os.environ['DG_LL_COMBINE_STAGED_QUANT'] == '0'
    try:
        for idx, bs in enumerate(batches, 1):
            case.buffer.destroy()
            case.buffer = deep_gemm.SymmBuffer(group, 384, bs, 6, 5120, 2304, num_shared_experts=1, base=base)
            case.create_inputs(bs)
            if local_rank == 0:
                deep_gemm._C.set_dry_run(True)
                try:
                    for flag in (('0', '1') if grouped else ('1',)):
                        with patch.dict(os.environ, DG_LL_COMBINE_STAGED_QUANT=flag):
                            case.run_fused(low_latency=True)
                    if timed:
                        case.run_fused(low_latency=True, timer=timer)
                finally:
                    deep_gemm._C.set_dry_run(False)
            dist.barrier(group)
            if grouped:
                check_pair(case)
            path = directory / f'case{idx:03d}_bs{bs}_shared1'
            path.mkdir(exist_ok=True)
            stats = benchmark(case, skip_baseline_timing=True, low_latency=True, sample_csv=path/f'rank{rank:04d}_msprof.csv')
            if local_rank == 0:
                print(f'BS{bs} {stats}', flush=True)
            if timed:
                sync_before_forward(group)
                for _ in range(10):
                    case.run_fused(low_latency=True, timer=timer)
                timer.zero_()
                sync_before_forward(group)
                case.run_fused(low_latency=True, timer=timer)
                export_trace(timer.cpu().numpy(), path, rank=rank)
            torch.npu.synchronize()
            dist.barrier(group)
    finally:
        case.destroy()
        base.destroy()
        dist.destroy_process_group()


if __name__ == '__main__':
    directory, timed, routing, *batches = sys.argv[1:]
    torch.multiprocessing.spawn(test, args=(Path(directory), int(timed), routing, list(map(int, batches))), nprocs=8)
PY
}

report() {
    environment
    "$python" - "$@" <<'PY'
import csv
import sys
from pathlib import Path
from statistics import median, quantiles
from types import SimpleNamespace
from run_megamoe_ep64 import verify

run, timed, *sizes = sys.argv[1:]
run, batches = Path(run), list(map(int, sizes))
results = {}
tails = {}
def percentiles(values):
    values = list(values)
    return [median(values), quantiles(values, n=100, method='inclusive')[94] if len(values) > 1 else values[0]]

for mode in ('grouped', 'staged'):
    path = run / mode
    args = SimpleNamespace(hosts=range(8), num_processes=8, num_tokens=batches, timer=False)
    verify(args, path)
    with (path/'rank_max_percentiles.csv').open() as f:
        for row in csv.DictReader(f):
            results[mode, int(row['tokens_per_rank'])] = list(map(float, (row['p50_us'], row['p95_us'])))
    if int(timed):
        args.timer = True
        verify(args, path)
        for idx, bs in enumerate(batches, 1):
            total = {}
            tail = {}
            for p in path.glob(f'node*/case{idx:03d}_bs{bs}_shared1/rank*_timer.csv'):
                blocks, last_other = [], {}
                with p.open() as f:
                    for row in csv.DictReader(f):
                        if row['lane'] != 'AIV1':
                            continue
                        key = int(row['rank']), int(row['core'])
                        start, end = int(row['start_cycle']), int(row['end_cycle'])
                        if row['family'] == 'AIV_COMBINE_BLOCK':
                            total[key] = total.get(key, 0) + end - start
                            blocks.append((key, int(row['local_index']), start, end))
                        elif row['family'] in ('AIV_DISPATCH_ISSUE', 'AIV_SWIGLU_ISSUE', 'AIV_SHARED_SWIGLU_ISSUE'):
                            last_other[key] = max(last_other.get(key, 0), end)
                for key, block, start, end in blocks:
                    if start >= last_other.get(key, 0):
                        tail[key, block] = (end - start) / 1000
            if not total:
                raise ValueError(f'BS{bs} has no AIV1 combine blocks in {mode}')
            results[mode, bs].extend(percentiles(t / 1000 for t in total.values()))
            tails[mode, bs] = tail
print('All times in us. Kernel percentiles use the slowest of 64 ranks per iteration (30 launches).')
print('BS    metric                         grouped      staged       delta')
for bs in batches:
    if int(timed):
        common = tails['grouped', bs].keys() & tails['staged', bs].keys()
        print(f'BS{bs} paired tail blocks: {len(common)}')
        if common:
            for mode in ('grouped', 'staged'):
                results[mode, bs].extend(percentiles(tails[mode, bs][key] for key in common))
    labels = ('kernel P50', 'kernel P95', 'AIV1 block sum/core P50', 'AIV1 block sum/core P95', 'AIV1 tail block P50', 'AIV1 tail block P95')
    for metric, old, new in zip(labels, results['grouped', bs], results['staged', bs]):
        print(f'{bs:4}  {metric:27} {old:9.2f}   {new:9.2f}   {new-old:+9.2f}')
PY
}

stop_local() {
    local dir=$1 script=$2 pid
    if read -r pid 2>/dev/null < "$dir/worker.pid" && [[ $pid =~ ^[1-9][0-9]*$ && -r /proc/$pid/cmdline ]] &&
        tr '\0' '\n' < "/proc/$pid/cmdline" | grep -Fxq -- "$script"; then
        kill -TERM -- "-$pid" 2>/dev/null || true
    fi
}

case ${1:---quant-ab} in
    --help|-h) echo "Usage: [SKIP_BUILD=1] [ENABLE_TIMER=1] [BS_LIST='256 1024'] bash $0 --quant-ab"; exit ;;
    --prepare) prepare; exit ;;
    --worker) worker "$2" "$3" "$4"; exit ;;
    --report) shift; report "$@"; exit ;;
    --stop) stop_local "$2" "$3"; exit ;;
    --quant-ab) ;;
    *) echo "Unknown argument $1; use --help" >&2; exit 2 ;;
esac
[[ $skip =~ ^[01]$ && $timer =~ ^[01]$ && $port =~ ^[1-9][0-9]{0,4}$ && $port -lt 65535 &&
   ( $runtime == container || $runtime == host ) && ${#batches[@]} -gt 0 ]] || { echo 'Invalid EP64 settings' >&2; exit 2; }
for bs in "${batches[@]}"; do [[ $bs =~ ^[1-9][0-9]{0,3}$ && $bs -le 4096 ]] || { echo "Invalid BS: $bs" >&2; exit 2; }; done
logs=${LOG_DIR:-$repo/ep64_logs}
mkdir -p "$logs"
ts=$(date +%Y%m%d_%H%M%S_%N)
run="$(cd "$logs" && pwd)/quant_$ts"
mkdir "$run"
echo "EP64 logs: $run"
write_driver "$run"
phase=
stop_workers() {
    local node dir
    if [[ -n $phase ]]; then
        touch "$run/STOP"
        for node in "${!hosts[@]}"; do
            printf -v dir '%s/%s/node%02d' "$run" "$phase" "$node"
            on_node "$node" --stop "$dir" "$run/worker.py" </dev/null >/dev/null 2>&1 &
        done
        wait || true
    fi
}
failure() {
    local rc=$?
    if (( rc )); then
        stop_workers
        { echo "EP64 failed (phase=${phase:-build/report}); logs: $run"
          find "$run" -name '*.log' -type f -exec grep -H -m2 -E 'RuntimeError:|ValueError:|AssertionError|fatal error:|HcclChannelAcquire.*failed|Use SKIP_BUILD|Error:' {} + | cut -c1-700 | head -40 || true
        } | tee "$run/quant-failure.txt"
        echo "Validation report: $run/quant-failure.txt"
    fi
}
trap failure EXIT
trap 'exit 130' INT TERM
on_node 0 --prepare 2>&1 | tee "$run/build_node0_$ts.log"
for phase in grouped staged; do
    mkdir "$run/$phase"
    echo "Running $phase MXFP8, BS=${batches[*]}, timer=$timer"
    pids=()
    for node in "${!hosts[@]}"; do
        log="$run/$phase/node${node}_$ts.log"
        if (( node == 0 )); then (set -o pipefail; on_node "$node" --worker "$node" "$phase" "$run" 2>&1 | tee "$log") &
        else on_node "$node" --worker "$node" "$phase" "$run" >"$log" 2>&1 & fi
        pids+=("$!")
    done
    while (( ${#pids[@]} )); do
        for index in "${!pids[@]}"; do
            if ! kill -0 "${pids[index]}" 2>/dev/null; then
                wait "${pids[index]}" || exit 1
                unset 'pids[index]'
            fi
        done
        if (( ${#pids[@]} )); then sleep 1; fi
    done
    if [[ $phase == grouped ]]; then sleep 5; fi
done
phase=
on_node 0 --report "$run" "$timer" "${batches[@]}" 2>&1 | tee "$run/summary_node0_$ts.log"
cp "$run/summary_node0_$ts.log" "$run/quant-ep64.txt"
echo "Report: $run/quant-ep64.txt"
