#!/usr/bin/env bash
# From node0: [SKIP_BUILD=1] [ENABLE_TIMER=1] bash run_ep64_fp8_combine.sh --pack-ab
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
        "COMBINE_POLICY=${COMBINE_POLICY:-auto}" "CLOCK_ALIGN=${CLOCK_ALIGN:-1}" "ROUTING=${ROUTING:-balanced}" bash "$self" "$@"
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
    if ! "$python" -c 'import deep_gemm; assert hasattr(deep_gemm._C.SymmBuffer, "_return_map")' || ! LC_ALL=C grep -aFqs 'DG_LL_COMBINE_PACK must be auto' "$ext" || LC_ALL=C grep -aFqs DG_LL_COMBINE_SEND_REPLAY "$ext"; then
        echo "Use SKIP_BUILD=0 to build the packed sender extension in $repo" >&2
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
    local staged=1 width=1
    case $phase in
        grouped) staged=0 ;;
        staged) step=1 ;;
        pack1|pack2|pack3) width=${phase#pack}; step=$((width-1)) ;;
        *) return 2 ;;
    esac
    export DG_LL_COMBINE_PACK="$width" PACK_AB=$([[ $phase == pack* ]] && echo 1 || echo 0)
    export MASTER_ADDR="${hosts[0]}" MASTER_PORT="$((port+step))" WORLD_SIZE=8 RANK="$node"
    export DG_HCCL_LAYER=hybrid HCCL_OP_EXPANSION_MODE=AIV HCCL_CONNECT_TIMEOUT=1200 EP_DISABLE_BARRIER_PROFILING=0
    export DG_MEGA_MOE_LL_COMBINE=mxfp8 DG_LL_FP8_COMBINE=1 DG_LL_COMBINE_OPTIMIZED_SEND=1 DG_LL_COMBINE_GROUPED_QUANT=1
    export DG_LL_COMBINE_STAGED_QUANT="$staged"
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
from deep_gemm.mega.clock_align import ClockAlign
from deep_gemm.mega.pod_union_policy import select_pod_union_flash_policy


def check_pair(case, urma_rows, ranks_per_host):
    # Match WQEs on the sender to routes selected at all source ranks. EP8 local CTP
    # uses one endpoint per rank; the EP64 launch uses one host ID per eight ranks.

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
    group, rank, world = buf.group, buf.group.rank(), buf.group.size()
    owner = case.topk_idx.cpu()[valid] // (buf.num_experts // world)
    remote = owner[owner // ranks_per_host != rank // ranks_per_host]
    expected = torch.bincount(remote, minlength=world).to(case.y.device)
    dist.all_reduce(expected, group=group)
    expected = expected[rank].item()
    packed = os.getenv('PACK_AB') == '1'
    variants = [('1', 1), ('1', 2), ('1', 3), ('1', 'auto')] if packed else [('0', 1), ('1', 1)]
    transports = [False, True] if urma_rows is not None else [False]
    reference = None
    histograms = {}
    for index, (via_urma, flag, setting) in enumerate((u, f, w) for u in transports for f, w in variants):
        width = setting
        if setting == 'auto':
            width = (3 if case.y.size(0) * k >= 5 * buf.num_experts else 2) if via_urma else 1
        poison = 0x31 + index * 17
        torch.npu.synchronize()
        dist.barrier(buf.group)
        rows.fill_(poison)
        if via_urma:
            buf.handle._combine_urma_stats.fill_(-1)
        y = torch.full_like(case.y, float('nan'))
        torch.npu.synchronize()
        dist.barrier(buf.group)
        with patch.dict(os.environ, DG_LL_COMBINE_STAGED_QUANT=flag, DG_LL_COMBINE_PACK=str(setting)):
            case.run_fused(out=y, low_latency=True, combine_urma=via_urma)
        torch.npu.synchronize()
        dist.barrier(buf.group)
        received = rows.cpu()
        wire_bytes = h + h // 32
        bad_map = 0
        if width == 1:
            wire = received[:, :y.size(0), :wire_bytes].transpose(0, 1)[valid]
            overwritten_tail = (received[:, :, wire_bytes:] != poison).sum().item()
        else:
            metadata = buf.handle._return_map(buf.num_experts, cap, k, h, buf.intermediate_hidden,
                                               buf.num_shared_experts, buf._union_sync_mode).cpu()[:y.size(0)]
            mapped = metadata[valid].long()
            addresses = mapped & 0x7fff
            expected_ids = torch.arange(len(mapped), device='cpu', dtype=torch.int64)
            bad_map = int(not torch.equal(addresses.sort().values, expected_ids) or
                          not torch.equal((mapped >> 24) & 255, owner.long()) or (metadata[~valid] != -1).any())
            dense = received.flatten()
            limit = len(mapped) * wire_bytes
            overwritten_tail = (dense[limit:] != poison).sum().item()
            wire = dense[:limit].reshape(len(mapped), wire_bytes)
            if not bad_map:
                wire = wire.index_select(0, addresses)
        y = y.cpu()
        if reference is None:
            reference = (wire, y)
        a, x = reference
        actual = bad_counter = singles = doubles = triples = 0
        if via_urma:
            logical, two, three = buf.handle._combine_urma_stats.cpu().long().unbind()
            if width == 1:
                two.zero_()
                three.zero_()
            one = logical - 2 * two - 3 * three
            actual = int(logical.sum())
            singles, doubles, triples = int(one.sum()), int(two.sum()), int(three.sum())
            bad_counter = int(actual != expected or (one < 0).any() or (two < 0).any() or
                              (three < 0).any() or (width < 3 and triples != 0))
        counts = torch.tensor([(a[:, :h] != wire[:, :h]).sum().item(), (a[:, h:] != wire[:, h:]).sum().item(),
                               (x.view(torch.int16) != y.view(torch.int16)).sum().item(),
                               (~y.isfinite()).sum().item(), overwritten_tail, bad_map, bad_counter, actual, singles, doubles, triples],
                              dtype=torch.int64, device=case.y.device)
        dist.all_reduce(counts, group=group)
        if counts[:7].any().item():
            raise RuntimeError(f'BS{y.size(0)} staged={flag} pack={width} urma={via_urma} global '
                               f'[data, scale, output, nonfinite, tail, bad_map, bad_WQE, rows, singles, pairs, triples]={counts.tolist()}')
        n, n1, n2, n3 = counts[7:].tolist()
        if setting == 'auto' and (n1, n2, n3) != histograms[via_urma, width]:
            raise RuntimeError(f'Auto tiling does not match forced width {width} for BS{y.size(0)}')
        histograms[via_urma, width] = (n1, n2, n3)
        if rank == 0:
            print(f'BS{y.size(0)} staged={flag} pack={setting} urma={via_urma} PASS rows={n} '
                  f'WRITE1={n1} WRITE2={n2} WRITE3={n3}', flush=True)


def test(local_rank, directory, timed, routing, batches):
    rank, world, group = init_dist(local_rank, 8)
    assert world == 64
    rank_hosts = [r // 8 for r in range(world)]
    packed = os.getenv('PACK_AB') == '1'
    check = os.environ['DG_LL_COMBINE_PACK'] == '1' if packed else os.environ['DG_LL_COMBINE_STAGED_QUANT'] == '0'
    align = ClockAlign(group, 200000) if int(os.getenv('CLOCK_ALIGN', '1')) else None
    for idx, bs in enumerate(batches, 1):
        policy = select_pod_union_flash_policy(bs, ep=world, local_ranks=8, hidden=5120, intermediate_hidden=2304,
                                              experts=384, topk=6, shared=1, low_latency=True,
                                              force_mte=os.getenv('COMBINE_POLICY', 'auto') == 'mte')
        if rank == 0:
            print(f'BS{bs} combine backend={policy.backend}', flush=True)
        base = deep_gemm.SymmBuffer(group, 384, bs, 6, 5120, 2304, num_shared_experts=1, union_sync=policy.union_sync,
                                    union_port_ids=rank_hosts if policy.union_sync else None)
        urma_rows = base.prepare_combine_urma(rank_hosts) if policy.combine_urma else None
        case = MegaMoECase(group, 5120, 2304, 384, 6, bs, 1, activation_clamp=10, with_baseline=False, base=base, routing=routing)
        try:
            case.combine_urma = policy.combine_urma
            case.create_inputs(bs)
            timer = allocate_timer(case.y.device) if timed else None
            if local_rank == 0:
                deep_gemm._C.set_dry_run(True)
                try:
                    variants = [('1', 1), ('1', 2), ('1', 3)] if packed else [('0', 1), ('1', 1)]
                    if not check:
                        variants = [('1', int(os.environ['DG_LL_COMBINE_PACK']))]
                    for flag, width in variants:
                        with patch.dict(os.environ, DG_LL_COMBINE_STAGED_QUANT=flag, DG_LL_COMBINE_PACK=str(width)):
                            case.run_fused(low_latency=True)
                            if check and policy.combine_urma:
                                case.run_fused(low_latency=True, combine_urma=False)
                    if timed:
                        case.run_fused(low_latency=True, timer=timer)
                finally:
                    deep_gemm._C.set_dry_run(False)
            dist.barrier(group)
            if check:
                check_pair(case, urma_rows, 8)
            case.clock_align = align
            path = directory / f'case{idx:03d}_bs{bs}_shared1'
            path.mkdir(exist_ok=True)
            stats = benchmark(case, skip_baseline_timing=True, low_latency=True, sample_csv=path/f'rank{rank:04d}_msprof.csv')
            if local_rank == 0:
                # The upstream HBM/Comm estimates assume a BF16 return row.
                print(f"BS{bs} {stats.partition(' | HBM ')[0]}", flush=True)
            if timed:
                # Compare the same inputs/backend; collect timer-on kernel PMU samples separately.
                benchmark(case, skip_baseline_timing=True, low_latency=True, timer=timer,
                          sample_csv=path/f'rank{rank:04d}_timer_on_msprof.csv')
                sync_before_forward(group)
                for _ in range(10):
                    case.run_fused(low_latency=True, timer=timer)
                sync_before_forward(group)
                alignment = None
                if align:
                    with align.launch('quant trace') as (alignment, before):
                        case.run_fused(low_latency=True, timer=timer, before_launch=before)
                else:
                    case.run_fused(low_latency=True, timer=timer)
                export_trace(timer.cpu().numpy(), path, rank=rank, clock_alignment=alignment, grouped=True)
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
import os
import re
import sys
from pathlib import Path
from statistics import median, quantiles
from types import SimpleNamespace
from run_megamoe_ep64 import verify

run, timed, *sizes = sys.argv[1:]
run, batches = Path(run), list(map(int, sizes))
results = {}
def percentiles(values):
    values = list(values)
    return [median(values), quantiles(values, n=100, method='inclusive')[94] if len(values) > 1 else values[0]]

modes = ('pack1', 'pack2', 'pack3') if (run / 'pack1').is_dir() else ('grouped', 'staged')
node0_log, = (run / modes[0]).glob('node0_*.log')
log = node0_log.read_text()
backends = dict(re.findall(r'^BS(\d+) combine backend=(mte|v0|v5)$', log, re.M))
for mode in modes:
    path = run / mode
    args = SimpleNamespace(hosts=range(8), num_processes=8, num_tokens=batches, timer=False, low_latency=1, measure_timer=False,
                           routing=os.getenv("ROUTING", "balanced"), clock_align=int(os.getenv("CLOCK_ALIGN", "1")))
    verify(args, path)
    with (path/'rank_max_percentiles.csv').open() as f:
        for row in csv.DictReader(f):
            results[mode, int(row['tokens_per_rank'])] = list(map(float, (row['p50_us'], row['p95_us'])))
    if int(timed):
        args.timer = True
        verify(args, path)
        for idx, bs in enumerate(batches, 1):
            kind = 'MTE' if backends[str(bs)] == 'mte' else 'URMA'
            submit, done = (f'AIV_COMBINE_{kind}_{x}' for x in ('SUBMIT', 'DONE'))
            nsubmit = ndone = 0
            samples = []
            for rank in range(64):
                folder = path / f'node{rank//8:02d}' / f'case{idx:03d}_bs{bs}_shared1'
                with (folder/f'rank{rank:04d}_timer_on_msprof.csv').open() as f:
                    ordered = list(csv.DictReader(f))
                    if [int(r['iteration']) for r in ordered] != list(range(1, 31)):
                        raise ValueError(f'Missing timer-on PMU samples for rank {rank}')
                    samples.append([float(r['duration_us']) for r in ordered])
                with (folder/f'rank{rank:04d}_timer.csv').open() as f:
                    for row in csv.DictReader(f):
                        if int(row['timer_protocol']) != 10:
                            raise ValueError('Rebuild the v10 extension and use matching JIT headers')
                        nsubmit += row['family'] == submit
                        ndone += row['family'] == done
            # Multiple doorbells may share one natural completion observation.
            on = percentiles(max(t) for t in zip(*samples))
            off = results[mode, bs]
            print(f'BS{bs} {mode} {kind} submits={nsubmit} observed_completions={ndone}')
            off.extend([*on, on[0]-off[0], on[1]-off[1]])
checks = re.findall(r'^BS(\d+) staged=(\d) pack=(auto|[123]) urma=(True|False) PASS rows=(\d+) WRITE1=(\d+) WRITE2=(\d+) WRITE3=(\d+)$', log, re.M)
for bs in batches:
    print(f'BS{bs} backend={backends[str(bs)]}')
    expected_rows = None
    for mode in modes:
        flag = '0' if mode == 'grouped' else '1'
        width = mode[-1] if mode.startswith('pack') else '1'
        records = {u: tuple(map(int, counts)) for size, f, w, u, *counts in checks if int(size)==bs and f==flag and w==width}
        if records.get('False') != (0,0,0,0):
            raise ValueError(f'Incomplete MTE validation: BS{bs} {mode}')
        if backends[str(bs)] == 'mte':
            print(f'  {mode} MTE return_map/data/scale/output PASS')
            continue
        rows, n1, n2, n3 = records['True']
        if rows <= 0 or rows != n1 + 2*n2 + 3*n3 or expected_rows not in (None,rows):
            raise ValueError(f'Inconsistent URMA counters: BS{bs} {mode}')
        expected_rows = rows
        print(f'  {mode} MTE/URMA PASS rows={rows} WRITEs={n1+n2+n3} singles={n1} pairs={n2} triples={n3}')
    if modes[0] == 'pack1':
        width = 3 if bs * 6 >= 5 * 384 else 2
        for backend in (['False'] if backends[str(bs)] == 'mte' else ['False', 'True']):
            counts = {w: counter for size, flag, w, u, *counter in checks
                      if int(size) == bs and flag == '1' and u == backend}
            chosen = width if backend == 'True' else 1
            if 'auto' not in counts or counts['auto'] != counts[str(chosen)]:
                raise ValueError(f'BS{bs} auto does not match width {chosen}, URMA={backend}')
            print(f'  auto URMA={backend} matches forced {chosen}: data, scales, output and WRITE counts')
    print('metric (us)                   ' + ' '.join(f'{m:>10}' for m in modes))
    labels = ('kernel timer-off P50', 'kernel timer-off P95', 'kernel timer-on P50', 'kernel timer-on P95',
              'timer-on minus off P50', 'timer-on minus off P95')
    for label, values in zip(labels, zip(*(results[m,bs] for m in modes))):
        print(f'{label:29} ' + ' '.join(f'{v:10.3f}' for v in values))

PY
}

stop_local() {
    local dir=$1 script=$2 pid
    if read -r pid 2>/dev/null < "$dir/worker.pid" && [[ $pid =~ ^[1-9][0-9]*$ && -r /proc/$pid/cmdline ]] &&
        tr '\0' '\n' < "/proc/$pid/cmdline" | grep -Fxq -- "$script"; then
        kill -TERM -- "-$pid" 2>/dev/null || true
    fi
}

phases=(grouped staged)
case ${1:---quant-ab} in
    --help|-h) echo "Usage: [SKIP_BUILD=1] [ENABLE_TIMER=1] [BS_LIST='256 1024'] bash $0 --pack-ab | --quant-ab"; exit ;;
    --prepare) prepare; exit ;;
    --worker) worker "$2" "$3" "$4"; exit ;;
    --report) shift; report "$@"; exit ;;
    --stop) stop_local "$2" "$3"; exit ;;
    --pack-ab) phases=(pack1 pack2 pack3) ;;
    --quant-ab) ;;
    *) echo "Unknown argument $1; use --help" >&2; exit 2 ;;
esac
[[ $skip =~ ^[01]$ && $timer =~ ^[01]$ && $port =~ ^[1-9][0-9]{0,4}$ && $((port + ${#phases[@]} - 1)) -le 65535 &&
   ( $runtime == container || $runtime == host ) && ${#batches[@]} -gt 0 ]] || { echo 'Invalid EP64 settings' >&2; exit 2; }
for bs in "${batches[@]}"; do [[ $bs =~ ^[1-9][0-9]{0,3}$ && $bs -le 4096 ]] || { echo "Invalid BS: $bs" >&2; exit 2; }; done
[[ ${COMBINE_POLICY:-auto} =~ ^(auto|mte)$ && ${CLOCK_ALIGN:-1} =~ ^[01]$ ]] || { echo 'Invalid COMBINE_POLICY or CLOCK_ALIGN' >&2; exit 2; }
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
for phase in "${phases[@]}"; do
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
    if [[ $phase != "${phases[-1]}" ]]; then sleep 5; fi
done
phase=
on_node 0 --report "$run" "$timer" "${batches[@]}" 2>&1 | tee "$run/summary_node0_$ts.log"
cp "$run/summary_node0_$ts.log" "$run/quant-ep64.txt"
echo "Report: $run/quant-ep64.txt"
