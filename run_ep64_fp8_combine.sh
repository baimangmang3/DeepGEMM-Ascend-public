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
    local key
    local -a overrides=() unset_args=()
    for key in DG_LL_MXFP8_SPLIT_URMA DG_LL_COMBINE_UNROLL_QUANT DG_LL_COMBINE_EARLY_EPOCH DG_LL_COMBINE_UB_JOURNAL \
               DG_LL_COMBINE_GMM2_QUANT DG_LL_COMBINE_CACHE_SCALES; do
        unset_args+=(-u "$key")
        if [[ -v $key ]]; then overrides+=("$key=${!key}"); fi
    done
    printf -v inner '%q ' env "${unset_args[@]}" "${overrides[@]}" "REPO_DIR=$repo" "PY_BIN=$python" "CANN_ENV=$cann" \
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

# Run on hosts: container PID namespaces may not show other tenants' NPU jobs.
require_ep64_idle() {
    local ip info
    for ip in "${hosts[@]}"; do
        info=$(ssh -o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=no "$ip" 'timeout 20 npu-smi info') || {
            echo "Cannot check all eight devices on $ip; not launching EP64" >&2; return 1;
        }
        awk -F'|' '
          /Ascend950DT/ && $4 ~ /^[[:space:]]*OK[[:space:]]*$/ {h[$2+0]=1}
          /No running processes found in NPU [0-9]+/ {v=$0; sub(/^.*No running processes found in NPU /,"",v); f[v+0]=1}
          END {for(i=0;i<8;i++) if(!h[i] || !f[i]) exit 1}
        ' <<<"$info" || { echo "All eight devices on $ip must be healthy and idle; not launching EP64" >&2; return 1; }
    done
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
    if ! "$python" -c 'import deep_gemm; assert hasattr(deep_gemm._C, "_mx_combine_state_offset") and hasattr(deep_gemm._C.SymmBuffer, "_mx_urma_stats")' ||
       ! LC_ALL=C grep -aFqs DG_LL_COMBINE_GMM2_QUANT "$ext" || ! LC_ALL=C grep -aFqs DG_LL_COMBINE_CACHE_SCALES "$ext" ||
       LC_ALL=C grep -aEqs "DG_LL_COMBINE_SEND_REPLAY|DG_LL_COMBINE_PROFILE_SYNC" "$ext"; then
        echo "Use SKIP_BUILD=0 to build the extension with GMM2 and Reduce switches in $repo" >&2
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
    local staged=1 format=mxfp8
    case $phase in
        grouped) staged=0 ;; staged) step=1 ;;
        urma_a) step=0; export DG_LL_MXFP8_SPLIT_URMA=0 ;; split_a) step=1; export DG_LL_MXFP8_SPLIT_URMA=1 ;;
        split_b) step=2; export DG_LL_MXFP8_SPLIT_URMA=1 ;; urma_b) step=3; export DG_LL_MXFP8_SPLIT_URMA=0 ;;
        bf16_a) format=bf16 ;; mxfp8_a) step=1 ;;
        mxfp8_b) step=2 ;; bf16_b) step=3; format=bf16 ;;
        *) return 2 ;;
    esac
    export DG_TRANSPORT_CHECK=$([[ $phase == urma_a ]] && echo 1 || echo 0)
    export DG_TRANSPORT_AB=$([[ $phase == urma_* || $phase == split_* ]] && echo 1 || echo 0)
    export DG_FORMAT_AB=$([[ $phase == bf16_* || $phase == mxfp8_* ]] && echo 1 || echo 0)
    export DG_FORMAT_CHECK=$([[ $phase == mxfp8_a ]] && echo 1 || echo 0)
    if [[ $DG_FORMAT_AB == 1 ]]; then
        export DG_LL_COMBINE_GMM2_QUANT=${DG_LL_COMBINE_GMM2_QUANT:-1} DG_LL_COMBINE_CACHE_SCALES=${DG_LL_COMBINE_CACHE_SCALES:-1}
    fi
    export MASTER_ADDR="${hosts[0]}" MASTER_PORT="$((port+step))" WORLD_SIZE=8 RANK="$node"
    export DG_HCCL_LAYER=hybrid HCCL_OP_EXPANSION_MODE=AIV HCCL_CONNECT_TIMEOUT=1200 EP_DISABLE_BARRIER_PROFILING=0
    export DG_MEGA_MOE_LL_COMBINE="$format" DG_LL_FP8_COMBINE=1 DG_LL_COMBINE_OPTIMIZED_SEND=1 DG_LL_COMBINE_GROUPED_QUANT=1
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

    buf = case.buffer
    cap, h, k = buf.num_max_tokens_per_rank, buf.hidden, buf.num_topk
    group, rank, world = buf.group, buf.group.rank(), buf.group.size()
    start, elements, retired, ready = deep_gemm._C._mx_trace_layout(
        buf.handle, world, buf.num_experts, cap, k, h, buf.intermediate_hidden, buf.num_shared_experts, buf._union_sync_mode)
    assert h == 5120 and elements == k * cap * h
    gm = buf.buffer.view(torch.uint8)
    banks = gm.narrow(0, start, 4 * elements).view(2, k, cap, 2*h)
    epochs = gm.narrow(0, ready, 2*k*cap*32).view(torch.int64).reshape(2,k,cap,4)
    valid = case.topk_idx.cpu() >= 0
    owner = case.topk_idx.cpu()[valid] // (buf.num_experts // world)
    remote = owner[owner // ranks_per_host != rank // ranks_per_host]
    expected = torch.bincount(remote, minlength=world).to(case.y.device)
    dist.all_reduce(expected, group=group)
    expected = expected[rank].item()
    compare_format = os.getenv('DG_FORMAT_CHECK') == '1'
    if compare_format:
        with patch.dict(os.environ, DG_MEGA_MOE_LL_COMBINE='bf16'):
            bf16 = case.run_fused(out=torch.full_like(case.y, float('nan')), low_latency=True).cpu()
    modes = [('0', False, 0), ('1', False, 0)]
    if compare_format:
        modes.insert(1, ('legacy_staged', False, 0))
    if urma_rows is not None:
        modes += [('0', True, None), ('1', True, None)]
        if os.getenv('DG_TRANSPORT_AB') == '1' or compare_format:
            modes += [('1', True, 1), ('1', True, 0), ('1', True, 1)]
    reference = None
    for index, (quant, via_urma, setting) in enumerate(modes):
        flag = '1' if quant == 'legacy_staged' else quant
        split = int(os.getenv('DG_LL_MXFP8_SPLIT_URMA', '1')) if setting is None else setting
        poison = (0x55 + index * 17) & 255
        torch.npu.synchronize()
        dist.barrier(buf.group)
        epoch = int(gm[retired:retired+8].view(torch.int64).item()) + 1
        rows = banks[epoch & 1]
        rows.fill_(poison)
        if via_urma:
            urma_rows.fill_(-1)
        y = torch.full_like(case.y, float('nan'))
        torch.npu.synchronize()
        dist.barrier(buf.group)
        override = {} if setting is None else {'DG_LL_MXFP8_SPLIT_URMA': str(setting)}
        if quant in ('0', 'legacy_staged'):
            override.update(DG_LL_COMBINE_GMM2_QUANT='0', DG_LL_COMBINE_CACHE_SCALES='0',
                            DG_LL_COMBINE_EARLY_EPOCH='0', DG_LL_COMBINE_UB_JOURNAL='0')
        with patch.dict(os.environ, DG_LL_COMBINE_STAGED_QUANT=flag, **override):
            case.run_fused(out=y, low_latency=True, combine_urma=via_urma)
        torch.npu.synchronize()
        dist.barrier(buf.group)
        received = rows.cpu()[:, :y.size(0)]
        wire_bytes = h + h // 32
        wire = received[:, :, :wire_bytes].transpose(0, 1)[valid]
        overwritten_tail = (received[:, :, wire_bytes:] != poison).sum().item()
        y = y.cpu()
        if reference is None:
            reference = (wire, y)
        a, x = reference
        observed = epochs[epoch & 1, :, :y.size(0), 0].cpu().t()
        bad_epoch = int((observed[valid] != epoch).sum()) + int((observed[~valid] == epoch).sum())
        bad_counter = bad_epoch
        actual = 0
        if via_urma:
            per_core = urma_rows.cpu()
            actual = int(per_core.sum())
            width = 4096 if split else wire_bytes
            limits = buf.handle._mx_urma_stats.cpu()[per_core.numel():]
            bad_counter += int(actual != expected or (per_core < 0).any() or (limits != width).any())
        counts = torch.tensor([(a[:, :4096] != wire[:, :4096]).sum().item(), (a[:, 4096:h] != wire[:, 4096:h]).sum().item(),
                               (a[:, h:] != wire[:, h:]).sum().item(),
                               (x.view(torch.int16) != y.view(torch.int16)).sum().item(),
                               (~y.isfinite()).sum().item(), overwritten_tail, bad_counter, actual],
                              dtype=torch.int64, device=case.y.device)
        dist.all_reduce(counts, group=group)
        if counts[:-1].any().item():
            raise RuntimeError(f'BS{y.size(0)} staged={flag} urma={via_urma} global '
                               f'[head_data, tail_data, scales, output, nonfinite, overwritten_tail_bytes, bad_epoch_or_WQE, WRITEs]={counts.tolist()}')
        if rank == 0:
            if via_urma:
                n = counts[-1].item()
                print(f'BS{y.size(0)} split={split} staged={flag} verified rows={n} URMA_payload={n*width} '
                      f'peer_MTE_tail={n*(wire_bytes-width)}', flush=True)
            print(f'BS{y.size(0)} staged={flag} urma={via_urma} matches grouped MTE on {world} ranks; URMA WRITEs={counts[-1].item()}', flush=True)
    if compare_format:
        # Bit parity with the previous MX implementation is checked above. Also
        # measure the quantization error against BF16 on these same inputs.
        mx, baseline = y.float(), bf16.float()
        per_token = (mx - baseline).square().sum(1) / (mx.square() + baseline.square()).sum(1).clamp_min(1e-30)
        error = per_token.max().to(case.y.device)
        dist.all_reduce(error, op=dist.ReduceOp.MAX, group=group)
        if not error.isfinite().item():
            raise ValueError('Non-finite BF16/MXFP8 comparison')
        if rank == 0:
            print(f'BS{mx.size(0)} MX parity verified; BF16 max_token_normalized_squared_error={error.item():.8g}', flush=True)
        # Exercise compacted input rows, including the shared-only case. Restore
        # the original routing before the timed launches in this process.
        tokens = case.topk_idx.size(0)
        lengths = torch.arange(tokens, device=case.y.device) % (k + 1)
        slots = torch.arange(k, device=case.y.device)
        # Rotate the omitted slots so the first valid route need not be slot zero.
        keep = (slots[None, :] - lengths[:, None]) % k < lengths[:, None]
        buf.topk_idx[:tokens].copy_(case.topk_idx.masked_fill(~keep, -1))
        try:
            torch.npu.synchronize()
            dist.barrier(group)
            with patch.dict(os.environ, DG_LL_COMBINE_GMM2_QUANT='0', DG_LL_COMBINE_CACHE_SCALES='0'):
                ref = case.run_fused(out=torch.full_like(case.y, float('nan')), low_latency=True, combine_urma=False)
            torch.npu.synchronize()
            dist.barrier(group)
            candidate = case.run_fused(out=torch.full_like(case.y, float('nan')), low_latency=True)
            bad = ((ref.view(torch.int16) != candidate.view(torch.int16)) | ~candidate.isfinite()).sum()
            dist.all_reduce(bad, group=group)
            if bad.item():
                raise ValueError(f'BS{tokens}: masked-route MX output differs in {bad.item()} elements')
        finally:
            buf.topk_idx[:tokens].copy_(case.topk_idx)
        torch.npu.synchronize()
        dist.barrier(group)
        with patch.dict(os.environ, DG_MEGA_MOE_LL_COMBINE='bf16'):
            restored = case.run_fused(out=torch.full_like(case.y, float('nan')), low_latency=True)
        bad = (restored.view(torch.int16) != bf16.to(restored.device).view(torch.int16)).sum()
        dist.all_reduce(bad, group=group)
        if bad.item():
            raise ValueError(f'BS{tokens}: BF16 output changed after MX bank reuse')


def test(local_rank, directory, timed, routing, batches):
    rank, world, group = init_dist(local_rank, 8)
    assert world == 64
    rank_hosts = [r // 8 for r in range(world)]
    grouped = os.environ['DG_LL_COMBINE_STAGED_QUANT'] == '0'
    implicit_epochs = [name for name in ('DG_LL_COMBINE_EARLY_EPOCH', 'DG_LL_COMBINE_UB_JOURNAL') if name not in os.environ]
    align = ClockAlign(group, 200000) if int(os.getenv('CLOCK_ALIGN', '1')) else None
    for idx, bs in enumerate(batches, 1):
        policy = select_pod_union_flash_policy(bs, ep=world, local_ranks=8, hidden=5120, intermediate_hidden=2304,
                                              experts=384, topk=6, shared=1, low_latency=True,
                                              force_mte=os.getenv('COMBINE_POLICY', 'auto') == 'mte')
        if os.getenv('DG_TRANSPORT_AB') == '1':
            if not policy.combine_urma:
                raise ValueError(f'BS{bs} has no remote URMA policy for --transport-ab')
            # Use the staged split policy on both sides of the transport comparison.
            for name in implicit_epochs:
                os.environ[name] = str(int(bs in (256, 1024)))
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
                    for flag in (('0', '1') if grouped else ('1',)):
                        with patch.dict(os.environ, DG_LL_COMBINE_STAGED_QUANT=flag):
                            case.run_fused(low_latency=True)
                            if grouped and policy.combine_urma:
                                case.run_fused(low_latency=True, combine_urma=False)
                    if timed:
                        case.run_fused(low_latency=True, timer=timer)
                finally:
                    deep_gemm._C.set_dry_run(False)
            dist.barrier(group)
            if grouped or os.getenv('DG_TRANSPORT_CHECK') == '1' or os.getenv('DG_FORMAT_CHECK') == '1':
                check_pair(case, urma_rows, 8)
            case.clock_align = align
            path = directory / f'case{idx:03d}_bs{bs}_shared1'
            path.mkdir(exist_ok=True)
            stats = benchmark(case, skip_baseline_timing=True, low_latency=True, sample_csv=path/f'rank{rank:04d}_msprof.csv')
            fmt = os.environ['DG_MEGA_MOE_LL_COMBINE']
            h = case.buffer.hidden
            wire = 2*h if fmt == 'bf16' else h + h//32
            width, remote_rows = 0, 0
            if policy.combine_urma:
                # Read the specialization used by the measured launch, outside the timed region.
                width = 4096 if fmt == 'mxfp8' and int(os.getenv('DG_LL_MXFP8_SPLIT_URMA', '1')) else wire
                widths = base.handle._mx_urma_stats[urma_rows.numel():]
                wrong = ((widths != width).any() | (urma_rows < 0).any()).long()
                dist.all_reduce(wrong, group=group)
                if wrong.item():
                    raise RuntimeError(f'BS{bs}: measured URMA row count or WRITE width differs from {width} B')
                total = urma_rows.sum()
                dist.all_reduce(total, group=group)
                remote_rows = int(total.item())
                if rank == 0:
                    print(f'BS{bs} measured {fmt.upper()}: URMA={width} B MTE_tail={wire-width} B per remote row', flush=True)
            if os.getenv('DG_FORMAT_AB') == '1':
                buf = case.buffer
                _, _, retired, _ = deep_gemm._C._mx_trace_layout(buf.handle, world, buf.num_experts, bs, buf.num_topk,
                    h, buf.intermediate_hidden, buf.num_shared_experts, buf._union_sync_mode)
                offset = retired + deep_gemm._C._mx_combine_state_offset
                state = buf.buffer.view(torch.uint8).narrow(0, offset, 8).view(torch.int64)
                expected_features = (1 | int(os.environ['DG_LL_COMBINE_GMM2_QUANT']) << 1 |
                                     int(os.environ['DG_LL_COMBINE_CACHE_SCALES']) << 2) if fmt == 'mxfp8' else 0
                wrong = (state != ((expected_features << 32) | bs)).long()
                dist.all_reduce(wrong, group=group)
                if wrong.item():
                    raise RuntimeError(f'BS{bs}: measured kernel specialization differs from the requested {fmt} settings')
                if rank == 0:
                    actual = int(state.item()) >> 32
                    print(f'BS{bs} format={fmt} backend={policy.backend} wire={wire} URMA_width={width} '
                          f'URMA_rows={remote_rows} gmm2_quant={(actual >> 1) & 1} cache_scales={(actual >> 2) & 1}', flush=True)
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
from math import isfinite
from types import SimpleNamespace
from run_megamoe_ep64 import verify

run, timed, *sizes = sys.argv[1:]
run, batches = Path(run), list(map(int, sizes))
results = {}
def percentiles(values):
    values = list(values)
    return [median(values), quantiles(values, n=100, method='inclusive')[94] if len(values) > 1 else values[0]]

format_ab = (run/'bf16_a').is_dir()
ab = (run/'urma_a').is_dir() or format_ab
modes = (('bf16_a', 'mxfp8_a', 'mxfp8_b', 'bf16_b') if format_ab else
         ('urma_a', 'split_a', 'split_b', 'urma_b') if ab else ('grouped', 'staged'))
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
                        if int(row['timer_protocol']) != 11:
                            raise ValueError('Rebuild the v11 extension and use matching JIT headers')
                        nsubmit += row['family'] == submit
                        ndone += row['family'] == done
            # Multiple doorbells may share one natural completion observation.
            on = percentiles(max(t) for t in zip(*samples))
            off = results[mode, bs]
            print(f'BS{bs} {mode} {kind} submits={nsubmit} observed_completions={ndone}')
            off.extend([*on, on[0]-off[0], on[1]-off[1]])
if ab:
    print('All percentiles below are kernel-only, timer OFF, per-iteration maximum across 64 ranks.')
    print(f'Order: {", ".join(modes)}. Values in us.')
    if format_ab:
        phase_logs = {}
        for mode in modes:
            path, = (run/mode).glob('node0_*.log')
            phase_logs[mode] = path.read_text()
    for idx, bs in enumerate(batches,1):
        samples = {}
        for mode in modes:
            ranks = []
            for rank in range(64):
                f = run/mode/f'node{rank//8:02d}/case{idx:03d}_bs{bs}_shared1/rank{rank:04d}_msprof.csv'
                with f.open() as stream:
                    rows = list(csv.DictReader(stream))
                if [int(r['iteration']) for r in rows] != list(range(1,31)):
                    raise ValueError(f'Incomplete PMU data in {f}')
                durations = [float(r['duration_us']) for r in rows]
                if any(not isfinite(x) or x <= 0 for x in durations):
                    raise ValueError(f'Invalid PMU duration in {f}')
                ranks.append(durations)
            samples[mode] = list(map(max, zip(*ranks)))
        if int(timed):
            for mode in modes:
                print(f'BS{bs} {mode} timer-on minus off P50/P95: {results[mode,bs][4:6]} us')
        if format_ab:
            backend = backends[str(bs)]
            route_counts, settings = set(), set()
            for mode in modes:
                fmt = mode.split('_')[0]
                hits = re.findall(rf'^BS{bs} format={fmt} backend={backend} wire=(\d+) URMA_width=(\d+) '
                                  r'URMA_rows=(\d+) gmm2_quant=([01]) cache_scales=([01])$', phase_logs[mode], re.M)
                if len(hits) != 1:
                    raise ValueError(f'Missing measured format or backend for BS{bs} {mode}')
                wire, width, rows, gmm2, cache = map(int, hits[0])
                allowed = (0,) if backend == 'mte' else (10240,) if fmt == 'bf16' else (4096, 5280)
                if (wire != (10240 if fmt == 'bf16' else 5280) or width not in allowed or
                    bool(rows) != bool(width) or (fmt == 'bf16' and (gmm2 or cache))):
                    raise ValueError(f'Invalid measured width or route count for BS{bs} {mode}')
                if fmt == 'mxfp8':
                    settings.add((width, gmm2, cache))
                route_counts.add(rows)
            if len(route_counts) != 1 or len(settings) != 1:
                raise ValueError(f'Inconsistent routing or MX settings across phases for BS{bs}')
            matches = re.findall(rf'^BS{bs} MX parity verified; BF16 max_token_normalized_squared_error=(\S+)$',
                                 phase_logs['mxfp8_a'], re.M)
            if len(matches) != 1 or not isfinite(float(matches[0])) or float(matches[0]) < 0:
                raise ValueError(f'Missing finite same-input format comparison for BS{bs}')
            width, gmm2, cache = settings.pop()
            baseline = percentiles(samples['bf16_a'] + samples['bf16_b'])
            candidate = percentiles(samples['mxfp8_a'] + samples['mxfp8_b'])
            deltas = [median(samples['mxfp8_'+x]) - median(samples['bf16_'+x]) for x in 'ab']
            print(f'BS{bs} {backend} gmm2_quant={gmm2} cache_scales={cache}, URMA_rows={route_counts.pop()} '
                  f'MX_URMA_width={width} B, max_token_error={matches[0]}')
            print(f'BS{bs}: BF16 P50/P95={baseline[0]:.3f}/{baseline[1]:.3f} us; '
                  f'MXFP8 P50/P95={candidate[0]:.3f}/{candidate[1]:.3f} us; '
                  f'MX-minus-BF16={candidate[0]-baseline[0]:+.3f}/{candidate[1]-baseline[1]:+.3f} us; '
                  f'P50 speedup={baseline[0]/candidate[0]:.4f}x; order deltas={deltas}')
            continue
        row_counts = set()
        for split, width in [(0,5280),(1,4096)]:
            chk=re.findall(rf'^BS{bs} split={split} staged=1 verified rows=(\d+) URMA_payload=(\d+) peer_MTE_tail=(\d+)$',log,re.M)
            if not chk or any(int(n)<=0 or int(u)!=int(n)*width or int(t)!=int(n)*(5280-width) for n,u,t in chk):
                raise ValueError(f'Missing verified payload counts for BS{bs} split={split}')
            row_counts.update(int(n) for n, _, _ in chk)
            print(f'BS{bs} split={split} rows/URMA_bytes/MTE_tail_bytes={chk[-1]} (logical data, excludes notifications)')
        if len(row_counts) != 1:
            raise ValueError(f'BS{bs}: pure/split routed row counts differ')
        u = percentiles(samples['urma_a']+samples['urma_b'])
        h = percentiles(samples['split_a']+samples['split_b'])
        deltas = [median(samples['split_'+x])-median(samples['urma_'+x]) for x in 'ab']
        winner = ('split' if max(deltas) < 0 and h[0] < u[0] else
                  'pure URMA' if min(deltas) > 0 and u[0] < h[0] else 'inconclusive: order-dependent or tied')
        print(f'BS{bs} lower observed P50: {winner}')
        print(f'BS{bs}: pure P50/P95={u[0]:.3f}/{u[1]:.3f}; split={h[0]:.3f}/{h[1]:.3f}; '
              f'split-minus-pure={h[0]-u[0]:+.3f} us, {100*(h[0]/u[0]-1):+.2f}%; order deltas={deltas}')
    raise SystemExit(0)
checks = re.findall(r'^BS(\d+) staged=(\d) urma=(True|False) matches grouped MTE on 64 ranks; URMA WRITEs=(\d+)$',
                    log, re.M)
for bs in batches:
    rows = {(s, u): int(n) for size, s, u, n in checks if int(size) == bs}
    if not all(rows.get((s, 'False')) == 0 for s in ('0', '1')):
        raise ValueError(f'Incomplete MTE validation log for BS{bs}')
    if backends[str(bs)] != 'mte':
        a, b = (rows.get((s, 'True')) for s in ('0', '1'))
        if a is None or a != b or a <= 0:
            raise ValueError(f'Incomplete URMA validation log for BS{bs}: {rows}')
        widths = re.findall(rf'^BS{bs} measured MXFP8: URMA=(\d+) B MTE_tail=(\d+) B per remote row$', log, re.M)
        if len(widths) != 1:
            raise ValueError(f'Missing measured MXFP8 transport for BS{bs}')
        head, tail = map(int, widths[0])
        if (head, tail) not in ((4096, 1184), (5280, 0)):
            raise ValueError(f'BS{bs}: unexpected reported MXFP8 widths {head}/{tail}')
        print(f'BS{bs} {backends[str(bs)]}: MTE/URMA data, scales and final output matched; '
              f'{a} WRITEs, URMA_payload={a*head} B, peer_MTE_tail={a*tail} B.')
    else:
        print(f'BS{bs}: grouped/staged MTE data, scales and final output matched.')
print('All times in us. Kernel percentiles use the slowest of 64 ranks per iteration (30 launches).')
print('BS    metric                         grouped      staged       delta')
for bs in batches:
    labels = ('kernel timer-off P50', 'kernel timer-off P95', 'kernel timer-on P50', 'kernel timer-on P95',
              'timer-on minus off P50', 'timer-on minus off P95')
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

phases=(grouped staged)
report_name=quant
case ${1:---quant-ab} in
    --help|-h) echo "Usage: [SKIP_BUILD=1] [ENABLE_TIMER=1] [BS_LIST='32 64 128 256 512 1024'] bash $0 --format-ab | --quant-ab | --transport-ab"; exit ;;
    --prepare) prepare; exit ;;
    --worker) worker "$2" "$3" "$4"; exit ;;
    --report) shift; report "$@"; exit ;;
    --stop) stop_local "$2" "$3"; exit ;;
    --quant-ab) ;;
    --transport-ab) phases=(urma_a split_a split_b urma_b) ;;
    --format-ab)
        report_name=format
        phases=(bf16_a mxfp8_a mxfp8_b bf16_b)
        read -ra batches <<< "${BS_LIST:-32 64 128 256 512 1024}" ;;
    *) echo "Unknown argument $1; use --help" >&2; exit 2 ;;
esac
[[ $skip =~ ^[01]$ && $timer =~ ^[01]$ && $port =~ ^[1-9][0-9]{0,4}$ && $((port+${#phases[@]}-1)) -le 65535 &&
   ( $runtime == container || $runtime == host ) && ${#batches[@]} -gt 0 ]] || { echo 'Invalid EP64 settings' >&2; exit 2; }
for bs in "${batches[@]}"; do [[ $bs =~ ^[1-9][0-9]{0,3}$ && $bs -le 4096 ]] || { echo "Invalid BS: $bs" >&2; exit 2; }; done
[[ ${COMBINE_POLICY:-auto} =~ ^(auto|mte)$ && ${CLOCK_ALIGN:-1} =~ ^[01]$ ]] || { echo 'Invalid COMBINE_POLICY or CLOCK_ALIGN' >&2; exit 2; }
logs=${LOG_DIR:-$repo/ep64_logs}
mkdir -p "$logs"
ts=$(date +%Y%m%d_%H%M%S_%N)
run="$(cd "$logs" && pwd)/${report_name}_$ts"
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
        } | tee "$run/$report_name-failure.txt"
        echo "Validation report: $run/$report_name-failure.txt"
    fi
}
trap failure EXIT
trap 'exit 130' INT TERM
on_node 0 --prepare 2>&1 | tee "$run/build_node0_$ts.log"
for phase in "${phases[@]}"; do
    mkdir "$run/$phase"
    if [[ $phase != grouped && $phase != staged ]]; then require_ep64_idle; fi
    echo "Running $phase, BS=${batches[*]}, timer=$timer"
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
cp "$run/summary_node0_$ts.log" "$run/$report_name-ep64.txt"
echo "Report: $run/$report_name-ep64.txt"
