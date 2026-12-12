#!/usr/bin/env bash
# EP64 Small-BS MTE Combine A/B validation & benchmarking script.
#
# Usage (from node 0):
#   1) Edit or pass environment variables:
#      HOSTS="ip0 ip1 ip2 ip3 ip4 ip5 ip6 ip7" \
#      ENV_FILE="/usr/local/Ascend/cann/set_env.sh" \
#      PY_BIN="$(which python3)" \
#      BASE_COMMIT="501ed15b12bf1fcaf4adbf1fccb9d38f9fc9293e" \
#      CAND_COMMIT="$(git rev-parse HEAD)" \
#      bash scripts/run_small_bs_mte_combine_ab.sh [all|preflight|correctness|bench|summary]
#
#   2) If the installed EP64 wrapper (/opt/deepgemm-ep64/bin/python3) is present,
#      set USE_DEPLOYED=1 to launch through scripts/run_deployed_megamoe_ep64.py.
#
# Arms tested in `bench`:
#   - base_auto : origin/develop/main (BS 32/64/128 -> URMA v0, 256 -> v0, 512/1024 -> v5)
#   - base_mte  : origin/develop/main with --combine-policy mte (old MTE Combine baseline)
#   - cand_auto : feat/small-bs-mte-combine (BS 32/64/128 -> optimized MTE, 256 -> v0, 512/1024 -> v5)

set -euo pipefail

MODE="${1:-all}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BASE_COMMIT="${BASE_COMMIT:-501ed15b12bf1fcaf4adbf1fccb9d38f9fc9293e}"
CAND_COMMIT="${CAND_COMMIT:-$(git -C "${REPO_ROOT}" rev-parse HEAD)}"

WORK_DIR="${WORK_DIR:-/tmp/megamoe_small_bs_mte_ab}"
RESULTS_DIR="${RESULTS_DIR:-${WORK_DIR}/results}"
ENV_FILE="${ENV_FILE:-/usr/local/Ascend/cann/set_env.sh}"
PY_BIN="${PY_BIN:-$(command -v python3)}"
HOSTS="${HOSTS:-}"
PORT="${PORT:-28361}"
TIMEOUT="${TIMEOUT:-900}"
BS_LIST="${BS_LIST:-32 64 128 256 512 1024}"
ROUTING="${ROUTING:-balanced}"
TIMERS="${TIMERS:-0 1}"
ARMS="${ARMS:-base_auto base_mte cand_auto}"
USE_DEPLOYED="${USE_DEPLOYED:-0}"
CORRECTNESS_ITERS="${CORRECTNESS_ITERS:-5}"

if [[ "${USE_DEPLOYED}" == "0" && -x /opt/deepgemm-ep64/bin/python3 && -z "${HOSTS}" ]]; then
    echo "[info] Detected /opt/deepgemm-ep64/bin/python3 and HOSTS unset -> enabling USE_DEPLOYED=1"
    USE_DEPLOYED=1
fi

log() { echo "[$(date -u '+%H:%M:%S')] $*"; }

require_hosts() {
    if [[ "${USE_DEPLOYED}" != "1" && -z "${HOSTS}" ]]; then
        echo "ERROR: Please set HOSTS=\"node0_ip node1_ip ... node7_ip\" (node 0 first), or set USE_DEPLOYED=1." >&2
        exit 1
    fi
}

prepare_worktrees() {
    mkdir -p "${WORK_DIR}" "${RESULTS_DIR}"
    for pair in "base:${BASE_COMMIT}" "cand:${CAND_COMMIT}"; do
        local name="${pair%%:*}"
        local sha="${pair#*:}"
        local dir="${WORK_DIR}/${name}"
        if [[ -d "${dir}" ]]; then
            local cur
            cur="$(git -C "${dir}" rev-parse HEAD 2>/dev/null || true)"
            if [[ "${cur}" != "${sha}" ]]; then
                log "Updating worktree ${dir} to ${sha}"
                git -C "${dir}" checkout --detach "${sha}"
            fi
        else
            log "Creating worktree ${dir} at ${sha}"
            git -C "${REPO_ROOT}" worktree add --detach "${dir}" "${sha}"
        fi
    done
}

run_preflight() {
    log "=== Preflight: CPU tests + toolchain + NPU idle check ==="
    (
        cd "${REPO_ROOT}"
        "${PY_BIN}" -m unittest discover -s tests -p "test_*_cpu.py" -v
        for std in c++17 c++20; do
            for src in tests/combine_mte_cpu.cpp tests/combine_qp_layout_cpu.cpp \
                       tests/combine_window_progress_cpu.cpp tests/pod_union_schedule_cpu.cpp \
                       tests/megamoe_timer_device_cpu.cpp; do
                out="/tmp/$(basename "${src}" .cpp)_${std}"
                c++ -std="${std}" -Wall -Wextra -Werror -Itests/timer_cpu_stubs -Ideep_gemm/include "${src}" -o "${out}"
                "${out}"
            done
        done
    )
    if [[ -f "${ENV_FILE}" ]]; then
        # shellcheck disable=SC1090
        source "${ENV_FILE}"
    fi
    command -v bisheng msprof || echo "[warn] bisheng/msprof not found in PATH (check ENV_FILE=${ENV_FILE})"
    "${PY_BIN}" -c "import sys, torch, torch_npu; print('python:', sys.version.split()[0], 'torch:', torch.__version__, 'torch_npu:', torch_npu.__version__)"

    if [[ "${USE_DEPLOYED}" != "1" && -n "${HOSTS}" ]]; then
        for h in ${HOSTS}; do
            log "Checking NPU occupancy on ${h}"
            ssh -o BatchMode=yes -o ConnectTimeout=5 "${h}" \
                'for d in 0 1 2 3 4 5 6 7; do npu-smi info -t proc-mem -i "$d" | grep -E "No process|Process id" | head -n 1; done'
        done
    fi
}

run_correctness() {
    require_hosts
    prepare_worktrees
    local cand_dir="${WORK_DIR}/cand"
    log "=== Correctness check (cand=${CAND_COMMIT:0:10}, BS 32 64 128 256, balanced + skew, BF16 + RMSNorm) ==="
    if [[ "${USE_DEPLOYED}" == "1" ]]; then
        echo "[info] For installed container wrapper, launch correctness inside the worker container across all 8 nodes:"
    fi
    # Package once on node 0 before launching multi-node correctness
    if [[ -f "${ENV_FILE}" ]]; then
        # shellcheck disable=SC1090
        source "${ENV_FILE}"
    fi
    local snap_dir="${cand_dir}/.megamoe-runs/code"
    local snap
    snap="$(bash "${cand_dir}/scripts/package_megamoe_run.sh" "${cand_dir}" "${CAND_COMMIT}" "${PY_BIN}" "${snap_dir}" | tail -n 1)"
    log "Packaged snapshot: ${snap}"

    if [[ "${USE_DEPLOYED}" == "1" ]]; then
        cat <<EOF
Run on each node (RANK=0..7, MASTER_ADDR=<node0_ip>):
  cd ${snap} && PYTHONPATH="\$PWD\${PYTHONPATH:+:\$PYTHONPATH}" \\
  MASTER_ADDR=<NODE0_IP> MASTER_PORT=$((PORT + 1)) WORLD_SIZE=8 RANK=<0..7> \\
  ${PY_BIN} tests/test_mega_moe.py \\
    --num-processes 8 --hidden 5120 --intermediate-hidden 2304 \\
    --num-experts 384 --num-topk 6 --num-shared-experts 1 --activation-clamp 10 \\
    --low-latency 1 --combine-policy auto --routing balanced \\
    --num-tokens 32 64 128 256 --num-correctness-tests ${CORRECTNESS_ITERS} \\
    --skip-prof --skip-baseline-timing
EOF
        return 0
    fi

    read -ra host_arr <<< "${HOSTS}"
    local master_addr="${host_arr[0]}"
    local world="${#host_arr[@]}"
    # Sync packaged snapshot to remote nodes when not on a shared filesystem.
    for idx in "${!host_arr[@]}"; do
        if [[ "${idx}" -eq 0 ]]; then
            continue
        fi
        local h="${host_arr[$idx]}"
        if ! ssh -o BatchMode=yes -o ConnectTimeout=10 "${h}" "test -d $(printf '%q' "${snap}")"; then
            log "Syncing snapshot to ${h}..."
            local parent_dir
            parent_dir="$(dirname "${snap}")"
            ssh -o BatchMode=yes -o ConnectTimeout=10 "${h}" \
                "mkdir -p $(printf '%q' "${parent_dir}") && tmp=\$(mktemp -d $(printf '%q' "${parent_dir}")/.recv.XXXXXX) && tar -xzf - -C \"\$tmp\" && mv -T \"\$tmp\" $(printf '%q' "${snap}") || rm -rf \"\$tmp\"" \
                < "${snap}.tar.gz"
        fi
    done
    for routing in balanced skew; do
        log "Running correctness routing=${routing} across ${world} nodes..."
        local pids=()
        for idx in "${!host_arr[@]}"; do
            local h="${host_arr[$idx]}"
            local cmd="source '${ENV_FILE}' && cd '${snap}' && export PYTHONPATH=\"\$PWD\${PYTHONPATH:+:\$PYTHONPATH}\" && \
                MASTER_ADDR='${master_addr}' MASTER_PORT=$((PORT + 1)) WORLD_SIZE='${world}' RANK='${idx}' \
                '${PY_BIN}' tests/test_mega_moe.py \
                  --num-processes 8 --hidden 5120 --intermediate-hidden 2304 \
                  --num-experts 384 --num-topk 6 --num-shared-experts 1 --activation-clamp 10 \
                  --low-latency 1 --combine-policy auto --routing '${routing}' \
                  --num-tokens 32 64 128 256 --num-correctness-tests '${CORRECTNESS_ITERS}' \
                  --skip-prof --skip-baseline-timing"
            local log_file="${RESULTS_DIR}/correctness_${routing}_node$(printf '%02d' "${idx}").log"
            if [[ "${idx}" -eq 0 ]]; then
                bash -lc "${cmd}" > "${log_file}" 2>&1 &
            else
                ssh -o BatchMode=yes -o ConnectTimeout=10 "${h}" "bash -lc $(printf '%q' "${cmd}")" > "${log_file}" 2>&1 &
            fi
            pids+=("$!")
        done
        for pid in "${pids[@]}"; do
            wait "${pid}"
        done
        log "PASS correctness routing=${routing} (logs in ${RESULTS_DIR}/correctness_${routing}_node*.log)"
    done
}

run_one_arm() {
    local arm="$1"
    local timer="$2"
    local repo_dir policy
    case "${arm}" in
        base_auto) repo_dir="${WORK_DIR}/base"; policy="auto" ;;
        base_mte)  repo_dir="${WORK_DIR}/base"; policy="mte"  ;;
        cand_auto) repo_dir="${WORK_DIR}/cand"; policy="auto" ;;
        cand_mte)  repo_dir="${WORK_DIR}/cand"; policy="mte"  ;;
        *) echo "Unknown arm: ${arm}" >&2; exit 1 ;;
    esac

    local run_dir="${RESULTS_DIR}/${arm}-timer${timer}"
    mkdir -p "${run_dir}"
    log "=== Launching arm=${arm} (policy=${policy}, timer=${timer}, bs=${BS_LIST}, routing=${ROUTING}) ==="
    (
        cd "${run_dir}"
        if [[ "${USE_DEPLOYED}" == "1" ]]; then
            # shellcheck disable=SC2086
            /usr/bin/python3 "${repo_dir}/scripts/run_deployed_megamoe_ep64.py" \
                --timer "${timer}" \
                --LL 1 \
                --bs ${BS_LIST} \
                --combine-policy "${policy}" \
                --routing "${ROUTING}" \
                --timeout "${TIMEOUT}" \
                > controller.log 2>&1
        else
            # shellcheck disable=SC2086
            "${PY_BIN}" "${repo_dir}/scripts/run_megamoe_ep64.py" \
                --hosts ${HOSTS} \
                --repo "${repo_dir}" \
                --env-file "${ENV_FILE}" \
                --python "${PY_BIN}" \
                --timer "${timer}" \
                --LL 1 \
                --bs ${BS_LIST} \
                --combine-policy "${policy}" \
                --routing "${ROUTING}" \
                --port "${PORT}" \
                --timeout "${TIMEOUT}" \
                > controller.log 2>&1
        fi
    )
    log "Finished arm=${arm} timer=${timer} -> ${run_dir}/controller.log"
}

run_bench() {
    require_hosts
    prepare_worktrees
    for timer in ${TIMERS}; do
        for arm in ${ARMS}; do
            run_one_arm "${arm}" "${timer}"
        done
    done
}

run_summary() {
    "${PY_BIN}" - "${RESULTS_DIR}" "${ARMS}" <<'PY'
import csv
import pathlib
import sys

results_dir = pathlib.Path(sys.argv[1])
arms = sys.argv[2].split()

def load_timer0(arm_dir: pathlib.Path):
    if not arm_dir.is_dir():
        return {}
    runs = sorted(arm_dir.glob("megamoe_ep*_timer0_*"))
    out_dir = runs[-1] if runs else arm_dir
    pct = out_dir / "rank_max_percentiles.csv"
    if not pct.is_file():
        return {}
    data = {}
    with pct.open() as f:
        for idx, row in enumerate(csv.DictReader(f), 1):
            bs = int(row["tokens_per_rank"])
            ranks = int(row["ranks"])
            maxima = None
            ok = 0
            for rk in range(ranks):
                p = out_dir / f"node{rk // 8:02d}" / f"case{idx:03d}_bs{bs}_shared1" / f"rank{rk:04d}_msprof.csv"
                if not p.is_file():
                    continue
                with p.open(newline="") as cf:
                    durs = [float(r["duration_us"]) for r in csv.DictReader(cf)]
                if durs:
                    ok += 1
                    maxima = durs if maxima is None else [max(a, b) for a, b in zip(maxima, durs)]
            mean_us = sum(maxima) / len(maxima) if maxima and ok == ranks else float("nan")
            data[bs] = dict(ok=ok, ranks=ranks, mean=mean_us,
                            p50=float(row["p50_us"]), p95=float(row["p95_us"]), p99=float(row["p99_us"]))
    return data

loaded = {arm: load_timer0(results_dir / f"{arm}-timer0") for arm in arms}
all_bs = sorted({bs for d in loaded.values() for bs in d})
if not all_bs:
    print(f"No timer=0 results found under {results_dir}")
    sys.exit(0)

print("\n=== EP64 timer=0 Rank-Max Summary (us) ===")
hdr = f"{'BS':>5}"
for arm in arms:
    hdr += f" | {arm + ' Mean':>14} {arm + ' P50':>12}"
if "base_auto" in loaded and "cand_auto" in loaded:
    hdr += f" | {'vs base_auto':>14}"
if "base_mte" in loaded and "cand_auto" in loaded:
    hdr += f" | {'vs base_mte':>14}"
print(hdr)
print("-" * len(hdr))
for bs in all_bs:
    line = f"{bs:5d}"
    for arm in arms:
        entry = loaded[arm].get(bs)
        if entry:
            line += f" | {entry['mean']:14.2f} {entry['p50']:12.2f}"
        else:
            line += f" | {'N/A':>14} {'N/A':>12}"
    c = loaded.get("cand_auto", {}).get(bs)
    for ref_name in ("base_auto", "base_mte"):
        if ref_name in loaded and "cand_auto" in loaded:
            r = loaded[ref_name].get(bs)
            if r and c and r["mean"] > 0:
                delta = r["mean"] - c["mean"]
                pct = delta / r["mean"] * 100.0
                line += f" | {delta:+6.2f} ({pct:+5.1f}%)"
            else:
                line += f" | {'N/A':>14}"
    print(line)
PY
}

case "${MODE}" in
    preflight)   run_preflight ;;
    correctness) run_correctness ;;
    bench)       run_bench; run_summary ;;
    summary)     run_summary ;;
    all)         run_preflight; run_correctness; run_bench; run_summary ;;
    *)
        echo "Usage: $0 [all|preflight|correctness|bench|summary]" >&2
        exit 1
        ;;
esac
