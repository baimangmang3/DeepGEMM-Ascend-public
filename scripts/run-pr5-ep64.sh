#!/usr/bin/env bash
# Run on the .180 Docker host. All eight deepep_test containers must see SHARE.
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
container=${CONTAINER:-deepep_test}
share=${SHARE:-/mnt/share/ep64-flash-region-x}
python=${WORKER_PYTHON:-/usr/local/python3.12.13/bin/python3.12}
envfile=${CANN_ENV:-/usr/local/Ascend/cann/set_env.sh}
port=${PORT:-29930}
hosts=(141.61.54.180 141.61.54.176 141.61.54.172 141.61.54.168 141.61.54.220 141.61.54.216 141.61.54.212 141.61.54.208)
if [[ -n ${SSH_HOSTS_FILE:-} ]]; then mapfile -t hosts < "$SSH_HOSTS_FILE"; fi
[[ ${#hosts[@]} == 8 && $share == /* && -d $share ]]
mkdir -p "$share/pr5"
job=$(mktemp -d "$share/pr5/run-$(date +%m%d%H%M)-XXXXXXXX")
echo "PR5 result: $job/run"
if [[ -n ${DATA_HOSTS_FILE:-} ]]; then cp -- "$DATA_HOSTS_FILE" "$job/hosts"; fi
common=(docker exec "$container")
sshcmd=(ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=8)
on_node() {
    local n=$1 quoted
    shift
    if (( n == 0 )); then "${common[@]}" "$@"; else
        printf -v quoted '%q ' "${common[@]}" "$@"
        "${sshcmd[@]}" -- "${hosts[n]}" "$quoted"
    fi
}
for n in "${!hosts[@]}"; do
    on_node "$n" bash -c 'test -d "$1" && test -x "$2" && test -r "$3"' _ "$job" "$python" "$envfile" ||
        { echo "node $n (${hosts[n]}): check host SSH, container, shared mount, Python and CANN env" >&2; exit 1; }
done
# Stage this checkout once on the shared mount, including its pinned build headers.
src=$job/source
rev=$(git -C "$repo" rev-parse HEAD)
echo "$rev" | tee "$job/commit.txt"
git init -q "$src"
git -C "$src" fetch -q --depth=1 "$repo" "$rev"
git -C "$src" checkout -q --detach FETCH_HEAD
for dep in third-party/deep-jit third-party/magic_enum; do
    pin=$(git -C "$src" rev-parse "HEAD:$dep")
    if [[ -e "$repo/$dep/.git" ]] && git -C "$repo/$dep" cat-file -e "$pin^{commit}" 2>/dev/null; then
        git -C "$repo/$dep" archive "$pin" include | tar -x -C "$src/$dep"
    else
        bash "$src/scripts/megamoe_git.sh" -C "$src" submodule update --init -- "$dep"
    fi
done
docker exec -i "$container" bash -s -- "$src" "$job" "$python" "$envfile" "$port" "${UNION_PORT_ORDER:-}" <<'BUILD'
set -eo pipefail
src=$1 job=$2 py=$3 port=$5 order=$6
source "$4"
site=$("$py" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export LD_LIBRARY_PATH="$site/torch/lib:$site/torch_npu/lib:${LD_LIBRARY_PATH:-}"
if [[ ! -e "$job/hosts" ]]; then
    "$py" -I - > "$job/hosts" <<'PY'
import sys
sys.path.insert(0, '/opt/deepgemm-ep64')
from common import HOSTS, MASTER
print(MASTER, *HOSTS[1:], sep='\n')
PY
fi
mkdir "$job/wheel"
toolchain=$ASCEND_HOME_PATH/tools/hcc/bin/$(uname -m)-target-linux-gnu
if [[ -z ${CXX:-} && -x $toolchain-g++ ]] && ! c++ -std=c++20 -E -x c++ - >/dev/null 2>&1 <<< '#include <format>'; then
    export CXX="$toolchain-g++" CC="$toolchain-gcc"
    if [[ -f /usr/include/elfutils/libdwfl.h ]]; then export CPATH="${CPATH:+$CPATH:}/usr/include"; fi
fi
if ! "${CXX:-c++}" -std=c++20 -E -x c++ - >/dev/null 2>&1 <<< '#include <format>' && [[ -f /deepep-test/ds-timer-build/main-timer/shim_compat/format ]]; then
    export CPATH="/deepep-test/ds-timer-build/main-timer/shim_compat${CPATH:+:$CPATH}"
fi
(cd "$src"; DG_SKIP_BUILD=0 DG_USE_LOCAL_VERSION=0 "$py" -m pip wheel --no-deps --no-build-isolation . -w "$job/wheel") > "$job/build.log" 2>&1 || { tail -40 "$job/build.log"; exit 1; }
cd "$job/wheel"
wheels=(deep_gemm-*.whl)
[[ ${#wheels[@]} == 1 && -f ${wheels[0]} ]]
cp "$job/commit.txt" commit.txt
sha256sum "${wheels[0]}" > wheel.sha256
extra=()
if [[ -n $order ]]; then
    read -ra ports <<< "$order"
    [[ ${#ports[@]} == 8 ]]
    extra=(--union-sync v5 --union-port-order "${ports[@]}")
fi
"$py" -I "$src/tests/run_dispatch_pair_ep64.py" prepare "$job/run" --all-batch-sizes \
    --hosts "$job/hosts" --wheel "$PWD/${wheels[0]}" --port "$port" "${extra[@]}"
BUILD
run_worker() {
    local n=$1 rc
    on_node "$n" bash -c '
        set -eo pipefail
        source "$1"
        py=$2 run=$3 node=$4
        site=$("$py" -c "import sysconfig; print(sysconfig.get_path(\"purelib\"))")
        export LD_LIBRARY_PATH="$site/torch/lib:$site/torch_npu/lib:${LD_LIBRARY_PATH:-}"
        exec "$py" -I -B "$run/run_dispatch_pair_ep64.py" node "$run" "$node" --python "$py" --local-root /deepep-test/dispatch-pair-v4
    ' _ "$envfile" "$python" "$job/run" "$n" || {
        rc=$?
        printf '{"node":%d,"exit_code":%d}\n' "$n" "$rc" >"$job/run/control/abort_launcher_$n.json"
        return "$rc"
    }
}
pids=()
for n in "${!hosts[@]}"; do
    run_worker "$n" >"$job/node$n.log" 2>&1 &
    pids+=($!)
done
rc=0
for n in "${!pids[@]}"; do
    wait "${pids[n]}" || { rc=1; echo "node $n failed: $job/node$n.log" >&2; }
done
(( rc == 0 )) || exit 1
"${common[@]}" "$python" -I -B "$job/run/run_dispatch_pair_ep64.py" audit "$job/run" | tee "$job/summary.json"
