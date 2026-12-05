#!/usr/bin/env bash
set -euo pipefail
scripts=$(cd -- "$(dirname -- "$0")" && pwd)
# --revision 固定候选 SHA；避免验证时 pull 漂移到另一份代码。
revision=""
proxy=""
args=()
while (($#)); do
    case "$1" in
        -h|--help)
            echo '入口选项：--revision <完整 SHA> 固定当前 HEAD 并跳过 pull；默认 pull --ff-only。'
            python3 "$scripts/run_megamoe_ep64.py" --help
            exit 0 ;;
        --revision) revision=$2; shift 2 ;;
        --git-proxy) proxy=$2; args+=("$1" "$2"); shift 2 ;;
        *) args+=("$1"); shift ;;
    esac
done
if [[ -n $revision ]]; then
    actual=$(git -C "$scripts/.." rev-parse HEAD)
    [[ $actual == "$revision" ]] || { echo "HEAD does not match --revision" >&2; exit 1; }
else
    bash "$scripts/megamoe_git.sh" --proxy "$proxy" -C "$scripts/.." pull --ff-only
fi
set -- "${args[@]}"
exec bash -lc 'exec python3 "$@"' megamoe-ep64 "$scripts/run_megamoe_ep64.py" "$@"
