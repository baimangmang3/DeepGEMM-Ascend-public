#!/usr/bin/env bash
# Apply the cluster proxy to this Git invocation and its submodule children.
proxy=${MEGAMOE_GIT_PROXY-http://141.1.171.5:55667}
if [[ ${1:-} == --proxy ]]; then
    if [[ -n $2 ]]; then proxy=$2; fi
    shift 2
fi
export http_proxy="$proxy"
export https_proxy="$http_proxy"
exec git -c "http.proxy=$http_proxy" "$@"
