#!/usr/bin/env bash
set -eo pipefail
source "${SENSETWIN_TX8:-/home/tione/notebook/tx8}/sim/activate.sh"
if [[ $# -lt 1 || $# -gt 2 || $1 == --help ]]; then
    echo "Usage: $0 TASK [CASE]"
    [[ ${1:-} == --help ]] && exit 0
    exit 2
fi
task=$1
case_id=${2:-0}
[[ "$case_id" =~ ^[0-9]+$ ]] || { echo "Expected a nonnegative case index" >&2; exit 2; }
mkdir -p "$S/collections"
dir=$(mktemp -d "$S/collections/pilot-XXXXXX")
echo "Pilot output in $dir/episode"
exec python -B scripts/bench.py collect "$task" --case "$case_id" --out-dir "$dir/episode"
