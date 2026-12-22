#!/usr/bin/env bash
set -eo pipefail
work5=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export TWIN26_HOME=$(cd "$work5/../../../../.." && pwd)
export OMNI_ROOT="$TWIN26_HOME/assets/tracks/O"
case "$1" in
    1|3) source "$work5/../o01_plate/env.sh" ;;
    2|4|5) source "$work5/../sound_revision/env2.sh" "$1" ;;
    *) return 2 ;;
esac
cd "$work5"
export PYTHONPATH="$work5:$work5/../o03_toast_v1:$PYTHONPATH:$H"
test -f "$H/online_mini.py"
