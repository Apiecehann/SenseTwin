#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/sim.sh"
exec python "$@"
