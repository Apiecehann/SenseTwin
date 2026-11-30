#!/bin/sh
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)"
exec .venv/bin/python -u tools/charger_umi.py --config examples/charger-siglip2-umi-aug/training.yml --no-resume
