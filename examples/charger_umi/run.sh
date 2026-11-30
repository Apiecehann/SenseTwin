#!/bin/sh
set -eu
.venv/bin/python -u tools/charger_umi.py --config examples/charger-siglip2-umi/training.yml --no-resume
