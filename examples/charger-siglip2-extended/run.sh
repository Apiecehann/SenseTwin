#!/bin/sh
set -eu
.venv/bin/python -u tools/charger_umi_stages.py --config examples/charger-siglip2-extended/plan.yml --no-resume
