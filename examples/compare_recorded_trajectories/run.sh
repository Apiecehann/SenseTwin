#!/bin/sh
set -eu
/root/gpufree-data/dzh/.venv/bin/python -u tools/compare_recorded_trajectories.py --expert /root/gpufree-data/dzh/runs/charger-trajectory-comparison/expert-matched/OSL-ChargerSocket-Warp-v0/20261117-055329_matched-expert --model /root/gpufree-data/dzh/runs/charger-siglip2-umi-clean-plus200/test/seed-20362114/runs/OSL-ChargerSocket-Warp-v0/20261116-194037_umi-dp-test --output /root/gpufree-data/dzh/videos/charger-trajectory-comparison/clean200-seed20362114
