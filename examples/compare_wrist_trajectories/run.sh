#!/bin/sh
set -eu
/root/gpufree-data/dzh/.venv/bin/python -u tools/compare_wrist_trajectories.py --comparison /root/gpufree-data/dzh/videos/charger-trajectory-comparison/clean200-seed20362114/comparison.json --scale 3
