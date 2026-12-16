"""Prepare and run one matched group from the team's 30 Hz collection plan."""
from pathlib import Path
import runpy
import sys

from scripts._cuda_env import ensure_venv_cuda_ld_path

ensure_venv_cuda_ld_path()
root = Path.cwd()
source = root / "geometry"
sys.path[:0] = [str(source), str(root / "depth100")]

import sensetwin.envs.sim2real_bench as bench

bench.__path__.insert(0, str(root / "code/sensetwin/envs/sim2real_bench"))
import group

number, index = map(int, sys.argv[1:])
command = group.command(number, index, 0)
if number == 3:
    sys.path.insert(0, str(root / "d03_y10_2BoQ9Uds"))
    from make_shelves import build
    command[2] = str(source / "D03")
    key = group.key(3, index, 0)
    group.write(source / "D03/pairs.json", {key: group.load("pairs.json")[key]})
    # The same measured row offset must be used for both target tiers.
    build({key: group.load("pairs.json")[key]}, root / "d03_review/v2/hd", source / "D03/models")

sys.argv = [str(source / command[0]), *command[1:]]
runpy.run_path(sys.argv[0], run_name="__main__")
