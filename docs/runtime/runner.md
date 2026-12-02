# Runner

Runner modules are grouped by one responsibility: argument parsing, camera resolution, trial planning, run setup, environment loop, recording lifecycle, and export.

The first boundary-isolation PR preserves the existing general runner, collection loop, and evaluation loop. A later behavior-convergence PR will introduce one execution loop and explicit seed policies without discarding these interfaces.

All three entry points now assign trial `i` the seed `start_seed + i`. Environment-level resets apply that seed directly, so changing wave width does not change a trial's layout.
