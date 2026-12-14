# Runner

Runner modules are grouped by one responsibility: argument parsing, camera resolution, trial planning, run setup, environment lifecycle, recording, and export.

`runtime.execution.WaveExecution` is the one control-step state machine. It owns the order from action selection through pre-step capture, environment step, post-step commit, draining, episode adaptation, and completion. Production run, collection, evaluation, and static-plan execution provide mode-specific hooks rather than parallel loops.

`runtime.wave_warnings` answers a wave's static questions — controller budget against horizon, controller reuse across episodes — before a scene is built. `runtime.plan` is the document a run resolves to; nothing above the runner executes it on its own.

Collection and evaluation remain top-level CLI adapters. Their argument parsing, live setup, wave hooks, and artifact writing live in separate modules so the entrypoint only orchestrates a run and owns top-level cleanup.

Sim2Real Bench tasks enter the system through the normal task registry. Their native `BenchmarkEnv` exposes the standard observation, action, reset and episode surfaces, so evaluation uses the same wave engine and model controller as every other task. `--num-envs N` therefore means one batch of N live worlds, not N sequential single-world evaluations. The collector and scripted preview entry points advance that same environment and physics core rather than maintaining separate scene loops.

All three entry points now assign trial `i` the seed `start_seed + i`. Environment-level resets apply that seed directly, so changing wave width does not change a trial's layout.

Post-close PBR finalization returns the audio render report unchanged into the collection summary's `audio.render` field. That report describes the encoded WAV and the energy ledger; runtime does not reinterpret modal work as microphone credit or impose scene-level loudness gates. The explicit Sonic Collide benchmark command owns those acceptance gates and its resource report.

When a run records only selected environments, the runner passes that recording scope to the camera read. The camera selects environments on its own device before copying RGB and depth to host memory, while full-batch policy and sensed paths continue to request the complete camera batch.
