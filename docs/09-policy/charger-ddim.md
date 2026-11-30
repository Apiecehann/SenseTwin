# 09 Policy — ChargerSocket DDIM pilot

## 14. ChargerSocket pipeline

`tools/charger_ddim.py --config examples/charger-ddim/pipeline.yml` runs the
existing collection, training, checkpoint execution and video tools in sequence.
The model is the existing `dp` policy with deterministic DDIM sampling (§11a).
This pilot does not introduce another denoiser or controller.

The task uses a plain workbench and the Newton Warp RGB camera. Object collision
geometry and physical success remain the ChargerSocket definitions in
`docs/02-tasks §52`. The policy reads the `policy` group and the `scene` RGB view;
privileged measurements remain in recordings for acceptance and diagnostics.

Each demonstration runs in its own process with a recorded seed and configuration.
Small seeded initial charger and socket offsets provide a local pilot distribution.
Only physically successful episodes enter training. Collection stops after the
configured attempt limit and refuses training if its success quota is unmet.
Dataset layout, camera names, control rate and task identity must agree before merge.
Training statistics are fitted by the existing episode-split training tool (§8).

The output directory contains `status.json`, exact child commands, logs, per-attempt
task configurations, the merged HDF5 dataset, training and evaluation run directories,
and videos derived from the evaluation recording. A completed video is an execution
record even when the policy fails; success is taken from the task's physical predicate.
The checkpoint, logs and videos are separate artifacts with their own paths in status.

Configuration controls the demonstration quota, attempt limit, seeds, training budget,
and evaluation count. Model architecture and sampling are in `model.yml`; the task
and camera are in `task.yml`. Resume only reuses successful completed attempts and
a fully written training summary. It never assumes a live or interrupted process
completed. A lock prevents launching the same study twice.

`python tools/charger_ddim.py --help` documents the entry point. Contract checks are
`tests/tools/test_charger_ddim.py`; real collection, training and evaluation are the
pipeline's own subprocesses and do not follow from those CPU checks.


Collection can run independently with `--collect-only`: it stops after the
successful-episode quota and HDF5 merge, before constructing a policy or starting
training or evaluation. The example `examples/charger-experts-50/run.sh` selects
the indoor-office task and dual cameras. Its configuration uses new collection
seeds, charger position jitter of 0.015 m per horizontal axis and yaw jitter of
5 degrees; the socket remains fixed. Failed physical trials do not count toward
the successful demonstration quota. Each attempt retains its sampled layout.
