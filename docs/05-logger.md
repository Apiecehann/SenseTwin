# Module 05 — Logger

Owns the run directory contract (which artefact is written where, by whom, once), `RunInfo`, the flat per-episode
record with its `success`, the aggregate over finished episodes, and the one-way env→logger seam. State:
implemented, pure stdlib, 14 tests. Depends on `docs/01-dependencies`, `docs/02-tasks`, `docs/03-assets.md`.

## 1. Run directory contract
`RunDir(root, info)` creates `<root>/<task_id>/<UTC %Y%m%d-%H%M%S>[_tag]/` once at the start; one writer per
artefact. `write_json(name, payload)` accepts any name, so this set is a run-loop convention, not a schema.

| File | Written by | Content |
|---|---|---|
| `run.json` | `RunDir.__init__`, then `close()` | Identity keys; `close()` adds `finished_at` |
| `config.json` | run loop, `cfg.to_dict()` | The resolved task config |
| `task_config.json` | run loop, when `--task-config` named one | The file's path, its task and the settings it set |
| `instance.json` | run loop, `instance.as_dict()` | Device, num_envs, seed, physics preset, capture, viewer |
| `assets.json` | run loop, **before** the env is built | Cache status per declared asset set |
| `spec.json` | run loop, **after** the env is built | The parsed spec object that `spec_hash` describes |
| `view.json` | run loop, after the env is built | Requested/resolved visualizers, `is_rendering`, url |
| `plan.json` | the runtime plan runner | The plan it was handed |
| `metrics.jsonl` | `append_metrics()` | One JSON object per finished episode, flushed per record |
| `summary.json` | `close(summary)` | The aggregate plus the run-level numbers in §3 |
| `datasets.json` | run loop, when `--export` named a format | One entry per written dataset: its path, dimensions, channel names and round-trip residual |
| `recording.rrd` | `recording.RunRecorder`, every mode | The run itself: one row per control step per channel, one episode line per finished episode, and the camera frames when the task declared views (`docs/11-recording`) |
| `recording.json` | run loop, after the recording is closed | Its manifest: rows, frames, episodes, successes, claimed and orphan rows, the views, the frame encoding and the file's size |
| `video/<view>.mp4`, `video/panel.mp4`, `video/video.json` | `tools/video_from_recording.py` | A recording turned into what a person watches (`docs/07-visualization` §8) — a *tool's* output, not a run's |
| `policy.json` | run loop, when `--checkpoint` named one | The checkpoint's own identity, config and training summary, beside the run that evaluated it |
| `dataset.json` | `tools/train_task.py` | The dataset's manifest, the split, and the observation columns the model reads |
| `model.json` | `tools/train_task.py` | The architecture and its parameter count |
| `identity.json` | `tools/train_task.py` | The task spec hash, group list and channel names the checkpoint gates on |
| `history.json` | `tools/train_task.py` | One entry per epoch: losses, the maximum gradient norm and the epoch's wall time |
| `offline.json` | `tools/train_task.py` | The held-out action error per channel, in the actions' own units |
| `policy.pt` | `tools/train_task.py` | The trained policy at its **best** validation epoch: weights, architecture, statistics and identity in one file |
| `policy_last.pt` | `tools/train_task.py`, when the run stopped off its best epoch | The same, holding the **final** epoch's weights — a separate file because the best is what the policy is left holding (`docs/09-policy` §9) |
| `camera.json` | `tools/diag_camera.py` | Per view: the pose error (mm, mrad) against the mount, the clear-colour share, distinct colours, the depth range and the centre ray's distance per phase |
| `<view>.mp4`, `<view>_stepNNNN.png` | `tools/diag_camera.py` | The rendered frames themselves, one video per view plus a few stills |
| `stdout.log` | nothing | Documented in `run.py`; **no code writes it** |

`write_json` emits `json.dumps(payload, indent=2, sort_keys=True, default=str)` plus a newline; `close(summary=None)`
writes `summary.json` only when given, closes metrics, re-reads `run.json` to add `finished_at`; `__exit__` closes.

## 2. `RunInfo`
Fields: `task_id: str`, `mode: str`, `seed: int|None`, `num_envs: int|None`, `tag: str`, `extra: dict`; `extra` is
spread **last** and can shadow an identity key. `to_json_dict()` adds `code_revision`, python version, `platform`,
`host` and a UTC `started_at`. `code_revision(repo_root=None)` runs `git describe --always --dirty --tags` at the
repo root with a 10 s timeout; code 0 gives stripped stdout, `OSError`/`SubprocessError` gives `"unknown"`.
A failed or silent git gives `mtime:<max mtime of <root>/*/*.py>`; no `RuntimeFacts` and no `facts.json`.

## 3. Records and the aggregate
`EpisodeRecord(env_id, episode, steps, total_return, success, first_success_step=-1, terminated=False, truncated=False,`
`extra={})` is one flat JSON line: `env_id: int` env index; `episode: int` counter within it from 1; `steps: int` env
steps; `total_return: float` sum of rewards [-]; `success: bool` the **task's latched predicate**, never a return
threshold; `first_success_step: int` the step it latched else `-1`; `terminated`/`truncated: bool` say which end;
`extra: dict` is merged flat by `to_json_dict()`; `steps_to_success` is `first_success_step` when `>= 0`, else `None`.
`MetricsRecorder(expected_episodes=None)`: `records`, `add`/`extend`, `summary()`, and `next_episode_index(env_id)`,
a per-environment counter from 1, not a global one; `summary()` with no records returns a zeroed `MetricsSummary`.
Otherwise `summary()` computes `episodes`, `successes`, `success_rate = successes / episodes` [-], `mean_return` [-]
and `mean_steps` [steps] over all finished episodes, plus `min_steps`, `max_steps` and `mean_steps_to_success` [-]
over **successful** episodes only, `None` when nothing succeeded.
`summary.json` adds `steps`, `wall_s` [s], `steps_per_s` [loop steps/s], `controller`, `task_id`, `complete`.
`steps_per_s` counts loop steps only; environment throughput is `steps × num_envs / wall_s`.
`summary.json["max_steps"]` is the longest episode while `run.json["max_steps"]` is the loop cap.
Raw outcomes are stored per episode and aggregated afterwards, never inside the step loop; the aggregate covers
**finished** episodes only, so `success_rate` 1.0 does not mean every environment finished.

## 4. The env↔logger seam
One way only: the env appends plain dicts to `self.episode_log` and never imports `logger`; the loop drains them.
`_reset_idx` calls `_record_episodes(ids)` **before** `super()._reset_idx(...)`: the last moment live state still
describes the ended episode. It skips ids with 0 steps, reads `_first_success_torch`, `_step_count_torch` and
`_episode_return_torch`, takes `reset_terminated`/`reset_time_outs` via `_flag_at` (`False` if absent), sets
`success = bool(first_success >= 0)`, zeroes the episode return; `step()` adds `out[1]` to `_episode_return_torch`.
`drain_episodes()` returns and clears; the loop pops `env_id` then sets `episode=next_episode_index(env_id)`.
`TaskEnv.task_metrics()` and `MoveCupEnv.evaluate_task()` exist but sit off the loop's path.

## 5. The `tools/run_task.py` loop
Order: the config (from `--task` or `--task-config`, resolved before a run directory exists), `assets_report()` before
the env exists, `RunDir`, `config.json`+`instance.json` (+`task_config.json` when a file was named), `assets.json`, the
env build, `spec.json`+`view.json`, the step loop, then `recording.json`, `summary.json`, and `datasets.json` when
`--export` asked for one. The dataset tree lives *inside* the run directory, and the recording sits at its root, so what
a dataset was made from is the directory it is in (Module 10) and the file everything else is derived from is named by
`run.json`.
Exit codes: `0` success, `1` too few episodes, `2` `AssetCacheError`, `3` usage, spec error, an unreadable config file,
or frames that were asked for and cannot be kept (an explicit `--video` on a task with no camera view, an environment
the run does not have); a `BaseException` handler closes with `{"error": ...}` and re-raises, after closing a recording
that was under way.
`--mode` is `smoke|eval|collect`, and exactly one thing branches on it: whether the cameras' frames join the recording
when `--video`/`--no-video` said nothing (`tools.run_task.records_frames`). The recording itself is written by every
mode, because it is what a run *is*.

## 6. Trackers, and where a frame lives
* Remote trackers (TensorBoard, Weights & Biases) read `metrics.jsonl`; the records are the data.
* **Where a frame lives.** A run keeps the frames it saw in its own recording (`recording.rrd` above,
  `docs/11-recording`), which the LeRobot copy of a dataset carries as `videos/` (`docs/10-export` §5); the
  per-episode records above hold numbers. A camera a task *observes* is an observation group (`docs/02-tasks` §3.5),
  and the frames `tools/diag_camera.py` writes into its own run directory (`mode="camera"`) are the measuring instrument.
