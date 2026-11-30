# 07 Visualization — watching a run, and what a frame is for

Section 8 — what a run's frames and states become, the camera video and the state-drawn frame — is in
[renders.md](renders.md), in its own file because this one reached its line limit; a section number is stated
by the module's README ([README.md](README.md)) and does not move.

## 7. Watching a run, stage by stage

- **While it runs**: `tools/run_task.py --view {none,newton,rerun,viser} [--view-port N]` attaches a backend to the
  run's own process; `--viz` takes a comma-delimited subset of `{newton, rerun, viser}` or `none`, and `--headless` is
  deprecated (forced). The address to open is printed rather than opened, because a run is often started in the
  background. `run.json` records the requested and resolved selection, `is_rendering` and the url
  (`docs/05-logger.md` §1), so a run directory says how it was watched.
- **Afterwards, what it saw**: the frames are in `<run>/recording.rrd` (`docs/11-recording` §4) and the videos are
  derived from it (§8). The recording itself is a rerun file, so `rerun runs/<task>/<run>/recording.rrd` opens the run's
  own rows and frames in the Rerun viewer — the same artefact a dataset is derived from, with no simulator in the path.
- **Afterwards, how it was won or lost**: an evaluation can record diagnostics an analysis reads (`--diagnostics`,
  `docs/11-recording` §8) and the run's statistics are in `metrics.jsonl` and `summary.json`
  (`docs/05-logger.md` §3). **A chart of them is the one thing this module is for that it does not yet do**: they are
  read by a person or a script today.
- **Debug draw** is `--viz`-only: markers reach a viewer that reports `supports_markers()` (§6), and nothing in this
  repository registers one yet.

## 9. What a frame is for

- A rendered frame is **data generation and diagnosis** until a task says otherwise: `tasks.cfg.SensorsCfg.observe`
  names the cameras whose frames enter the MDP, and it is empty by default (`docs/02-tasks` §3.5).
- **Still to write here**: a chart of a run's statistics (§7) — the numbers exist in the run directory and nothing draws
  them; and an unwired debug draw (§6). `tools/render_video.py` draws its panels through its own lens flags rather
  than through the task config's lenses: the config's lenses are what a *run* draws.
- The next step from here is the chart in the bullet above, and then the two camera facts that would make one worth
  plotting: a head mount (`docs/04-hardware` §4) and depth as a second kind on the observation group
  (`docs/02-tasks` §3.5).
