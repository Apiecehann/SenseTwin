# 08 Runtime

Code: [`runtime/`](../../runtime), [`tools/run_plan.py`](../../tools/run_plan.py),
[`tools/bench_scale.py`](../../tools/bench_scale.py), [`tools/collect_variants.py`](../../tools/collect_variants.py)

Owns how wide one process runs — the instance config, the task registry, the slot and wave model, the trials a run
runs, the wave runner — and the one place where several of those processes are chained into a study's whole artefact
(§7). It owns **width, resolution, device, seed and viewer**, not what a task is or what a run records. Depends on
`deps/` (its `configclass` symbol), `tasks/cfg.py`, `control/`, `logger/`, `visualization/`.

| § | Subject | File |
|---|---|---|
| 1, 2, 3, 4, 5 | The process, the instance config, the plan and the wave runner | [model.md](model.md) |
| 6 | Trials: a run is a sequence of them, and a trial is a seed | [model.md](model.md) |
| 7 | One collection, several looks, one dataset each: the pipeline file | [pipeline.md](pipeline.md) |
