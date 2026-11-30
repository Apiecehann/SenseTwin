# 10 Export — recorded episodes to a dataset, in three layers

Code: [`export/`](../../export)

Owns turning a run's episodes into a training dataset: the **space** an action is expressed in, the **representation**
it is written relative to, and the **file** it lands in, as three independent layers that combine freely. State:
implemented, 18 combinations, numpy-only in the three layers. Depends on `docs/02-tasks`, `docs/04-hardware`,
`docs/05-logger.md`, `docs/08-runtime.md`.

| § | Subject | File |
|---|---|---|
| 1 | Three layers, chosen independently | [layers.md](layers.md) |
| 2 | The episode container | [layers.md](layers.md) |
| 3 | Layer 1 — the space | [layers.md](layers.md) |
| 4 | Layer 2 — the representation | [formats.md](formats.md) |
| 5 | Layer 3 — the file formats | [formats.md](formats.md) |
| 6 | Recording: where the arrays come from | [source.md](source.md) |
| 6a | Forward kinematics on a scratch state | [source.md](source.md) |
| 6b | The observation, and why a dataset without one is untrainable | [source.md](source.md) |
| 7 | Reading it back | [source.md](source.md) |
| 8 | Dataset limits | [limits.md](limits.md) |
| 9 | One file states the three layers: the export config | [config.md](config.md) |
