# Design documents

Eleven modules, one document group each. A module whose document is short is the file `docs/NN-name.md`; a longer one is
the directory `docs/NN-name/`, whose `README.md` maps its sections to the files beside it. No file is over 200 lines, so
a question is answered by one short file rather than by a document read end to end.

A document states **what is true now**: what the module owns, its rules and contracts, the measured numbers, the traps it
knows and the limits it measured. It carries no chronology, no command transcripts and no run logs — and no inventory of
what it lacks: a module answers for what it does, and the table below says which module owns a subject. The one absence a
document does state is a thing a reader of this stack would assume exists and this repository abandoned on purpose,
because that is a decision with a reason rather than a hole.

| # | Module | Document | Code |
|---|---|---|---|
| 01 | Dependencies — pins, probe, checks, installer, boot | [01-dependencies](01-dependencies/README.md) | [`deps/`](../deps), [`tools/deps.py`](../tools/deps.py) |
| 02 | Tasks — contract, warp MDP library, observation surface | [02-tasks](02-tasks/README.md) | [`tasks/`](../tasks) |
| 03 | Assets — the local cache and the USD resolver | [03-assets.md](03-assets.md) | [`assets/`](../assets) |
| 04 | Hardware — robot, sensors, cameras, planning, contact | [04-hardware](04-hardware/README.md) | [`hardware/`](../hardware) |
| 05 | Logger — run directories, records, the aggregate | [05-logger.md](05-logger.md) | [`logger/`](../logger) |
| 06 | Control — the action producers a run drives a task with | [06-control](06-control/README.md) | [`control/`](../control) |
| 07 | Visualization — watching a run: viewers, videos, panels, re-projection | [07-visualization](07-visualization/README.md) | [`visualization/`](../visualization) |
| 08 | Runtime — instance config, registry, plan runner, the collection pipeline | [08-runtime](08-runtime/README.md) | [`runtime/`](../runtime) |
| 09 | Policy — the model tier: ACT, Diffusion Policy, training loop, checkpoint | [09-policy](09-policy/README.md) | [`policy/`](../policy) |
| 10 | Export — recorded episodes to a dataset, in three layers | [10-export](10-export/README.md) | [`export/`](../export) |
| 11 | Recording — the one file a run writes, and its readers | [11-recording](11-recording/README.md) | [`recording/`](../recording) |

Reading order: **01** (the seam every module sits on), **02** (the task contract), **04** with **06** (the robot and what
drives it), then **03**, **05**, **07** and **08** (how wide one process runs), **09** (the first model), and **10** with
**11** last — 11 writes the archive, 10 projects it into a dataset. The three stages:
`tools/run_task.py --export` (collect), `tools/train_task.py` (train), `tools/run_task.py --checkpoint` (evaluate).

Two words are kept apart on purpose: a **controller** (06) is what a run steps an environment with, and a **policy**
(09) is a model. The observation group named `policy` keeps the word, because it is a policy's input.

## What each module owns

One module owns one question. A document states facts about **its own** module and *cites* the owner for a fact about
another, so a statement has one home and a change lands once.

| # | Owns |
|---|---|
| 01 | the declaration, the probe, the checks, the installer, boot, and the capability set a task may require — and the config mechanism: what a schema is declared as, and the file that sets one |
| 02 | the MDP: the task contract, the terms, the observation surface (the camera observation group included), actions, rewards, terminations, success, the manifest — and **the appearance a run draws**: the light rig and the per-object paint, and what an episode may vary about them |
| 03 | the declared file set, the cache, USD paths, the derived model cache |
| 04 | the robot, its kinematics and IK, the planner, the sensors — and a **camera in full**: the mount, the lens, the renderer its sensor renders with, the appearance that renderer draws (its light rig and the per-shape paint), what a frame *is* (kinds, layout, units), how one is read, and the file that states which of them a run carries |
| 05 | the run directory contract, the per-episode record, the aggregate |
| 06 | the action producers a run steps an environment with |
| 07 | **watching**: the viewer backends, the videos derived from a recording, the state-drawn panel, the re-projection of a recorded frame, debug draw |
| 08 | how wide one process runs: the instance config, the registry, the plan, the wave runner — and the pipeline that chains several runs into one study's artefact |
| 09 | the model tier: the observation keys a model is handed, the sensed arrays it reads beside them, the chunk it answers, the wrapper that makes it a controller, the checkpoint, and the models themselves — ACT and Diffusion Policy |
| 10 | a run's episodes as a training dataset: space x representation x format |
| 11 | the one file a run writes, and everything that reads it: the schema, the recorder, the reader |

The boundary a reader has got wrong before, so it is stated twice: **a camera is hardware and a viewer is
visualization.** Everything a camera *is* — mount, lens, the ray grid the tracer is given, the renderer, the buffers and
units of a frame, what a read costs — is 04; what a person *watches* — a live backend, an mp4 derived from a recording,
the state-drawn panel, a re-projection — is 07. They meet at a frame the sensor produced, which **02** turns into an
observation when a task says so (`tasks.cfg.SensorsCfg.observe`) and **11** stores when a run records one. Rule of thumb:
a visualization change alters only what a person looks at; if it changes what physics does, what an observation holds or
what a dataset stores, it belongs to the module that owns that subject.

## Conventions

* One document group per module, in design order. The number is the module number used everywhere else, and it is the
  number in every citation.
* A module's **contract** — a `Protocol` or an `ABC` it publishes, as against an implementation — lives in that
  module's `interfaces.py`, or in an `interfaces/` package at the root if two or more sibling modules depend on it. No
  contract here has ever needed the root package: `tests/test_contracts.py` is the scan.
* **A file stays under 200 lines.** A module past that is the directory `docs/NN-name/`: a `README.md` holding the
  ownership sentence and a section map (`| § | Subject | File |`), then one file per topic, named by its subject.
* Section headings are numbered and stable, because code and tests cite them. Retitle a section when its content
  changes; never renumber it. A section that only disclaimed responsibility may be deleted, and every citation to it is
  re-pointed in the same change.
* A citation names the module and the section: `docs/02-tasks §7c`, `docs/04-hardware §4`. It names no file, so a
  section may move between the files of its module without touching a citation. A fact about another module is **cited,
  not restated**; the exception is a number a reader of *this* document needs to judge this module's own claim.
* A document states the current state of knowledge and is corrected in place when a measurement supersedes an earlier
  one. Every number is given with its unit and the **committed** tool or test that measured it
  (`tools/bench_scale.py`, `tests/hardware/test_lens.py`), so a claim can be re-measured rather than trusted. A run
  directory is **not** citable: `runs/` holds what was run and is not tracked (`.gitignore`), so a number whose measuring
  script was not worth committing carries the method that produced it instead of a path no reader has.
* Repository-wide text checks scan owned Python and Markdown files, including uncommitted sources. They prune virtual
  environments, scratch directories, vendored checkouts, run outputs and caches before descending into them;
  `tests/_repository_files.py` defines the shared boundary for these checks.
* Line length is about 120 characters, except table rows and code blocks.

The pytest runner defaults OpenMP/MKL/OpenBLAS pools to one thread per process
so small CPU training fixtures can share a quota-limited machine. Explicit thread
settings are respected; production training is unaffected (tests/conftest.py).
