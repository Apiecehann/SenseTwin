## Rules To Follow

The design is in `docs/`: what each module owns, its contracts, the numbers measured for it. This file holds the
working rules only — what to run, what to check, what "done" means. A rule here may be newer than the code that
satisfies it, so when the two disagree the rule is the requirement and the gap is the work. A rule that names no file,
no command and no pass condition is unfinished: finish it rather than restating it.

### Environment

- Run every command in the persistent `newton` context of the context MCP
  (`exec_in_context(name="newton", ...)`). It is one warm shell with `conda activate newton` already done; a `python`
  started outside it is a different environment, and not the one the suite is green in.
- A long job goes to the sibling context `newton-bg` (background), so the `newton` shell stays free for the short
  commands around it.
- Run from the repository root. Every path below is relative to it.
- `README.md` (Quick start) holds the exact invocation of each stage. This file does not restate them.
- `python tools/deps.py --check` is what says the environment still matches the declared set.

### Dependencies

- A dependency is declared in `deps/pins.py` — the imports that prove it, its range, who set the floor and why — **and**
  stated in `docs/01-dependencies/dependencies.md`. Half of that pair is not a change; do both in one commit.
- Check both ends: `python -m pytest tests/deps -q -n 0`, then `python tools/deps.py --check`.
- A package that arrives with another is a `carried` pin: declared, checked, never installed on its own.
- The policy is "as new as possible inside what the stack allows": no free-floating ceiling, and a ceiling where the
  stack already imposes one.

### Documents

- `docs/` states the current design. A bug fix is not design: it lives in the commit and in the regression test that
  would have caught it, not in a document. No chronology, no command transcripts, no run logs.
- A module's document is `docs/NN-name.md`, or the directory `docs/NN-name/` with a `README.md` mapping its sections to
  the files beside it. **A file stays under 200 lines** — check before committing, and split rather than trim:

  ```
  python -c "import pathlib;[print(len(p.read_text(encoding='utf-8').splitlines()),p) for p in pathlib.Path('docs').rglob('*.md') if len(p.read_text(encoding='utf-8').splitlines())>200]"
  ```

- Cite a section, never a file: `docs/02-tasks §7c`. Section numbers are stable — retitle a section when its content
  changes, never renumber it, and re-point every citation when a section goes. Check:
  `python -m pytest tests/test_docs_citations.py -q -n 0`.
- Every number carries its unit and the **committed** tool or test that measured it. A run directory is not citable:
  `runs/` is untracked by design, so a path under it is a file no reader has. Cite the test, or state the method in
  words so a reader can repeat it. Check: `python -m pytest tests/test_run_paths.py -q -n 0`.
- Every reference points at a file git tracks: `git ls-files --error-unmatch <path>` must succeed.
- Before changing a module, read `docs/README.md` (which module owns what) and that module's own document; a new module
  adds its row to that table and a `docs/NN-name.md` in the same commit.
- Write the doc before the code, and update it in the same commit as the module it describes.

### Codes

- Name data, never index it: `data["camera_wrist"]`, not `data[0]`. A name is the contract; a position drifts.
- A tool runs from the root: `python tools/<tool>.py ...`. Each tool has `--help`, which prints every parameter and its
  default and exits 0 — run it before calling the tool done.
- Each tool a user runs also has `examples/<tool>/`: `run.sh` is one invocation with no shell parameters and every
  parameter written out with its value, including defaults; a tool that takes a config has that config passed by relative
  path, named for what it configures — a config **one** tool reads lives in `examples/<tool>/`, a config **several**
  tools read lives in `examples/configs/`, and neither is called `config.yaml`. Runtime variation is an edit to that
  config, not an argument to `run.sh`; where a tool has several pluggable parts, write the typical one's config. If the
  directory is not there yet, the change that next touches that tool creates it.
- Anything that can change is pluggable: a policy (ACT and DP today, pi05 tomorrow), a controller, an encoder, an export
  format. A new implementation is registered and chosen by name, never added as a branch in a caller.
- A contract lives in `interfaces/` at the root iff ≥2 sibling modules depend on it; otherwise in
  `<module>/interfaces.py`. Promoting a local contract to the root is one commit, and it updates a doc.
- Seed from the config's `seed` (`runtime/cfg.py:InstanceCfg`) before anything samples, and let it cover `random`,
  `numpy`, `torch`, CUDA and warp; then reset each environment with its own seed (`runtime/trials.py`), so a trial's
  layout is a function of that seed alone. A test or an example that samples outside this is not reproducible, so a
  green run of it proves nothing.
- A module's tests live in `tests/<module>/`, and a test that crosses modules lives in `tests/integration/`. A rule that
  holds across the whole repository is a scan in `tests/test_<rule>.py` — the section citations, `runs/` paths and
  module boundaries above each have one. The runner is `pytest.ini`: two worker processes, `--dist loadscope`, one
  live simulation per process.
- `thrid-party/` is a read-only checkout of the stack and `runs/` is a tool's output: read either to answer a question,
  never edit one — a change there is untracked and would not survive.
- Everything written to answer a question while working — a probe, a scratch script, a message file, a log — lives in
  `temp/` at the root and nowhere else. It is ignored (`.gitignore`), so a probe cannot be staged by accident and no
  reader is sent to a path that is not there; a measurement that outlives its probe becomes a test or a tool, never a
  file in `temp/`.
- Line endings are LF, and `.gitattributes` is what says so. `text=auto eol=lf` normalises a CRLF write on the
  way in, so an editor that rewrites a file with CRLF cannot turn a one-line edit into a whole-file diff. Check:
  `git ls-files --eol` reports `w/lf` for every tracked file.

### Commits

- Conventional Commits: `<type>(<scope>): <what changed>` — `feat(tools):`, `fix(policy):`, `docs:`, `test(tasks):`.
- One commit is the smallest unit a reviewer can hold in their head; two unrelated changes are two commits.
- A feature commit carries its own smoke tests; a fix commit carries the test that would have caught the bug.
- Commits must not decrease passing tests or introduce a new failure.
- Before committing, in this order:

  1. `python -m pytest tests -q` — compare its tail line with the one before your change: at least as many passing, no
     more failures. It contains this file's own guards: section citations, `runs/` paths, module boundaries. A test that
     builds a real scene is marked `slow` (`pytest.ini`), so `-m "not slow"` runs the cheap subset while iterating.
  2. `git status --short` — only the files this change is about. The probe that found the bug, the scratch script and
     the log are all in `temp/`, which is ignored, so they cannot appear here; the regression test is the part that
     stays.
  3. `git add <path>...` with each path named. Never `git add -A`: it stages scratch and other people's work.
  4. Write the message to a file in `temp/`, then `git commit -F <message-file>`. Bodies are ASCII.
- The message tells the reviewer what changed and why, in the simplest words that do it.

### This File

- Change it only with the user's approval: propose the diff and the reason, then land it.
- Design decisions do not go here; they go in `docs/`, where a reader looks for them.
