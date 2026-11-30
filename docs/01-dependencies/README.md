# 01 Dependencies — pins, probe, checks, installer, boot

Code: [`deps/`](../../deps), [`tools/deps.py`](../../tools/deps.py)

Owns the seam between this framework and the Isaac Lab x Newton stack: what is declared as needed and why, what the
machine actually has, the nine checks that compare the two, the installer that repairs the difference, and the boot
that runs all four in order and publishes what a task may therefore assume.
Depends on `docs/08-runtime.md`.

| § | Subject | File |
|---|---|---|
| 1 | Where this module sits | [runtime.md](runtime.md) |
| 2 | The runtime we target (decided, not configurable) | [runtime.md](runtime.md) |
| 3 | The runtime slice, determinism and device | [runtime.md](runtime.md) |
| 4 | State, traps and limits | [api.md](api.md) |
| 5 | Public API and the config mechanism | [api.md](api.md) |
| 6 | Verifier result codes (implemented) | [api.md](api.md) |
| 7 | Package layout, tests and the tools | [layout.md](layout.md) |
| 8 | Interfaces to the other modules | [layout.md](layout.md) |
| 9 | The declared dependency set, and the version policy | [dependencies.md](dependencies.md) |
| 9.8, 9.9, 9.10 | Optional offline audio, inspection and liquid dependencies | [offline-tools.md](offline-tools.md) |
| 10 | The minimal set: what we declare, and what merely arrives | [minimal-set.md](minimal-set.md) |
| 11 | The rendering paths, and what a machine chooses to install | [paths.md](paths.md) |
| 12 | The window a scene build records its graph in | [capture.md](capture.md) |
| 13 | One process per worker, and which failure started the chain | [suite.md](suite.md) |
| 14 | Contact refresh within solver substeps | [contact-substeps.md](contact-substeps.md) |
| 15 | Exact versions for reproduction | [reproduction.md](reproduction.md) |
| 16 | Model conversion and the OpenUSD binary boundary | [converters.md](converters.md) |
