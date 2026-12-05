# Runs

Runs owns run identity, run-directory artefacts, and episode metrics.

Source ownership is `sensetwin/runs/`. `identity.py` records provenance, `directory.py` owns the run directory and its JSON writers, and `metrics.py` aggregates finished episodes. Its only SenseTwin dependency is `sensetwin.paths`, so a run directory can be written and read without the stack.

Incoming connections are run facts supplied by runtime executors and offline tools. Outgoing artefacts are the run directory, identity documents, episode metric rows, and summaries consumed by runtime reports, training, and replay tools.
