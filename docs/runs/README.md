# Runs

Runs owns run identity, run-directory artefacts, and episode metrics.

Source ownership is `sensetwin/runs/`. `identity.py` records provenance, `directory.py` owns the run directory and its JSON writers, and `metrics.py` aggregates finished episodes. The package depends only on the standard library and `sensetwin.paths`; it does not import simulation, environments, learning, or runtime.

Incoming connections are run facts supplied by runtime executors and offline tools. Outgoing artefacts are the run directory, identity documents, episode metric rows, and summaries consumed by runtime reports, training, and replay tools. The former `sensetwin.runtime.runlog` package forwards to this module for compatibility.
