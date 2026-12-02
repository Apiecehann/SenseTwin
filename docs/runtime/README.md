# Runtime

Runtime owns execution orchestration: command-line adaptation, run plans, trial assignment, environment lifecycle, diagnostics, recording adapters, and run logs.

Source ownership is `sensetwin/runtime/`. Runtime may depend on all lower layers and is the only module that coordinates live environments with policies and persistent recordings.

Within runtime, `instance.py` is the public run facade, `wave.py` validates and assembles a wave, `wave_runtime.py` owns the execution state machine, and `record*.py` adapts live state into recording rows.

Read [entry.md](entry.md) for commands and plans, [exit.md](exit.md) for run outcomes, and [runner.md](runner.md) for the runner split.

See [profiling.md](profiling.md) for host and CUDA stage timing.
