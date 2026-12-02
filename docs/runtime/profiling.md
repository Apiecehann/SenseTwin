# Runtime Profiling

`LoopProfile` records host wall time for every control-loop stage and can also record an ordered CUDA event timeline. CUDA events are recorded without synchronization and are resolved together when `timing.json` is written, so normal stages keep their existing host measurements.

The device section attributes queued work to `controller`, `camera_acquisition`, `sensed_acquisition`, `environment_step`, and `archive_and_diagnostics`. When CUDA is unavailable, the same field reports that fact and the run continues with host timing only.
