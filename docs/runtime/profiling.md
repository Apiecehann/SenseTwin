# Runtime Profiling

`LoopProfile` records host wall time for every control-loop stage and can also record CUDA event timing. Device intervals are drained in fixed-capacity batches, aggregated incrementally, and synchronized only at batch boundaries and the final `timing.json` summary. Host measurements keep their existing meaning.

The optional CUDA ring retains at most `max_segments` event pairs (`4096` by default). Full rings are drained without dropping intervals; `dropped_count` reports records discarded by an independent live trace and remains zero for the normal aggregate path. `max_segments` reports configured capacity, and `retained_segments` reports the final ring size. Event objects are released after each drain rather than accumulating until run completion.

The device section attributes queued work to `controller`, `camera_acquisition`, `sensed_acquisition`, `environment_step`, and `archive_and_diagnostics`. When CUDA is unavailable, the same field reports that fact and the run continues with host timing only. Existing `components_device_s` and host timing fields are unchanged.
