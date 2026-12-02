# Point-Cloud Capture

Point-cloud capture builds each environment's RGB-D geometry from one sensed snapshot. Per-environment fusion, workspace cropping, voxel downsampling, optional voxelization and FPS sampling are independent, so a bounded thread pool may execute them concurrently.

Input order is the output contract. The collector and live policy consumers receive results ordered by environment index, regardless of worker completion order, and the physics step waits for the complete batch exactly as before.

The default pool has at most four workers and about twice as many submitted tasks as workers. This bounds dense point-cloud retention and avoids submitting every environment at once. Model-ready samples are always returned; view and dense-cloud artefacts are retained only for consumers that need diagnostics or visualization.

FPS retains its existing deterministic seed and coordinates. On this stage the existing FPS implementation may still serialize internally on the default CUDA stream; GPU batch execution belongs to a later change.
