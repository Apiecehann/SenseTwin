# Point-Cloud Capture

Point-cloud capture builds each environment's RGB-D geometry from one sensed snapshot. Per-environment view capture runs in a bounded thread pool; the calling thread then fuses, voxel-downsamples and samples the complete environment batch together.

Input order is the output contract. The collector and live policy consumers receive results ordered by environment index, regardless of worker completion order, and the physics step waits for the complete batch exactly as before.

The default pool has at most four workers and about twice as many submitted tasks as workers. This bounds dense point-cloud retention and avoids submitting every environment at once. Fusion runs in micro-batches of at most 64 environments; view and dense-cloud artefacts are retained only for consumers that need diagnostics or visualization.

FPS retains its existing deterministic seed and coordinates. Compatible clouds are padded with a validity mask and sampled together on the GPU. Each micro-batch uses one packed host-to-device dynamic patch, one device-resident voxel-mean chain, one iterative FPS kernel chain and only the required final point-cloud transfer back to host. Voxel-mean results are not downloaded and uploaded again for sampling. Dense diagnostics and metric voxel volumes request their additional host outputs explicitly; the public capture result and recorded dataset schema are unchanged. `backend='reference'` performs the equivalent CPU path, while the default CUDA path raises on unavailable CUDA or GPU execution failure instead of falling back silently.
