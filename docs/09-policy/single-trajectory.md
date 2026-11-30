# 09 Policy — single-trajectory diagnostic

## 16. Reproducing one expert trajectory

The single-trajectory example uses the first successful ChargerSocket demonstration
from the existing collection, without modifying or recollecting its data. The input
is its original HDF5 file, including both camera views and the policy state group.

The SigLIP 2 bodies stay pretrained and frozen (§15). The spatial projections and
Diffusion Policy denoiser are initialized and trained using the existing training
entry point (§8). The architecture and 16-action execution chunk remain unchanged.
The diagnostic uses a 20,000-update budget, batch size 16 and no held-out episodes.
Its loss and action reconstruction measurements are training measurements, not
estimates of generalization.

After fitting, frozen-body hashes are compared against the pretrained audit.
Teacher-forced action errors are measured at selected frames of the same episode.
A closed-loop rollout uses the recorded initial layout and collection seed. Its
physical success predicate, not reconstruction loss, determines whether this one
layout was reproduced. Both camera videos are exported separately, including on
physical failure. Passing this diagnostic does not establish performance on new
layouts.

The example is `examples/charger-siglip2-single/run.sh`. Experiment subprocess
commands, logs, stage status, action diagnostics and checkpoints are stored in its
own output directory. Existing multi-trajectory checkpoints remain separate.
