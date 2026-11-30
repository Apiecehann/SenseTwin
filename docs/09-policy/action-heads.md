# 09 Policy — ChargerSocket action heads

## 18. Frozen features and action heads

`policy/charger_action_heads.py` adapts the pinned ODE and FM reference policies
to cached frozen visual features. Training frames are decoded
recordings; live frames undergo one JPEG round trip before history storage.
The default for this checkpoint family is JPEG quality 90, subsampling 0,
matching `recording.recorder_frames`. An explicit `image_transport` overrides
that default. Raw transport is available for controlled comparisons.

ODE's integration starts from measured joints at reset and the preceding
command thereafter, matching its training targets and upstream carried mode.
This does not guarantee recovery when contact prevents command tracking.
Changing that initial condition requires a separate control experiment.

### 18b. Full spatial features and geometric projection

`FrozenSpatialVision` defaults to the historical flattened, four-by-four pooled
representation. Setting `pool_grid: null` retains the complete patch grid in
channel-first form. All prefix tokens, including register tokens, are excluded
using the backbone's `num_prefix_tokens`. The pretrained input size and patch
embedding define the grid, and forward execution verifies its dimensions.
The DINOv3 base example uses 256-pixel square input and 768-by-16-by-16 features.
The encoder stays in evaluation mode with all gradients disabled; its complete
weight fingerprint is checked before/after extraction and during execution.

`spatial_neck: spatial_softmax` selects independent camera necks: a local
convolution, GroupNorm, SiLU and pointwise keypoint logits. A temperature-scaled
softmax over spatial positions gives expected x/y coordinates on a fixed [-1,1]
grid. These continuous coordinates are projected to the configured width and
concatenated with the policy state. This representation makes geometric readout
explicit; it does not by itself guarantee a physical localization accuracy.
The historical linear neck remains the default, with unchanged checkpoint keys.

`tools/cache_charger_features.py` writes a separate float16 spatial cache from
the audited expert HDF5. It reads already-decoded image bytes directly and never
JPEG-encodes them again. Cache signatures bind the source/audit hashes, camera
order, model, grid, preprocessing statistics, code and encoder fingerprint.
Each completed episode has a feature-file hash and an atomic completion marker;
incomplete output can be rebuilt, while mismatched completed data is refused.
The loader memory-maps these arrays and gathers only current training windows
in float16, converting to float32 on the target device.
Training prefetches one observation window batch on a CPU worker into pinned
float16 host memory. It retains sampling order and overlaps host gathering with
GPU work; at most the current and next batch are prepared. Live features undergo
the same float16 rounding for a cache with this storage type. The legacy cache
schema and default pooled outputs remain readable without changing old files.

Tests in `tests/policy/test_charger_spatial.py` cover prefix removal, frozen
weights, legacy projections, monotone spatial coordinates and the absence of
BatchNorm. `tests/policy/test_charger_cache.py` covers cache integrity and window
alignment at episode boundaries.

The hybrid neck shares a local convolution between learned-temperature keypoints
and a four-by-four appearance readout. The two camera readouts remain independent.
The continuous-gripper ODE uses the current condition and measured state to predict
a bounded command at each action step, supervised in raw command units. Arm
integration supports a per-joint bound on the difference between its start target
and measured joint position when a chunk is replanned. This bounds the reference
offset in radians and makes no guarantee about contact force.

## 18a. Training state and continuation

`tools/train_charger_action_head.py` uses AdamW, warmup followed by cosine decay,
and the existing UMI EMA implementation. `total_updates` fixes a new run's
optimizer-step budget; legacy configurations without it retain plateau stopping.
The cosine horizon is the fixed budget, or the minimum epoch budget for legacy
plateau runs; beyond that horizon the configured minimum learning rate applies.
New optimizer instances default to betas (0.95, 0.999) and weight decay 1e-6;
both are configurable. Exact resume restores the optimizer's saved settings.

ODE plateau monitoring uses joints plus its configured gripper weight, excluding
the separately fitted diversity likelihood. The diversity term still participates
in backpropagation. FM monitors the mean velocity loss over all action channels.
These training quantities are not measures of physical insertion success.

Every checkpoint contains inference EMA weights, raw training weights, AdamW,
scheduler, EMA age, random states, batch position and plateau state. `--resume`
requires all of these and continues the same phase and learning-rate trajectory.
`--continue-from` with `--additional-updates` starts a new scheduled phase; it
restores available optimizer/EMA state and records missing legacy state explicitly.
An old weights-only checkpoint is a warm start, never an exact resumption.

`loss.csv` and TensorBoard record total loss, components, monitoring loss,
learning rate and EMA decay by cumulative optimizer update. Model selection does
not use a validation set. Closed-loop task trials determine task performance.

Tests in `tests/policy/test_charger_training.py` check restoration against an
uninterrupted stochastic optimization, and `tests/policy/test_charger_action_heads.py`
check recording-compatible controller inputs and command alignment.

### 18c. Recorded physical evaluation

`tools/score_charger_action_heads.py` compares closed-loop evaluation recordings
by seed. It recomputes both square-envelope legacy geometry and rounded-pin
seating geometry, keeping contact, release, settling and sustained-success
requirements. The recorded entry-history flag remains required for legacy.
It also reports minimum and final horizontal/three-dimensional displacement
from the configured seated object pose in millimetres. The minimum-XY row also records signed height over the goal, support force and rounded-pin fit. Separate minima may
occur at different frames; minimum horizontal error alone is not insertion.
The reported rates use the recorded horizon, which may end on task success.
Parent evaluators serialize through a shared process lock so concurrently
finishing training jobs do not start competing RTX simulator instances.

A success event on the terminal transition can supply the final hold sample for
the predicate used online. The scorer retains the observed consecutive count
and labels this evidence separately from a measured pre-step success row.

### 18d. Recovery demonstrations

The recovery head appends the previous applied arm target minus the measured joint angles to the
proprioceptive history. Each episode starts with a zero residual. Camera features use the same frozen
spatial grids. A per-action supervision mask follows the action time index across each predicted chunk.

Recovery training can require a supervised first action and stop its loss mask at the
first excluded command. Real observation history before an expert takeover stays available.
The optional bounded ODE start uses the same per-joint clamp in training and deployment.
The expert's future arm commands and continuous finger commands remain the targets.

When configured, the state also includes the last applied gripper command and its trailing
mean over the configured history, in raw command units. An episode begins with an open
command as padding. The history advances once per executed action, independently of
replanning. Shorter replans execute a prefix of the trained horizon; a velocity-mode
integrated gripper carries the state at the end of that prefix.

The versioned recovery mask is a per-episode boolean array stored in a separate
NumPy archive. It records the source audit digest and the ordered episode seeds.
Visual feature cache verification continues to use the original HDF5 byte digest.
The masked reference ODE supervises arm, gripper and cumulative-amplitude residual
likelihood over valid steps. Its mixture target excludes residuals from hidden steps.

A scheduled continuation may change the audited training episodes and action-mask sidecar.
The encoder fingerprint, policy architecture and selected head must match. The raw and EMA
normalizers come from the respective parent weights and remain frozen. A new dataset starts
at its first full epoch while optimizer updates retain their global numbering. Exact resume
retains the phase's configuration and data order. The funnel benchmark ranks replanning by
online seating count, final low plug height with open gripper and withdrawn hand, then median
final position error. An exact tie uses the shorter replanning interval.
