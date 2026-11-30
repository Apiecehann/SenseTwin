# 09 Policy - UMI-derived ChargerSocket training

## 17. Frozen visual features and UMI diffusion training

The independent tools `tools/train_umi_dp.py` and `tools/eval_umi_dp.py`
use the `siglip2_umi_dp` implementation registered in `policy/umi_dp.py`.
They preserve the existing DP pilot/checkpoint format and its historical outputs.
The U-Net, its convolution blocks, time embedding and EMA update are adapted from
the user-provided UMI archive under its MIT license in `policy/umi_reference/`.
Its provenance records the archive and individual source hashes.

SigLIP 2 is pretrained, kept in evaluation mode and excluded from optimization.
A single immutable body extracts both camera views using shared
`policy.images.image_tensor` preprocessing. Its ordered patch grid is pooled
to 4 by 4 cells. Features are cached before training; only the per-camera spatial
projections and conditional U-Net are updated. The body hash and preprocessing
metadata accompany the cache and checkpoint.

Each sample uses three observations ending at time t and sixteen absolute joint
target actions starting at t. History repeats the initial frame at an episode
boundary; action windows stay entirely within one episode. The first adaptation
uses consecutive simulator observations; the archive's sparse [3,30] history
requires a separate temporal comparison. Execution replans after eight actions
while updating observation history every simulator step.

All fifty new physically successful episodes are training data. No validation
set is created, no validation loss is measured, and no checkpoint is selected
using test results. State/action per-channel range normalization is fitted on
training data only; constant channels use unit scale and a centering offset.
Image statistics belong to the pretrained SigLIP 2 body.

Training uses AdamW, a linear warmup followed by cosine decay, and UMI's EMA.
The UMI noise input perturbation is retained. Diffusers DDIMScheduler supplies
the cosine noise schedule and deterministic inference ladder. Training logs
record optimizer updates, learning rate, noise loss, and periodic action errors
in degrees plus gripper units. The final EMA checkpoint is used for testing.
Testing samples/persists each plug layout from independent seeds and the same
configured position/yaw distribution. Simulation success and recorded videos
measure performance; a decreasing training loss alone does not establish it.

The training tool supports bounded smoke runs, atomic checkpoints and resumption.
The example `examples/charger-siglip2-umi/run.sh` states the production invocation.

`tools/charger_umi.py` verifies the complete successful dataset, runs training,
then tests the final EMA checkpoint over five independent layouts and exports
separate scene/wrist videos. A pipeline lock prevents duplicate orchestration.


### 17a. Sequential continuation with and without input perturbation

An `initialize_from` training checkpoint starts a new recorded phase while
preserving raw model weights, EMA weights/age and optionally AdamW moments.
Architecture, normalization and frozen-feature identity are verified before
loading. The new phase starts its own nonzero learning-rate schedule because
the completed cosine schedule ended at zero. Phase-local and cumulative epoch
and update counts are recorded separately. `--resume` still restores the exact
same phase including its scheduler and random states.

`feature_cache` can reference an existing immutable cache; it is validated
against the same source dataset and camera/encoder identity. The staged example
first continues with input perturbation 0.1, then initializes the no-perturbation
phase from that endpoint. Each fixed epoch budget runs fully, records its own
losses and tests five identical independent layouts. Both MSE noise conditions
are measured on fixed training windows at each endpoint; these are training
diagnostics, not a validation set or a checkpoint-selection rule.

### 17b. Cached image augmentation with a frozen body

The augmented example keeps SigLIP 2 frozen and trains the same spatial projections
and U-Net from scratch. Its feature cache holds the original image plus a configured
number of crop/color variants. One transform is fixed per episode, camera and
variant so history frames remain temporally consistent. A training window selects
one variant for its entire history. State/action labels and normalization are
unchanged. This is a finite augmentation cache, not fresh pixel augmentation on
every optimizer update; variant zero is used for action reconstruction diagnostics.

The augmented cache signature includes augmentation settings and image-processing
source hashes. Episode completion markers bind to that signature, preventing
partially cached variants from different preprocessing versions being combined.
The frozen encoder hash is checked before and after extraction; the body is
discarded before the head optimizer is built.

The checkpoint's optional image_transport describes live-camera encoding.
For JPEG-recorded demonstrations, execution performs the same single JPEG
encode/decode at the recording quality before storing observation history.
Training images have already been decoded from the recording and are not
encoded a second time. Legacy checkpoints without image_transport retain their
original behavior. Image normalization still uses SigLIP's pretrained statistics.

All fifty episodes remain training data. A fixed epoch budget selects the final
EMA model; physical rollouts and scene/wrist videos assess task behavior.

### 17c. Training curves

With tensorboard enabled in the training configuration, the trainer writes
TensorBoard events below the run output in tensorboard/. train/noise_mse
records every optimizer update; train/epoch_noise_mse is the sample-weighted
mean of the epoch, and train/learning_rate is the rate used for that update.
All scalar x axes count optimizer updates. Run configuration text identifies
the input perturbation, batch size and epoch budget; different perturbation
settings must not be interpreted as directly comparable loss scales.
Events flush during training and on normal/error exit. Resumption purges events
after the restored checkpoint so rolled-back updates are not duplicated.
The existing JSONL and epoch history remain available without TensorBoard.
