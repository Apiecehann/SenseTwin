# 09 Policy — frozen SigLIP 2

## 15. SigLIP 2 action conditioning

`policy.siglip2_encoder:FrozenSiglip2` loads the timm SigLIP 2 image tower
`vit_base_patch16_siglip_224.v2_webli`. `pretrained: true` loads its pretrained
weights; `frozen: true` fixes every parameter of its body and keeps it in evaluation
mode when the action policy enters training mode. The body runs under `no_grad`.
The newly initialized spatial projection is part of the trainable action head.

The image tower's patch features are pooled to a 4 by 4 grid, flattened with their
spatial order intact and projected into the action network condition. Mean and
standard deviation are read from the pretrained model metadata by the existing
encoder layer; training and execution share `EncoderBlock.prepare` (§7b).

The remaining policy is Diffusion Policy (§11), trained against recorded absolute
joint targets and the gripper command. No ResNet or language model is constructed.
`tests/policy/test_siglip2_encoder.py` checks that training mode does not reactivate
the frozen body and that its weights do not change during an optimizer step.

The example configurations are in `examples/charger-siglip2/`. They select the indoor
office backdrop (`docs/02-tasks §53`) and two camera views. A run must validate
pretrained loading, finite features, zero trainable body parameters and expert
physical acceptance before fitting the action head.


### 15a. Charger study data partition

The ChargerSocket SigLIP 2 example uses all collected successful expert episodes
for fitting, with `validation_fraction: 0.0`. There is no held-out validation
loss or validation-based checkpoint selection. The existing training loop keeps
the final epoch in this mode and records validation losses as `None` (§8).
Training curves describe the fitting data only.

Task testing uses independent simulator rollouts, with newly sampled layouts
from the same configured position/yaw distribution and disjoint collection/test
seeds. Changing an evaluation seed alone does not randomize a task configuration
that already fixes its initial object pose: the testing runner must sample and
persist each layout. Testing data does not fit normalization or update weights.
