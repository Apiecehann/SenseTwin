"""ACT: a transformer that answers one observation with a chunk of actions, trained as a conditional VAE.

This is the Action Chunking with Transformers architecture (Zhao et al., 2023), which the study uses as its first
model because it is the smallest thing that is honestly a *policy* rather than a controller: it takes an observation,
it answers a fixed-length horizon of actions, and its inference-time cost is a property of that horizon.

The architecture is a CVAE whose latent is inferred from the action chunk **during training only**:

::

    training                                     inference
    ---------                                    ---------
    z ~ q(z | observation, action chunk)         z = 0 (the prior's mean)
      |                                            |
      +--> decoder <-- observation, images          +--> decoder <-- observation, images
             |                                            |
       chunk_size actions                      chunk_size actions (one per query token)

Five things about it are worth stating, because each is a place a reimplementation goes quietly wrong:

* **The chunk is the unit of supervision.** ``chunk_size`` learned query tokens attend to the observation tokens and
  each answers one future action. The model is asked again when its chunk runs out - that replay belongs to
  :class:`policy.adapter.ModelController` and not here.
* **Every decoder layer predicts the chunk.** ``forward`` returns ``(layers, batch, chunk, action_dim)`` and the loss
  covers all of them, which is ACT's published behaviour (the head is applied to the whole intermediate stack, as DETR
  does). Only the **last** layer's row is the model's answer; ``ACTPolicy.act`` takes exactly that, and
  :func:`act_loss` averages the layers rather than summing them so that adding a layer does not change the loss scale.
* **The CVAE encoder is not trained at inference time.** ``z`` is zero, so ``latent_out_proj`` acts as a learned bias
  and the model is deterministic: two calls with the same observation return the same chunk. That is what makes an
  evaluation reproducible.
* **The rotation channels are ordinary channels here.** An End-Effector action's last three channels are a rotation
  vector (``docs/10-export`` §4), and this loss treats them as three numbers, so an EE-trained ACT is a valid
  experiment but not the same statement as a joint-trained one. :func:`act_loss` says what it does and does not model.
* **Images are optional and off by default.** ACT's published configuration is a ResNet-18 over camera frames plus the
  robot state; a camera frame can be an observation group (`docs/02-tasks` §3.5), a dataset carries the frames, and a
  model file's ``sensors.cameras`` selects them — so the vision branch is trained and run, and the *default* is still
  the state-only configuration, which is the same architecture with ``cameras=()``. Both are ACT: a run that trains on
  pictures is the reference configuration and a run that trains on numbers is the control it is measured against.
* **What reads a camera's frames is an *encoder*, and each camera has its own** (:mod:`policy.encoders`). The default is
  the torchvision ResNet this file used to build itself; ``timm`` (pretrained or random) and a user's own block are the
  same contract one registry entry away, and the frames are prepared by the block rather than by the caller — because
  the normalisation statistics are the *weights'* and not the run's (`policy.images`). ``ACTConfig.backbone`` and
  ``pretrained`` remain the default encoder's model and weights, and ``ACTConfig.encoders`` overrides them per camera.

**Not every weight is trained, and the ones that are not are named.** Measured on a state-only model with two encoder
and two decoder layers, `hidden_dim` 64, a 16-step chunk and this task's 27/8 channels, there are **79 parameter
tensors** and five of them never move:

* the **first decoder layer's self-attention** - its input projection, its output projection and its first norm - which
  receive a gradient that is *exactly zero* rather than none. Every query starts at zero, so the layer's values are
  zero, and the gradient of an attention *weight* is the inner product of the loss gradient with the value it mixes:
  identically zero when the values are. DETR has the same property for the same reason, and it does not stop the layer
  being useful - its cross-attention and feed-forward are trained, and every later layer's self-attention sees a
  non-zero input;
* ``is_pad_head``, whose two tensors have ``grad is None``: the output is never read, so autograd never visits them.
  It is kept because it is in the published architecture, and removing it would make a checkpoint's key set not ACT's.

The difference between "a zero gradient" and "no gradient at all" is not pedantry: a test that loops over parameters
calling ``.grad.norm()`` raises on the second kind.

The transformer is a reimplementation of the DETR layers ACT is built from (Carion et al., 2020), written out rather
than imported because ACT needs three things a stock ``torch.nn.Transformer`` does not expose: a positional embedding
added to the queries as well as to the keys, a cross-attention memory built from a *concatenation* of tokens, and the
intermediate decoder outputs. Attribution: the architecture and its hyperparameters are ACT's, the code is this
repository's.

The module is a face over one file per subject — :mod:`policy.act_config` for the configuration a model file is
typed against, :mod:`policy.act_transformer` for DETR's layers, :mod:`policy.act_loss` for the CVAE's loss,
:mod:`policy.act_network` for the network itself and :mod:`policy.act_policy` for it as a model policy — and this
module re-exports all of it, so every name a caller imported from ``policy.act`` is still importable from it.
"""

from __future__ import annotations

__all__ = [
    "ACT",
    "ACTConfig",
    "ACTPolicy",
    "BACKBONES",
    "EncoderCfg",
    "FrozenBatchNorm2d",
    "act_loss",
    "kl_divergence",
    "reparametrize",
]

from sensetwin.learning.policies.act_config import ACTConfig

from sensetwin.learning.policies.act_loss import act_loss, kl_divergence, reparametrize

from sensetwin.learning.policies.act_network import ACT

from sensetwin.learning.policies.act_policy import ACTPolicy

from sensetwin.learning.policies.act_transformer import _Decoder, _DecoderLayer, _Encoder, _EncoderLayer, _Transformer, _sinusoid_table

from sensetwin.learning.policies.base import ModelPolicyBase
from sensetwin.learning.policies.encoders import BACKBONES, EncoderCfg, FrozenBatchNorm2d, SensorsCfg, build_encoder, sensed_arrays
from sensetwin.learning.policies.normalize import Normalizer
