"""Module 09 — Policy: model policies.

A policy here is a **model** — ACT, Diffusion Policy, pi0.5, a VLA: weights, an observation contract and an action
chunk. It is not what a run steps an environment with; that is a controller (:mod:`control`), and a model reaches the
runtime by being wrapped in :class:`~policy.adapter.ModelController`, which
reads the observation groups the model was built for and predicts a chunk;
:class:`~policy.chunk_execution.ActionPrefixExecutor` executes its first ``N``
steps before the next prediction.

**The local models are trained here.** :class:`~policy.act.ACTPolicy` is a conditional VAE over the demonstrated action chunk, with a
transformer that answers one observation with ``chunk_size`` actions in one forward pass;
:class:`~policy.diffusion.DiffusionPolicy` learns the noise a demonstrated chunk was corrupted with and answers one
observation by denoising noise back into a chunk over a ladder of steps, through a **denoiser** the configuration names —
the published convolutional U-Net, which is the default, or a transformer over the action horizon
(:mod:`policy.denoisers`, `docs/09-policy` §11c). Both are trained by :func:`~policy.train.fit` on a dataset that
:mod:`export` wrote — the loop is one loop and the model is what says what its loss is made of
(:class:`~policy.interfaces.TrainablePolicy`) — and a trained one is a single file that
:func:`~policy.checkpoint.load_policy` will refuse to load onto a task, a group list or a camera list it was not trained
for. Pi0.5 is a third strategy backed by an external OpenPI server
(:mod:`policy.pi05`); it has a model declaration and runtime adapter here, but no local weights or trainer.

Two seams carry the study's independent variable - the observation set. The **dataset** records it
(:mod:`export.readers`, `observation.state`), :func:`~policy.data.samples_from` selects it *by name*
(``"policy"`` for a group, ``"privileged.cup_pos_in_base"`` for one term, and ``cameras=("wrist",)`` for pictures), and
:class:`~policy.adapter.ModelController` declares it again at run time. A model's own identity record then holds the
list, so a checkpoint trained on one set is refused by a run that declares another - cameras included.

**How a sensed input's array is read is a second, smaller seam, and it is per input** (:mod:`policy.encoders`): the
default is the torchvision ResNet ACT's own configuration uses, ``timm`` puts any pretrained or random model in its
place, and a user's own block is named as ``module.path:Attribute``. Both models read arrays through it — one encoder per
input, in the form a model's configuration holds (:class:`~policy.encoders.SensorsCfg`) — and each input names the
observation group it arrives in, so a camera is one *kind* of sensor rather than the only one the tier can read
(``docs/09-policy`` §12). A model file's ``sensors.encoders`` is where a run states one — there is no flag for it
(`tools/train_task.py --model-config`).

What both models share as a *policy* — the groups they read, the channels they were trained on, the sensed arrays, one
``act`` that answers a chunk without gradients and one ``reset`` — is :mod:`policy.base`, so a third model is a network,
a loss and a name rather than a third copy of the bookkeeping.

Design: ``docs/09-policy``.
"""

from __future__ import annotations

from sensetwin.learning.policies.act import ACT, ACTConfig, ACTPolicy, act_loss, kl_divergence, reparametrize
from sensetwin.learning.policies.act import BACKBONES
from sensetwin.learning.policies.actions import in_channel
from sensetwin.learning.policies.adapter import ModelController
from sensetwin.learning.policies.base import ModelPolicyBase
from sensetwin.learning.policies.chunk_execution import (
    ACTION_PREFIX,
    ActionPrefixExecutor,
    default_execute_steps,
)
from sensetwin.learning.policies.checkpoint import FORMAT, CheckpointIdentity, CheckpointMismatch, load_checkpoint, load_policy, save_checkpoint
from sensetwin.learning.policies.config_file import MODEL_KEY, SENSORS_KEY, ModelConfigFile, read_model_config
from sensetwin.learning.policies.data import Batch, Frames, Samples, frames_from, samples_from, select_columns
from sensetwin.learning.policies.denoisers import DENOISERS, Denoiser, DenoiserCfg, UNetDenoiser, ViTDenoiser, build_denoiser, denoiser_names, register_denoiser, resolve_denoiser
from sensetwin.learning.policies.diffusion import DIFFUSION_SCHEDULES, DiffusionConfig, DiffusionNet, DiffusionPolicy, GaussianDiffusion, diffusion_betas
from sensetwin.learning.policies.dp3 import DP3Config, DP3Net, DP3Policy
from sensetwin.learning.policies.ode_policy import ODE_SOLVERS, ODEConfig, ODENet, ODEPolicy
from sensetwin.learning.policies.pi05 import (
    PI05Config,
    PI05_MODES,
    OpenPiClientPool,
    OpenPiServerConfig,
    OpenPiTransport,
    Pi05Policy,
    WebSocketOpenPiTransport,
    read_pi05_config,
)
from sensetwin.learning.policies.vla_wam import GatedCrossAttentionBlock, VLAWAMConfig, VLAWAMNet, VLAWAMPolicy
from sensetwin.learning.policies.encoders import CAMERA_GROUP, ENCODERS, EncoderBlock, EncoderCfg, EncoderOutput, ResNetEncoder, SensorsCfg, TimmEncoder, build_encoder, encoder_names, register_encoder, resolve_encoder, sensed_arrays
from sensetwin.learning.policies.images import IMAGENET_MEAN, IMAGENET_STD, image_tensor
from sensetwin.learning.policies.interfaces import ModelPolicy, PolicyConfig, TrainablePolicy, as_action_chunk, observation_vector
from sensetwin.learning.policies.normalize import MIN_STD, Normalizer
from sensetwin.learning.policies.registry import MODEL_BUILDERS, MODEL_CONFIGS, MODEL_POLICIES, REMOTE_MODEL_BUILDERS, Policy, build_model, model_diagnostics, model_name
from sensetwin.learning.policies.train import EpochReport, TrainingReport, evaluate, fit

__all__ = [
    "ACT",
    "ACTION_PREFIX",
    "BACKBONES",
    "CAMERA_GROUP",
    "DENOISERS",
    "DIFFUSION_SCHEDULES",
    "ENCODERS",
    "FORMAT",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "MIN_STD",
    "MODEL_BUILDERS",
    "MODEL_CONFIGS",
    "MODEL_KEY",
    "MODEL_POLICIES",
    "REMOTE_MODEL_BUILDERS",
    "SENSORS_KEY",
    "ACTConfig",
    "ACTPolicy",
    "ActionPrefixExecutor",
    "Batch",
    "CheckpointIdentity",
    "CheckpointMismatch",
    "Denoiser",
    "DenoiserCfg",
    "DiffusionConfig",
    "DiffusionNet",
    "DiffusionPolicy",
    "DP3Config",
    "DP3Net",
    "DP3Policy",
    "ODE_SOLVERS",
    "ODEConfig",
    "ODENet",
    "ODEPolicy",
    "PI05Config",
    "PI05_MODES",
    "OpenPiClientPool",
    "OpenPiServerConfig",
    "OpenPiTransport",
    "Pi05Policy",
    "GatedCrossAttentionBlock",
    "VLAWAMConfig",
    "VLAWAMNet",
    "VLAWAMPolicy",
    "WebSocketOpenPiTransport",
    "EncoderBlock",
    "EncoderCfg",
    "EncoderOutput",
    "EpochReport",
    "Frames",
    "GaussianDiffusion",
    "ModelConfigFile",
    "ModelController",
    "ModelPolicy",
    "ModelPolicyBase",
    "Normalizer",
    "Policy",
    "PolicyConfig",
    "ResNetEncoder",
    "Samples",
    "SensorsCfg",
    "TimmEncoder",
    "TrainablePolicy",
    "TrainingReport",
    "UNetDenoiser",
    "ViTDenoiser",
    "act_loss",
    "as_action_chunk",
    "build_denoiser",
    "build_encoder",
    "build_model",
    "default_execute_steps",
    "denoiser_names",
    "diffusion_betas",
    "encoder_names",
    "evaluate",
    "fit",
    "frames_from",
    "image_tensor",
    "in_channel",
    "kl_divergence",
    "load_checkpoint",
    "load_policy",
    "model_diagnostics",
    "model_name",
    "observation_vector",
    "read_model_config",
    "read_pi05_config",
    "register_denoiser",
    "register_encoder",
    "reparametrize",
    "resolve_denoiser",
    "resolve_encoder",
    "samples_from",
    "save_checkpoint",
    "select_columns",
    "sensed_arrays",
]
