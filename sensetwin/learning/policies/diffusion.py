"""Diffusion Policy: a denoising network that answers an observation with a chunk of actions.

The architecture is Diffusion Policy (Chi et al., 2023) and it is a different *kind* of model from ACT, not a variation
of it. ACT is trained to answer the demonstrated chunk, so its loss is the distance between two chunks and one answered
chunk is one forward pass. This one is trained to predict the **noise** a demonstrated chunk was corrupted with, and its
inference starts from noise and removes it again over a fixed ladder of steps:

::

    training                                     inference (DDIM, eta = 0)
    --------                                     -------------------------
    a ~ dataset                                  x_T ~ N(0, I), from the model's own seed
    eps ~ N(0, I), t ~ U{0..T-1}                 for t = T-1 .. 0:
    a_t = sqrt(abar_t) a + sqrt(1-abar_t) eps      eps_hat = net(x_t, t, observation, frames)
      |                                            x_{t-1} = sqrt(abar_{t-1}) x0_hat + sqrt(1-abar_{t-1}) eps_hat
      +--> net(a_t, t, observation, frames) -> eps_hat
             |
       mean squared error against eps

What that costs is the point of having it: one answered chunk is ``inference_steps`` forward passes of a smaller network
rather than one pass of a bigger one, and the chunk is a *sample* from a distribution of chunks rather than a single
answer. Both are properties of the model, so a run that wants a repeatable number states the seed the sampling starts
from (:attr:`DiffusionConfig.sample_seed`), and a budget is stated in steps.

**The network that answers is a denoiser, and which one is a configuration entry.** A denoiser reads the noisy chunk and
one condition vector — the step, the observation row, and one vector per sensed input — and answers the noise
(:mod:`policy.denoisers`): the published one-dimensional convolutional U-Net, which is the default, or a transformer over
the horizon. The schedule, the ladder, the seed a sample starts from, the observation's own embedding and the encoder each
sensed input is read through belong to *this* model and are the same whichever block is named, so a run that swaps the
denoiser varies how the horizon is mixed and nothing else (`docs/09-policy` §11c).

**The published configuration is the default.** The U-Net's ``down_dims`` (256, 512, 1024) is a ``width`` of 256 at three
levels, ``kernel_size`` 5, ``n_groups`` 8, a 128-wide step embedding, 100 training timesteps and the cosine schedule
(``squaredcos_cap_v2``) are the released values; the two this study changes are the task's: the observation and action
widths and the chunk length (the published configuration predicts 16 steps and replays 8 of them).

Four decisions differ from the published implementation, each for a reason that is stated where it is made:

* **A call is deterministic.** Sampling starts from a draw of a generator the model owns, seeded by
  :attr:`DiffusionConfig.sample_seed`, and DDIM with ``eta = 0`` is deterministic after that, so an answered chunk is a
  function of its observation. The published inference draws from the ambient generator, which makes a recorded number
  depend on how many calls preceded it; for a study whose unit of comparison is one evaluation of one checkpoint, the
  trade is taken and stated — two calls on one observation agree, so a many-sample estimate of the model's own variance
  is not available from a `ModelController`.
* **The loss is masked over the valid rows.** A chunk that runs past the end of its episode is padded and flagged
  (`policy.data`), and both the squared error and its normaliser count only the valid entries, so padding cannot change
  the gradient — the same argument, and the same choice, as :func:`policy.act.act_loss`. The published loop always has a
  full horizon to train on, because it samples its start index with a margin.
* **The chunk estimate is bounded, into the range the demonstrations covered.** The published configuration clips the
  estimated chunk into ``[-1, 1]``, which is the range its min-max normalisation maps the data onto; here the bound is
  the range :meth:`policy.normalize.Normalizer.action_range` states — per-channel minima and maxima of the demonstrated
  actions, in normalised units (:class:`policy.normalize.Normalizer`). It is not a numerical nicety: DDIM's estimate at
  the noisiest rung is divided by ``sqrt(alphas_cumprod)``, about a thousandth of a 100-step schedule, so an unbounded
  estimate is the noise the call started from. Measured on the deterministic-mapping fixture in
  `tests/policy/test_diffusion.py`, where the answer is known exactly: without the bound the sampled chunk is off by
  **33.35** in the actions' own units, with it by **0.41**. A normaliser that states no range — one assembled from a
  mean and a deviation, rather than fitted from a dataset — makes :meth:`DiffusionPolicy.sample` refuse by name.
* **The condition is pooled by a mean, not a spatial softmax.** Each camera's frames are read by the encoder that reads
  them everywhere else in this repository (:mod:`policy.encoders`: one block per camera, named at training time and
  carried by the checkpoint) and its cells are averaged into one vector per camera. The published hybrid encoder's
  spatial-softmax keypoints are not copied: the encoder tier is the seam a run states a camera through (§7b), and a
  second pooling implementation here would be a second answer to what a camera's frames become.

**There is no attention to explain, whichever denoiser is named.** A diffusion model's answer is a chunk, and what the
observation is mixed in by is a FiLM modulation of the condition vector rather than attention to a sequence of
observation tokens; the ``vit`` denoiser does hold attention *inside* it, over the action horizon, and this model still
exposes no ``attention_groups``: a model's diagnostics are a class-level fact read off the checkpoint's model word before
anything is built, so they cannot depend on which block a configuration names (`runtime.diagnostics`), and a run that asks
for ``attention`` on this model is refused by name either way. Adding a channel for a transformer denoiser's own attention
would be a diagnostic feature and not a denoiser variation. :mod:`policy.attribution` needs no such cooperation — it
differentiates the answer with respect to the pixels, through whatever the model does — and works on this model as it
stands.

The module is a face over one file per subject — :mod:`policy.diffusion_config` for the configuration a model file is
typed against, :mod:`policy.diffusion_schedule` for the noise schedule and the sampler's arithmetic,
:mod:`policy.diffusion_network` for the network and the condition it builds, and :mod:`policy.diffusion_policy` for
the model policy — and this module re-exports all of it, so every name a caller imported from ``policy.diffusion`` is
still importable from it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch
from torch import nn

from sensetwin.learning.policies.base import ModelPolicyBase
from sensetwin.learning.policies.denoisers import Denoiser, DenoiserCfg, build_denoiser
from sensetwin.learning.policies.encoders import SensorsCfg, build_encoder, sensed_arrays
from sensetwin.learning.policies.normalize import Normalizer

__all__ = [
    "DIFFUSION_SCHEDULES",
    "DiffusionConfig",
    "DiffusionNet",
    "DiffusionPolicy",
    "GaussianDiffusion",
    "diffusion_betas",
]


from sensetwin.learning.policies.diffusion_config import DiffusionConfig

from sensetwin.learning.policies.diffusion_network import _StepEmbedding, DiffusionNet

from sensetwin.learning.policies.diffusion_policy import DiffusionPolicy

from sensetwin.learning.policies.diffusion_schedule import BETA_CAP, COSINE_SHIFT, DIFFUSION_SCHEDULES, GaussianDiffusion, diffusion_betas
