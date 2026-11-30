"""ACT's training loss, and the two pieces of the CVAE it is computed from.

`kl_divergence` and `reparametrize` are the diagonal Gaussian the latent is drawn from during training, and
`act_loss` is the L1 over the valid action entries plus the weighted KL. The loss is separate from the network
because it is computed over the whole decoder stack rather than over the last layer's row (:mod:`policy.act_network`).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """Returns the KL divergence of a diagonal Gaussian from the standard normal, averaged over the batch.

    Args:
        mu: ``(batch, latent)`` means.
        logvar: ``(batch, latent)`` log-variances.

    Returns:
        A scalar tensor, summed over the latent and averaged over the batch.
    """
    return (-0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())).sum(dim=-1).mean()


def reparametrize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """Draws a latent sample from ``N(mu, exp(logvar))``.

    Args:
        mu: ``(batch, latent)`` means.
        logvar: ``(batch, latent)`` log-variances.

    Returns:
        ``(batch, latent)`` samples.
    """
    return mu + (logvar / 2.0).exp() * torch.randn_like(mu)


def act_loss(
    prediction: torch.Tensor,
    actions: torch.Tensor,
    is_pad: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    *,
    kl_weight: float,
) -> dict[str, torch.Tensor]:
    """Returns ACT's training loss: an L1 over the actions plus a weighted KL.

    The L1 is the mean over the **valid** action entries only, and that normalisation is a deliberate difference from
    the published implementation, which multiplies by the mask and then divides by every entry including the padding.
    Two things follow from doing it properly: a batch's loss does not depend on how much padding it happened to contain,
    and padding cannot change the gradient. Padding only exists at the end of an episode, so the published form makes
    the last frames of every episode - the ones nearest the task's success - the ones with the weakest gradient.

    The rotation channels of an End-Effector dataset are compared as three independent numbers. That is a real
    limitation and not an oversight: the Euclidean distance between two rotation vectors is a lower bound on the angle
    between the rotations and is not the angle, so an EE-trained model's loss is a proxy. A rotation-aware loss belongs
    with the channel kinds in :mod:`export.spaces`, and this is where it would go.

    Args:
        prediction: ``(layers, batch, chunk, action_dim)``, every decoder layer's answer.
        actions: ``(batch, chunk, action_dim)`` the target, in normalised units.
        is_pad: ``(batch, chunk)`` bool, true where the chunk ran past the end of its episode.
        mu: ``(batch, latent)``.
        logvar: ``(batch, latent)``.
        kl_weight: Weight of the KL term [-].

    Returns:
        ``{"loss": ..., "l1": ..., "kl": ...}``, all scalar tensors; the reported numbers are the unweighted L1 and KL.
    """
    valid = (~is_pad).unsqueeze(-1).to(dtype=actions.dtype)
    # The target is one chunk and the prediction is one per decoder layer, so the comparison is broadcast explicitly
    # rather than left to the loss's own broadcasting - which warns, and a warning in a training loop is noise that
    # stops being read.
    per_layer = F.l1_loss(actions.unsqueeze(0).expand_as(prediction), prediction, reduction="none").mean(dim=0)
    entries = valid.sum() * actions.shape[-1]
    l1 = (per_layer * valid).sum() / entries.clamp(min=1.0)
    kl = kl_divergence(mu, logvar)
    return {"loss": l1 + kl_weight * kl, "l1": l1, "kl": kl}
