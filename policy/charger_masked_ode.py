"""Official ODEImagePolicy with per-step action_mask support for recovery supervision."""
import torch
from torch.nn import functional as F

from ode_policy.policies.ode.ode_image_policy import ODEImagePolicy


class MaskedODEImagePolicy(ODEImagePolicy):
    """Preserve 100% of ODEImagePolicy inference (side_head + grip_ode) while masking compute_loss."""

    def compute_loss(self, batch, return_components=False):
        if "action_mask" not in batch:
            return super().compute_loss(batch, return_components=return_components)

        mask = batch["action_mask"]
        if mask.dtype != torch.bool:
            mask = mask.bool()
        if bool(mask.all()):
            # Use the original reduction order even for large per-step losses.
            return super().compute_loss(batch, return_components=return_components)
        if not bool(mask.any()):
            raise ValueError("MaskedODEImagePolicy received a batch with zero supervised steps")

        nobs = self.normalizer.normalize(batch["obs"])
        nact = self.normalizer["action"].normalize(batch["action"])
        To, Ta = self.n_obs_steps, self.n_action_steps
        c, s = self._condition(nobs)

        a0 = nact[:, To - 1, :self.pose_dim]
        target = nact[:, To:To + Ta, :self.pose_dim]

        if self.training and self.perturb_prob > 0:
            scale, _ = self._pose_norm()
            std = torch.tensor(self.perturb_std, device=a0.device, dtype=a0.dtype) * scale
            on = (torch.rand(a0.shape[0], 1, device=a0.device) < self.perturb_prob).to(a0.dtype)
            delta = torch.randn_like(a0) * std * on
            decay = self.perturb_decay ** torch.arange(
                1, Ta + 1, device=a0.device, dtype=a0.dtype)
            a0 = a0 + delta
            target = target + delta[:, None, :] * decay[None, :, None]

        if self.grip_ode:
            assert To >= 2, "grip_ode needs the previous command (n_obs_steps >= 2)"
            a0 = torch.cat([a0, nact[:, To - 2, self.pose_dim:self.pose_dim + 1]], dim=-1)

        traj, gtraj = self._split_grip(self.integrate(a0, s, c, Ta))
        pose_loss = ((traj - target).square().mean(dim=-1)[mask]).mean() / self.vel_scale ** 2

        if self.grip_ode:
            gtarget = nact[:, To - 1:To - 1 + Ta, self.pose_dim]
            grip_loss = ((gtraj - gtarget).square()[mask]).mean() * (
                self.grip_ode_weight / self.gripper_loss_weight)
        else:
            grip_tgt = (batch["action"][:, To - 1:To - 1 + Ta, self.pose_dim:self.pose_dim + self.n_grippers]
                        > 0).to(traj.dtype)
            grip_loss = F.binary_cross_entropy_with_logits(self._grip_logits(c)[mask], grip_tgt[mask])

        side_loss = traj.new_zeros(())
        if self.side_k:
            rate, logw, mean, width = self._side(a0, s, c)
            sig = rate.cumsum(dim=1) / self.vel_scale + self.spread_min
            err = ((traj - target) / self.vel_scale).detach()
            m = mask.unsqueeze(-1).to(traj.dtype)
            valid_rows = mask.any(dim=1)
            eps1 = -(sig.detach() * err * m).sum(dim=1) / ((sig.detach() ** 2) * m).sum(dim=1).clamp_min(1e-12)
            logp = (-0.5 * ((eps1[:, None] - mean) / width) ** 2 - width.log()).sum(dim=-1)
            amp_nll = (0.5 * (err / sig) ** 2 + sig.log()).mean(dim=-1)[mask].mean()
            mix_nll = -torch.logsumexp(logw + logp, dim=1)[valid_rows].mean()
            side_loss = amp_nll + mix_nll

        total = pose_loss + self.gripper_loss_weight * grip_loss + side_loss
        if return_components:
            return total, dict(joints=pose_loss, gripper=grip_loss, diversity=side_loss)
        return total
