"""Charger arm ODE with a stateless continuous gripper (docs/09-policy §18b)."""
import torch
from torch import nn
from torch.nn import functional as F

from ode_policy.policies.ode.ode_image_policy import ODEImagePolicy


class ContinuousGripperODE(ODEImagePolicy):
    """Use the reference arm integrator and regress raw gripper commands per chunk."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.grip_ode or self.side_k or not self.field_use_s or self.n_grippers != 1:
            raise ValueError("Continuous charger head requires one gripper, measured state and a plain arm ODE")
        hidden = self.grip_head[0].out_features
        self.grip_head[0] = nn.Linear(hidden + self.state_dim, hidden)

    def _gripper(self, condition, state):
        return self.grip_head(torch.cat((condition, state), dim=-1)).tanh()

    def compute_loss(self, batch, return_components=False):
        condition, state = self._condition(self.normalizer.normalize(batch['obs']))
        actions = batch['action']
        arm = self.normalizer['action'].normalize(actions)[..., :self.pose_dim]
        first, length = self.n_obs_steps, self.n_action_steps
        start = arm[:, first - 1]
        target = arm[:, first:first + length]
        if self.training and self.perturb_prob:
            # Keep the reference ODE's decaying start perturbation in normalized arm units.
            scale, _ = self._pose_norm()
            enable = torch.rand_like(start[:, :1]) < self.perturb_prob
            delta = torch.randn_like(start) * start.new_tensor(self.perturb_std) * scale * enable
            decay = self.perturb_decay ** torch.arange(1, length + 1, device=start.device)
            start = start + delta
            target = target + delta[:, None] * decay[None, :, None]
        predicted = self.integrate(start, state, condition, length)
        grip_target = actions[:, first - 1:first - 1 + length, self.pose_dim]
        grip_prediction = self._gripper(condition, state)
        if 'action_mask' in batch:
            mask = batch['action_mask']
            joints = (predicted-target).square().mean(dim=-1)[mask].mean() / self.vel_scale ** 2
            grip = (grip_prediction-grip_target).square()[mask].mean()
        else:
            joints = F.mse_loss(predicted, target) / self.vel_scale ** 2
            grip = F.mse_loss(grip_prediction, grip_target)
        loss = joints + self.gripper_loss_weight * grip
        if return_components:
            return loss, dict(joints=joints, gripper=grip, diversity=loss.new_zeros(()))
        return loss

    @torch.no_grad()
    def predict_action(self, obs_dict, *, a0, eps_center=False, n_steps=None):
        condition, state = self._condition(self._normalize_obs(obs_dict))
        scale, offset = self._pose_norm()
        length = self.n_action_steps if n_steps is None else n_steps
        arm = self.integrate(a0 * scale + offset, state, condition, length)
        action = torch.cat(((arm - offset) / scale, self._gripper(condition, state)[:, :length].unsqueeze(-1)), dim=-1)
        return {"action": action, "action_pred": action}
