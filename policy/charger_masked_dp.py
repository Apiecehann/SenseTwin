"""Published Chi et al. 1D-UNet Diffusion Policy (DDIM) with per-step action_mask support."""
import torch
from torch.nn import functional as F
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from einops import rearrange, reduce

from ode_policy.policies.dp.ddim_unet_image_policy import DiffusionUnetImagePolicy


def make_ddim_scheduler(options):
    return DDIMScheduler(
        num_train_timesteps=int(options.get("num_train_timesteps", 100)),
        beta_start=float(options.get("beta_start", 0.0001)),
        beta_end=float(options.get("beta_end", 0.02)),
        beta_schedule=options.get("beta_schedule", "squaredcos_cap_v2"),
        clip_sample=bool(options.get("clip_sample", True)),
        set_alpha_to_one=bool(options.get("set_alpha_to_one", True)),
        steps_offset=int(options.get("steps_offset", 0)),
        prediction_type=options.get("prediction_type", "epsilon"),
    )


class MaskedDiffusionUnetImagePolicy(DiffusionUnetImagePolicy):
    """Preserve 100% of DiffusionUnetImagePolicy DDIM inference while masking excluded steps in loss."""

    def reset(self):
        pass

    def compute_loss(self, batch, return_components=False):
        assert "valid_mask" not in batch
        nobs = self._normalize_obs(batch["obs"])
        nactions = self.normalizer["action"].normalize(batch["action"])
        batch_size = nactions.shape[0]
        horizon = nactions.shape[1]

        local_cond = None
        global_cond = None
        trajectory = nactions
        cond_data = trajectory
        if self.obs_as_global_cond:
            this_nobs = {
                k: v[:, :self.n_obs_steps, ...].reshape(-1, *v.shape[2:])
                for k, v in nobs.items()
            }
            nobs_features = self.obs_encoder(this_nobs)
            global_cond = nobs_features.reshape(batch_size, -1)
        else:
            this_nobs = {
                k: v.reshape(-1, *v.shape[2:])
                for k, v in nobs.items()
            }
            nobs_features = self.obs_encoder(this_nobs)
            nobs_features = nobs_features.reshape(batch_size, horizon, -1)
            cond_data = torch.cat([nactions, nobs_features], dim=-1)
            trajectory = cond_data.detach()

        condition_mask = self.mask_generator(trajectory.shape)
        noise = torch.randn(trajectory.shape, device=trajectory.device, dtype=trajectory.dtype)
        timesteps = torch.randint(
            0,
            self.noise_scheduler.config.num_train_timesteps,
            (batch_size,),
            device=trajectory.device,
        ).long()
        noisy_trajectory = self.noise_scheduler.add_noise(trajectory, noise, timesteps)
        loss_mask = ~condition_mask
        noisy_trajectory[condition_mask] = cond_data[condition_mask]

        pred = self.model(noisy_trajectory, timesteps, local_cond=local_cond, global_cond=global_cond)
        pred_type = self.noise_scheduler.config.prediction_type
        if pred_type == "epsilon":
            target = noise
        elif pred_type == "sample":
            target = trajectory
        else:
            raise ValueError(f"Unsupported prediction type {pred_type}")

        sq_err = F.mse_loss(pred, target, reduction="none")
        if "action_mask" in batch:
            step_mask = batch["action_mask"].bool()
            if not bool(step_mask.any()):
                raise ValueError("MaskedDiffusionUnetImagePolicy received a batch with zero supervised steps")
            full_mask = loss_mask & step_mask.unsqueeze(-1)
        else:
            full_mask = loss_mask

        denom = full_mask.float().sum().clamp_min(1.0)
        loss = (sq_err * full_mask.to(sq_err.dtype)).sum() / denom

        if return_components:
            j_mask = full_mask[..., :7]
            g_mask = full_mask[..., 7:8]
            j_loss = (sq_err[..., :7] * j_mask.to(sq_err.dtype)).sum() / j_mask.float().sum().clamp_min(1.0)
            g_loss = (sq_err[..., 7:8] * g_mask.to(sq_err.dtype)).sum() / g_mask.float().sum().clamp_min(1.0)
            return loss, dict(joints=j_loss, gripper=g_loss)
        return loss
