"""UMI-derived diffusion head and deterministic DDIM sampling (policy section 17)."""
import math
import torch
from torch import nn
from diffusers import DDIMScheduler
from policy.umi_reference.conditional_unet1d import ConditionalUnet1D


def range_parameters(values):
    lo, hi = values.amin(0), values.amax(0)
    span = hi - lo
    scale = torch.where(span > 1e-7, 2 / span.clamp_min(1e-7), torch.ones_like(span))
    offset = torch.where(span > 1e-7, -1 - scale * lo, -lo)
    return scale, offset


def learning_rate_multiplier(step, *, warmup, total):
    if step < warmup:
        return step / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return .5 * (1 + math.cos(math.pi * min(1., progress)))


class UmiDiffusionHead(nn.Module):
    def __init__(self, config, normalizer):
        super().__init__()
        self.config = config
        self.projectors = nn.ModuleList([
            nn.Linear(config['feature_dim'], config['projection_dim'])
            for _ in config['cameras']])
        dim = config['history_frames'] * (
            len(config['cameras']) * config['projection_dim'] + config['state_dim'])
        self.model = ConditionalUnet1D(
            input_dim=config['action_dim'], global_cond_dim=dim,
            diffusion_step_embed_dim=config['diffusion_step_embed_dim'],
            down_dims=config['down_dims'], kernel_size=config['kernel_size'],
            n_groups=config['n_groups'], cond_predict_scale=True)
        for name, value in normalizer.items():
            self.register_buffer(name, torch.as_tensor(value, dtype=torch.float32))
        self.scheduler = DDIMScheduler(
            num_train_timesteps=config['diffusion_steps'],
            beta_start=.0001, beta_end=.02, beta_schedule='squaredcos_cap_v2',
            clip_sample=True, set_alpha_to_one=True, steps_offset=0,
            prediction_type='epsilon', timestep_spacing='leading')

    def condition(self, features, states):
        parts = [projector(features[:, :, i]) for i, projector in enumerate(self.projectors)]
        parts.append(states * self.state_scale + self.state_offset)
        return torch.cat(parts, dim=-1).flatten(1)

    def loss(self, features, states, actions):
        normalized = actions * self.action_scale + self.action_offset
        noise = torch.randn_like(normalized)
        perturbed = noise + self.config['input_perturbation'] * torch.randn_like(noise)
        steps = torch.randint(self.config['diffusion_steps'], (len(actions),), device=actions.device)
        noisy = self.scheduler.add_noise(normalized, perturbed, steps)
        predicted = self.model(noisy, steps, global_cond=self.condition(features, states))
        return nn.functional.mse_loss(predicted, noise)

    @torch.no_grad()
    def sample(self, features, states, generator=None):
        condition = self.condition(features, states)
        sample = torch.randn(
            (len(features), self.config['horizon'], self.config['action_dim']),
            device=features.device, generator=generator)
        self.scheduler.set_timesteps(self.config['inference_steps'], device=features.device)
        for step in self.scheduler.timesteps:
            residual = self.model(sample, step, global_cond=condition)
            sample = self.scheduler.step(residual, step, sample, eta=0.).prev_sample
        return (sample - self.action_offset) / self.action_scale


HEAD_BUILDERS = {'siglip2_umi_dp': UmiDiffusionHead}


def build_head(config, normalizer):
    return HEAD_BUILDERS[config['model']](config, normalizer)
