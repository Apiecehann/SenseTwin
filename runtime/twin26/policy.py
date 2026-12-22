"""Pinned DP construction, normalization and EMA updates."""
import copy
import torch
from encoders import Fusion
from paths import upstream


def build(cfg,state,action):
    repo = upstream()
    from diffusers import DDPMScheduler
    from diffusion_policy.policy.diffusion_unet_image_policy import DiffusionUnetImagePolicy
    from diffusion_policy.model.common.normalizer import LinearNormalizer,SingleFieldLinearNormalizer
    from omegaconf import OmegaConf

    conf = OmegaConf.load(repo/'diffusion_policy/config/train_diffusion_unet_image_pretrained_workspace.yaml')
    p = conf.policy
    if (conf.horizon,conf.n_action_steps,conf.n_obs_steps,p.num_inference_steps,conf.obs_as_global_cond)!=(16,8,2,100,True):
        raise ValueError('Upstream recipe changed')
    sched = DDPMScheduler(**{k:v for k,v in p.noise_scheduler.items() if k!='_target_'})
    # Head shapes consume different numbers of draws. Hold DP initialization fixed.
    with torch.random.fork_rng(devices=[]):
        enc = Fusion(cfg)
    shape = {'action':{'shape':[cfg['dim']]}}
    model = DiffusionUnetImagePolicy(
        shape_meta=shape, noise_scheduler=sched, obs_encoder=enc, horizon=conf.horizon,
        n_action_steps=conf.n_action_steps, n_obs_steps=conf.n_obs_steps,
        num_inference_steps=p.num_inference_steps, obs_as_global_cond=conf.obs_as_global_cond,
        diffusion_step_embed_dim=p.diffusion_step_embed_dim, down_dims=list(p.down_dims),
        kernel_size=p.kernel_size, n_groups=p.n_groups, cond_predict_scale=p.cond_predict_scale)
    norm = LinearNormalizer()
    norm.fit(dict(state=state,action=action),mode='limits')
    for key in sorted(enc.keys-{'state'}):
        norm[key] = SingleFieldLinearNormalizer.create_identity()
    model.set_normalizer(norm)
    return model.cuda()


def optimizer(model):
    from diffusion_policy.model.diffusion.ema_model import EMAModel
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                            lr=1e-4,betas=(.95,.999),weight_decay=1e-6,fused=True)
    return opt,EMAModel(copy.deepcopy(model),power=.75)


@torch.no_grad()
def actions(model,obs):
    """Full 8-step prediction. Only the benchmark executor owns prefix replay."""
    if model.training:
        raise ValueError('Use EMA eval model')
    y = model.predict_action(obs)['action']
    stats = model.normalizer['action'].get_input_stats()
    y = torch.where(stats['min']==stats['max'],stats['min'],y)
    if y.shape!=(obs['state'].shape[0],8,stats['min'].numel()) or not torch.isfinite(y).all():
        raise ValueError('Invalid action chunk')
    return y
