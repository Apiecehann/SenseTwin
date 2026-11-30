"""Bind the pinned reference control laws to frozen ChargerSocket features."""
import math
from collections import deque

import torch
from torch import nn


FEATURE_DIM = 12288
STATE_DIM = 16
ACTION_DIM = 8
CAMERA_COUNT = 2
RECORDING_TRANSPORT = dict(encoding="jpeg", quality=90, subsampling=0)


class FeatureProjection(nn.Module):
    def __init__(self, width, feature_dim=FEATURE_DIM, camera_count=CAMERA_COUNT, state_dim=STATE_DIM):
        super().__init__()
        self.width = width
        self.state_dim = state_dim
        self.visual = nn.ModuleList(nn.Linear(feature_dim, width) for _ in range(camera_count))

    def output_shape(self):
        return (len(self.visual) * self.width + self.state_dim,)

    def forward(self, obs):
        features = obs["features"]
        projected = [layer(features[:, index]) for index, layer in enumerate(self.visual)]
        return torch.cat([*projected, obs["agent_pos"]], dim=-1)


def make_projection(config, *, pretrained=True):
    from policy.charger_spatial import SpatialFeatureProjection
    if config.get('spatial_neck') == 'unfrozen_dinov3_hybrid':
        from policy.charger_unfrozen_vision import UnfrozenHybridObsEncoder
        return UnfrozenHybridObsEncoder(config, pretrained=pretrained)
    registry = {
        'linear': lambda cfg: FeatureProjection(cfg['projection_dim'], cfg.get('feature_dim', FEATURE_DIM), len(cfg['cameras']), cfg.get('state_dim', STATE_DIM)),
        'spatial_softmax': SpatialFeatureProjection,
        'hybrid_spatial': SpatialFeatureProjection,
        'lite_hybrid_spatial': SpatialFeatureProjection,
    }
    name = config.get('spatial_neck', 'linear')
    if name not in registry:
        raise ValueError(f'Unknown spatial_neck: {name}')
    return registry[name](config)


def make_policy(config, method, states=None, actions=None, *, pretrained_vision=None):
    from ode_policy.policies.fm.fm_dit_image_policy import FlowMatchingDiTImagePolicy
    from ode_policy.policies.ode.ode_image_policy import ODEImagePolicy
    from ode_policy.utils.normalizer import LinearNormalizer, SingleFieldLinearNormalizer

    e2e_vision = config.get("spatial_neck") == "unfrozen_dinov3_hybrid"
    if pretrained_vision is None:
        pretrained_vision = states is not None
    history = config["history_frames"]
    chunk = config["execute_steps"]
    encoder = make_projection(config, pretrained=pretrained_vision)
    obs_meta = {"agent_pos": {"shape": [config.get("state_dim", STATE_DIM)]}}
    if e2e_vision:
        raw_hw = list(config.get("raw_image_size", (240, 320)))
        obs_meta["rgb"] = {"shape": [len(config["cameras"]), raw_hw[0], raw_hw[1], 3]}
    shape = {"action": {"shape": [ACTION_DIM]}, "obs": obs_meta}
    spec = dict(shape_meta=shape, obs_encoder=encoder, n_action_steps=chunk, n_obs_steps=history)
    options = config["heads"][method]["options"]
    if method == "ode":
        policy_type = ODEImagePolicy
        options = dict(options)
        if options.pop('grip_continuous', False):
            from policy.charger_continuous_ode import ContinuousGripperODE
            policy_type = ContinuousGripperODE
        elif config.get('action_mask', False):
            from policy.charger_masked_ode import MaskedODEImagePolicy
            policy_type = MaskedODEImagePolicy
        model = policy_type(**spec, horizon=history + chunk, pose_dim=7, joint_space=True, **options)
    elif method == "dp":
        from policy.charger_masked_dp import MaskedDiffusionUnetImagePolicy, make_ddim_scheduler
        dp_opts = dict(options)
        scheduler = make_ddim_scheduler(dp_opts.pop("scheduler", {}))
        dp_horizon = int(config.get("horizon", 16))
        if dp_horizon % 4 != 0:
            raise ValueError("DiffusionUnetImagePolicy 3-level UNet requires horizon divisible by 4")
        if "down_dims" in dp_opts:
            dp_opts["down_dims"] = tuple(int(x) for x in dp_opts["down_dims"])
        model = MaskedDiffusionUnetImagePolicy(**spec, noise_scheduler=scheduler, horizon=dp_horizon, **dp_opts)
    else:
        model = FlowMatchingDiTImagePolicy(**spec, horizon=history + chunk - 1, **options)
    if states is not None:
        normalizer = LinearNormalizer()
        normalizer.fit({"agent_pos": states, "action": actions})
        normalizer["rgb" if e2e_vision else "features"] = SingleFieldLinearNormalizer.create_identity()
        model.set_normalizer(normalizer)
    return model


def aligned_targets(method, history, commands, absolute, chunk):
    """Align upstream windows to pre-step observation t paired with applied command t."""
    if method == "fm":
        return commands
    # The upstream arm target starts at history and the gripper starts one row earlier.
    # commands starts at t-1. Its first row is the actual previous applied command,
    # or an explicit reset command derived from absolute joints for t=0.
    target = commands.new_zeros((len(commands), history + chunk, ACTION_DIM))
    target[:, history - 1:, :7] = commands[..., :7]
    target[:, history - 2:-1, 7] = commands[..., 7]
    reset = absolute.isfinite().all(dim=-1)
    target[reset, history - 1, :7] = absolute[reset]
    return target


def tracking_state(state, measured, applied):
    residual = torch.zeros_like(measured) if applied is None else applied - measured
    return torch.cat((state, residual), dim=-1)


def gripper_context(prior_commands):
    """Last command and trailing mean, from a history ending before this observation."""
    return torch.stack((prior_commands[..., -1], prior_commands.mean(dim=-1)), dim=-1)


def grip_history_length(config):
    length = config.get("grip_history_frames", 0)
    if type(length) is not int or length < 0:
        raise ValueError("grip_history_frames must be a nonnegative integer")
    if length and config.get("state_dim") != 25:
        raise ValueError("Gripper history requires the 25-channel recovery state")
    if not length and config.get("state_dim") == 25:
        raise ValueError("The 25-channel recovery state requires gripper history")
    return length


def chunk_start(measured, previous, max_joint_lag=None):
    if max_joint_lag is not None and (not math.isfinite(max_joint_lag) or max_joint_lag <= 0):
        raise ValueError("max_joint_lag must be positive and finite, in radians")
    if previous is None:
        return measured
    if max_joint_lag is None:
        return previous
    return measured + (previous - measured).clamp(-max_joint_lag, max_joint_lag)


def apply_grip_hold_latch(grip_states, latched=False, *, close_thresh=-0.8, open_thresh=0.8):
    """Preserve smooth closing ramp until grasped, then clamp at -1.0 until decisive release."""
    out = grip_states.clone()
    flat = out.view(-1)
    state = bool(latched)
    for idx in range(flat.numel()):
        val = float(flat[idx])
        if not state:
            if val <= close_thresh:
                state = True
                flat[idx] = -1.0
        else:
            if val >= open_thresh:
                state = False
                flat[idx] = 1.0
            else:
                flat[idx] = -1.0
    return out, state


class ChargerActionController:
    resets_per_environment = True

    def __init__(self, checkpoint, device, seed, *, ode_discrete_gripper=False, grip_hold_latch=False,
                 image_transport=None, replan_steps=None):
        from policy.umi_vision import FrozenSpatialVision

        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        fmt = payload["format"]
        assert fmt in ("charger-action-head-v1", "charger-action-head-v2-e2e")
        self.e2e_vision = fmt == "charger-action-head-v2-e2e"
        self.config = payload["config"]
        self.image_transport = (image_transport if image_transport is not None else
                                self.config.get("image_transport", RECORDING_TRANSPORT))
        self.method = payload["method"]
        horizon = self.config["execute_steps"]
        self.replan_steps = horizon if replan_steps is None else replan_steps
        if type(self.replan_steps) is not int or not 1 <= self.replan_steps <= horizon:
            raise ValueError("replan_steps must be between one and the trained horizon")
        self.grip_history = deque(maxlen=grip_history_length(self.config))
        self.ode_discrete_gripper = ode_discrete_gripper
        self.grip_hold_latch = bool(grip_hold_latch)
        if self.ode_discrete_gripper and self.grip_hold_latch:
            raise ValueError("Choose at most one of ode_discrete_gripper and grip_hold_latch")
        self.continuous_gripper = self.config.get('heads', {}).get('ode', {}).get('options', {}).get('grip_continuous', False)
        if (ode_discrete_gripper or self.grip_hold_latch) and self.continuous_gripper:
            raise ValueError("The continuous regression checkpoint outputs raw gripper commands")
        if (ode_discrete_gripper or self.grip_hold_latch) and self.method != "ode":
            raise ValueError("Discrete/latched ODE gripper output requires an ODE checkpoint")
        self.model = make_policy(self.config, self.method)
        self.model.load_state_dict(payload["model"])
        self.model.to(device).eval()
        if self.e2e_vision:
            self.vision = None
        else:
            kwargs = {'pool_grid': self.config['pool_grid']} if 'pool_grid' in self.config else {}
            self.vision = FrozenSpatialVision(self.config["vision_model"], **kwargs).to(device).eval()
            assert self.vision.fingerprint() == payload["encoder_sha256"]
            preprocessing = payload.get('vision_preprocessing')
            if preprocessing is not None:
                actual = dict(input_size=list(self.vision.input_size), image_mean=list(self.vision.mean),
                              image_std=list(self.vision.std))
                if actual != preprocessing:
                    raise ValueError('Live vision preprocessing differs from the training cache')
            assert all(not p.requires_grad for p in self.vision.parameters())
        self.history = deque(maxlen=self.config["history_frames"])
        self.actions = deque()
        self.previous_target = None
        self._grip_latched = False
        torch.manual_seed(seed)

    def reset(self, env_ids=None):
        self.grip_history.clear()
        self.history.clear()
        self.actions.clear()
        self.previous_target = None
        self._grip_latched = False
        self.model.reset()

    @torch.no_grad()
    def act(self, env):
        from policy.actions import in_channel
        from policy.umi_images import recording_compatible_frames

        assert env.num_envs == 1
        camera = next(group for group in env.spec.observations.groups if group.name == "camera")
        views = tuple(map(str, camera.terms))
        height, width = camera.image_shape
        frames = env.observation_manager.compute_group("camera").reshape(1, len(views), height, width, 3)
        frames = recording_compatible_frames(
            frames[:, [views.index(k) for k in self.config["cameras"]]].clone(), self.image_transport)
        state = env.observation_manager.compute_group("policy").clone()
        if self.config.get('state_dim', STATE_DIM) in (23, 25):
            robot = env.scene['robot'].data
            ids = list(env.arm_joint_ids)
            measured = robot.joint_pos.torch[:, ids]
            previous_applied = None if self.previous_target is None else robot.joint_pos_target.torch[:, ids]
            state = tracking_state(state, measured, previous_applied)
        if self.grip_history.maxlen:
            if not self.grip_history:
                self.grip_history.extend([state.new_ones(state.shape[0])] * self.grip_history.maxlen)
            context = gripper_context(torch.stack(tuple(self.grip_history), dim=-1))
            state = torch.cat((state, context), dim=-1)
        self.history.append((frames, state))
        if not self.actions:
            rows = [self.history[0]] * (self.history.maxlen - len(self.history)) + list(self.history)
            images = torch.stack([row[0] for row in rows], dim=1)
            if self.e2e_vision:
                obs = {"rgb": images.float(), "agent_pos": torch.stack([row[1] for row in rows], dim=1)}
            else:
                encoded = self.vision(images.flatten(0, 2))
                if self.config.get('cache_dtype') == 'float16':
                    encoded = encoded.to(torch.float16).float()
                features = encoded.reshape(1, len(rows), len(self.config['cameras']), *encoded.shape[1:])
                obs = {"features": features, "agent_pos": torch.stack([row[1] for row in rows], dim=1)}
            if self.method == "ode":
                measured = env.scene["robot"].data.joint_pos.torch[:, list(env.arm_joint_ids)]
                previous = self.previous_target
                if previous is not None and self.config.get('align_ode_start'):
                    previous = env.scene["robot"].data.joint_pos_target.torch[:, list(env.arm_joint_ids)]
                a0 = chunk_start(measured, previous, self.config.get('max_joint_lag'))
                options = {}
                if self.replan_steps < self.config["execute_steps"]:
                    if getattr(self.model, 'side_k', 0) and self.model.side_mode == 'position':
                        raise ValueError("Short ODE replans require a velocity-mode side head")
                    options["n_steps"] = self.replan_steps
                result = self.model.predict_action(obs, a0=a0, eps_center=True, **options)
                chunk = result["action"]
                if "grip_state" in result:
                    if self.grip_hold_latch:
                        latched_g, self._grip_latched = apply_grip_hold_latch(
                            result["grip_state"], self._grip_latched
                        )
                        chunk = torch.cat([chunk[..., :7], latched_g.unsqueeze(-1)], dim=-1)
                    elif not self.ode_discrete_gripper:
                        # ChargerSocket can also use the integrated state as a continuous width command.
                        chunk = torch.cat([chunk[..., :7], result["grip_state"].unsqueeze(-1)], dim=-1)
            else:
                chunk = self.model.predict_action(obs)["action"][:, :self.replan_steps]
            assert chunk.shape == (1, self.replan_steps, ACTION_DIM)
            assert torch.isfinite(chunk).all()
            chunk[..., 7].clamp_(-1, 1)
            self.actions.extend(chunk[0].unbind())
        action = self.actions.popleft()[None]
        if self.grip_history.maxlen:
            self.grip_history.append(action[:, 7])
        self.previous_target = action[:, :7]
        return in_channel(action, env, space="joint", representation="absolute")
