"""Runtime adapter that observes every step and executes eight actions per replan."""
from collections import deque
import torch
from policy.actions import in_channel
from policy.umi_dp import build_head
from policy.umi_vision import FrozenSpatialVision
from policy.umi_images import recording_compatible_frames


class UmiDiffusionController:
    resets_per_environment = True

    def __init__(self, checkpoint, device='cuda:0'):
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        payload = torch.load(checkpoint, map_location=device, weights_only=True)
        assert payload['format'] == 'siglip2-umi-dp-v1'
        self.config = payload['config']
        self.model = build_head(self.config, payload['normalizer']).to(device).eval()
        self.model.load_state_dict(payload['model'])
        self.vision = FrozenSpatialVision(self.config['vision_model']).to(device).eval()
        assert self.vision.fingerprint() == payload['encoder_sha256'], 'Pretrained encoder hash mismatch'
        self.history = deque(maxlen=self.config['history_frames'])
        self.queue = deque()
        self.generator = torch.Generator(device=device).manual_seed(self.config['seed'])

    def reset(self, env_ids=None):
        self.history.clear()
        self.queue.clear()

    @torch.no_grad()
    def act(self, env):
        assert env.num_envs == 1, 'This evaluation adapter executes independent single-environment trials'
        camera_spec = next(g for g in env.spec.observations.groups if g.name == 'camera')
        height, width = camera_spec.image_shape
        views = tuple(str(view) for view in camera_spec.terms)
        frames = env.observation_manager.compute_group('camera').reshape(1, len(views), height, width, 3)
        positions = [views.index(camera) for camera in self.config['cameras']]
        frames = recording_compatible_frames(frames[:, positions].clone(), self.config.get('image_transport'))
        state = env.observation_manager.compute_group('policy').clone()
        assert state.shape[-1] == self.config['state_dim']
        self.history.append((frames, state))
        if not self.queue:
            history = list(self.history)
            while len(history) < self.config['history_frames']:
                history.insert(0, history[0])
            images = torch.stack([row[0] for row in history], dim=1)
            states = torch.stack([row[1] for row in history], dim=1)
            features = self.vision(images.flatten(0, 2)).reshape(
                1, self.config['history_frames'], len(positions), -1)
            prediction = self.model.sample(features, states, self.generator)
            self.queue.extend(prediction[0, :self.config['execute_steps']].unbind(0))
        return in_channel(self.queue.popleft()[None], env, space='joint', representation='absolute')
