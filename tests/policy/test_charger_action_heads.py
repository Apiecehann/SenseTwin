"""Runtime pixels use the recording codec, preserving camera and target alignment."""
import io
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from policy import charger_action_heads as heads


@pytest.mark.parametrize("method", ["ode", "fm"])
@pytest.mark.parametrize("transport", [None, {"encoding": "raw"}])
def test_controller_uses_recording_pixels_once_before_history(tmp_path, monkeypatch, method, transport):
    import policy.umi_vision as vision
    import policy.actions as actions
    from recording.recorder_frames import FramesMixin

    class Head(nn.Module):
        def reset(self):
            pass

        def predict_action(self, obs, **kwargs):
            return dict(action=torch.zeros(1, 2, 8), grip_state=torch.zeros(1, 2))

    class Vision(nn.Module):
        def __init__(self, name):
            super().__init__()

        def fingerprint(self):
            return "frozen"

        def forward(self, images):
            self.seen = images.clone()
            return torch.zeros(len(images), heads.FEATURE_DIM)

    monkeypatch.setattr(heads, "make_policy", lambda *args: Head())
    monkeypatch.setattr(vision, "FrozenSpatialVision", Vision)
    monkeypatch.setattr(actions, "in_channel", lambda action, env, **kwargs: action)
    config = dict(history_frames=3, cameras=["scene", "wrist"], vision_model="fake", execute_steps=2)
    checkpoint = tmp_path / "head.pt"
    torch.save(dict(format="charger-action-head-v1", config=config, method=method,
                    model={}, encoder_sha256="frozen"), checkpoint)
    pixels = torch.from_numpy(np.random.default_rng(2).integers(0, 256, (1, 2, 19, 23, 3), dtype=np.uint8))
    env = SimpleNamespace(num_envs=1, arm_joint_ids=range(7),
                          scene={"robot": SimpleNamespace(data=SimpleNamespace(joint_pos=SimpleNamespace(torch=torch.zeros(1, 7))))},
                          spec=SimpleNamespace(observations=SimpleNamespace(groups=[
                              SimpleNamespace(name="camera", terms=["wrist", "scene"], image_shape=(19, 23))])),
                          observation_manager=SimpleNamespace(compute_group=lambda name: pixels if name == "camera" else torch.zeros(1, 16)))
    controller = heads.ChargerActionController(checkpoint, "cpu", 7, image_transport=transport)
    controller.act(env)
    expected = pixels[:, [1, 0]].clone()
    if transport is None:
        recorder = SimpleNamespace(quality=90, _rr=SimpleNamespace(EncodedImage=lambda **kw: kw["contents"]))
        for i in range(2):
            encoded = FramesMixin._encoded_jpeg(recorder, expected[0, i].numpy())
            expected[0, i] = torch.from_numpy(np.array(Image.open(io.BytesIO(encoded))))
    assert torch.equal(controller.history[0][0], expected)
    assert torch.equal(controller.vision.seen, expected.repeat(1, 3, 1, 1, 1).reshape(6, 19, 23, 3))
    controller.act(env)
    assert torch.equal(controller.history[-1][0], expected)
    controller.reset()
    assert not controller.actions and not controller.history and controller.previous_target is None


def test_ode_targets_align_first_command_and_reset_state():
    commands = torch.arange(2 * 9 * 8).reshape(2, 9, 8).float()
    reset = torch.full((2, 7), float("nan"))
    reset[0] = -2.
    target = heads.aligned_targets("ode", 3, commands, reset, 8)
    assert torch.equal(target[:, 3:, :7], commands[:, 1:, :7])
    assert torch.equal(target[:, 2:10, 7], commands[:, 1:, 7])
    assert torch.equal(target[0, 2, :7], reset[0])
    assert torch.equal(target[1, 2, :7], commands[1, 0, :7])
