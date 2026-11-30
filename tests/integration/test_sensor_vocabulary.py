"""The word "camera" means one group in the task layer and one in the model tier, and the two have to be the same name.

`policy.encoders` may not import the task layer — the encoder tier reads any sensed group and knows nothing about tasks —
so the group a camera's frames arrive in is a constant in both, and this is the check that keeps the one fact from
drifting into two. It is an integration test for that reason: no single module can assert it.

What it pins is the join the runtime depends on: `ModelController` hands the model the *task's* camera group under the
*model's* group name (`policy.adapter.ModelController.sensed`), so if the two strings ever disagreed, a camera-conditioned
model would be handed nothing and every refusal would name a group that does not exist.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from policy.encoders import CAMERA_GROUP, EncoderCfg, SensorsCfg  # noqa: E402
from tasks import cfg as tasks_cfg  # noqa: E402
from tasks import spec as tasks_spec  # noqa: E402


def test_the_tier_and_the_task_layer_name_the_camera_group_the_same() -> None:
    """One fact, three statements of it: the spec's vocabulary, the config's field and the encoder tier's default. """
    assert CAMERA_GROUP == tasks_spec.CAMERA_GROUP == tasks_cfg.CAMERA_GROUP == "camera"


def test_a_view_a_model_names_is_read_from_the_group_the_task_calls_camera() -> None:
    """A camera view in a configuration is an input of the task's camera group, and it says so by default. """
    sensors = SensorsCfg(cameras=("wrist",))
    assert [(entry.group, entry.source) for entry in sensors.effective_encoders()] == [(tasks_spec.CAMERA_GROUP, "wrist")]
    assert EncoderCfg(source="wrist").group == tasks_spec.CAMERA_GROUP
    with pytest.raises(ValueError, match="names no observation group"):
        EncoderCfg(source="wrist", group="  ")
