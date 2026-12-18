"""Per-step contact reads are shared and invalidated by lifecycle events."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from sensetwin.envs.force_snapshot import (
    contact_force_per_env,
    force_snapshot,
    invalidate_force_snapshot,
    jaw_forces_6d,
)
from sensetwin.envs.sensed import read_sensed


class HostArray:
    def __init__(self, values, reads):
        self.values = np.asarray(values, dtype=np.float32)
        self.reads = reads

    def detach(self):
        return self

    def cpu(self):
        self.reads.append(1)
        return self

    def numpy(self):
        return self.values

    def __array__(self, dtype=None, copy=None):
        self.reads.append(1)
        return np.asarray(self.values, dtype=dtype)


def _env():
    reads = {"rigid": [], "left": [], "right": []}
    rigid = np.array(
        [[[3.0, 0.0, 0.0], [0.0, 4.0, 0.0]]] * 2,
        dtype=np.float32,
    )
    contact = SimpleNamespace(
        data=SimpleNamespace(net_forces_w=HostArray(rigid, reads["rigid"])),
        sensor_names=("panda_leftfinger", "panda_rightfinger"),
    )

    def pad(key, value):
        def contact_force_w():
            return HostArray(
                np.full((2, 3), value, dtype=np.float32), reads[key]
            )

        return SimpleNamespace(contact_force_w=contact_force_w)

    env = SimpleNamespace(
        num_envs=2,
        scene={
            "contact": contact,
            "tactile_pad_left": pad("left", 1.0),
            "tactile_pad_right": pad("right", 2.0),
        },
        sim=SimpleNamespace(get_physics_step_count=lambda: 7),
        cfg=SimpleNamespace(
            sim=SimpleNamespace(dt=0.1),
            sensors=SimpleNamespace(
                tactile_observe=("pad_left", "pad_right"),
                resolved_mounts=lambda: (),
            ),
        ),
    )
    return env, reads, rigid


def test_all_force_consumers_share_one_rigid_and_pad_read() -> None:
    env, reads, rigid = _env()
    tactile = SimpleNamespace(
        cfg=SimpleNamespace(optical_backend=""),
        contact_force_w=lambda: HostArray(
            np.ones((2, 3), dtype=np.float32), reads["left"]
        ),
        set_contact_force=lambda values: None,
        read=lambda env: SimpleNamespace(
            frame=SimpleNamespace(rgb=np.zeros((1, 1, 3), np.uint8)),
            diagnostics=SimpleNamespace(depth_m=np.zeros((1, 1))),
        ),
        pose_w=lambda: np.zeros((2, 7), np.float32),
    )
    ingested = []
    audio = SimpleNamespace(
        ingest=lambda now, force, speed: ingested.append(force.copy()),
        frames_mel=lambda: np.zeros((2, 1, 1, 1), np.float32),
    )
    env.scene["tactile_pad_left"] = tactile
    env.scene["audio_mic"] = audio
    specs = {
        "tactile:pad_left": {
            "modality": "tactile_rgb", "source": "pad_left"
        },
        "audio:mic": {"modality": "audio_mel", "source": "mic"},
    }

    read_sensed(env, specs)
    jaws = jaw_forces_6d(env)
    total = contact_force_per_env(env)

    expected = rigid[:, 0, :] + np.array([1.0, 1.0, 1.0])
    np.testing.assert_array_equal(jaws[:, :3], expected)
    np.testing.assert_array_equal(jaws[:, 3:], rigid[:, 1, :] + 2.0)
    expected_total = 7.0 + np.sqrt(3.0) + np.sqrt(12.0)
    np.testing.assert_allclose(
        total, np.full(2, expected_total, np.float32)
    )
    np.testing.assert_array_equal(ingested[0], total)
    assert {key: len(value) for key, value in reads.items()} == {
        "rigid": 1, "left": 1, "right": 1
    }


def test_new_step_and_reset_invalidate_the_snapshot() -> None:
    env, reads, rigid = _env()
    first = jaw_forces_6d(env)
    rigid[0, 0, 0] = 30.0
    np.testing.assert_array_equal(jaw_forces_6d(env), first)

    env.sim.get_physics_step_count = lambda: 8
    assert jaw_forces_6d(env)[0, 0] == 31.0
    env._force_reset_step = np.array([8, 8])
    assert force_snapshot(env).jaws[0, 0] == 31.0
    assert len(reads["rigid"]) == 3

    invalidate_force_snapshot(env)
    assert force_snapshot(env).jaws[0, 0] == 31.0
    assert len(reads["rigid"]) == 4


def test_public_force_arrays_cannot_mutate_the_cache() -> None:
    env, _, _ = _env()
    jaws = jaw_forces_6d(env)
    jaws[:] = -100.0
    total = contact_force_per_env(env)
    total[:] = -100.0
    assert jaw_forces_6d(env)[0, 0] == 4.0
    assert contact_force_per_env(env)[0] > 12.0
