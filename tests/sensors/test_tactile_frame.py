"""The single-source tactile frame contract and simulation read cache."""

from __future__ import annotations

from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from sensetwin.learning.export.sensors import (
    SensorSeries,
    read_hdf5_sensors,
    write_hdf5_sensors,
)
from sensetwin.sensors.tactile.pad import PadGrid
from sensetwin.sensors.tactile.tactile import TactileSensor
from sensetwin.sensors.tactile.tactile_frame import (
    SimTactileRead,
    TactileDiagnostics,
    TactileFrame,
)
from sensetwin.envs.sensed import read_sensed
from sensetwin.envs.sim2real_bench.multimodal_sensors import (
    VisuoTactileSensor,
)


def test_tactile_frame_is_the_rgb_image_boundary() -> None:
    rgb = np.zeros((3, 4, 3), dtype=np.uint8)
    frame = TactileFrame(rgb)
    assert frame.rgb is rgb

    with pytest.raises(ValueError, match="height, width, 3"):
        TactileFrame(np.zeros((3, 4), dtype=np.uint8))
    with pytest.raises(ValueError, match="uint8"):
        TactileFrame(np.zeros((3, 4, 3), dtype=np.float32))


def test_one_simulation_read_is_cached_for_every_consumer() -> None:
    sensor = object.__new__(TactileSensor)
    sensor.cfg = SimpleNamespace(
        optical_backend="",
        mlp="",
        reference="",
        grid=lambda: PadGrid(width=2, height=2),
    )
    sensor._num_envs = 1
    sensor._external_force_n = None
    sensor._read_cache_step = {}
    sensor._read_cache = {}
    sensor._initialize_handle = None
    sensor._invalidate_initialize_handle = None
    sensor._prim_deletion_handle = None
    step = {"value": 17}
    sensor._current_step_key = lambda: step["value"]
    sensor.pad_state = lambda env=0: (object(), SimpleNamespace())
    sensor.press = lambda: torch.zeros(1)

    calls = {"depth": 0, "markers": 0}

    class Renderer:
        def depth(self, state, world=0):
            calls["depth"] += 1
            return np.full((2, 2), 0.25, dtype=np.float32)

        def markers(self, state):
            calls["markers"] += 1
            return np.array([[0.0, 0.0, 0.0]], dtype=np.float32)

    sensor.renderer = lambda: Renderer()
    sensor._fem_marker_flow_mm = lambda state, pad: np.zeros(
        (1, 1, 2),
        dtype=np.float32,
    )

    first = sensor.read(0)
    second = sensor.read(0)
    third = sensor.read(0)

    assert first is second is third
    assert isinstance(first, SimTactileRead)
    assert isinstance(first.frame, TactileFrame)
    assert isinstance(first.diagnostics, TactileDiagnostics)
    assert calls == {"depth": 1, "markers": 1}
    assert first.frame.rgb.shape == (2, 2, 3)
    assert first.frame.rgb.dtype == np.uint8

    step["value"] = 18
    fourth = sensor.read(0)

    assert fourth is not first
    assert calls == {"depth": 2, "markers": 2}


def test_benchmark_reads_each_pad_once_per_snapshot() -> None:
    sensor = object.__new__(VisuoTactileSensor)
    sensor.robot_mode = "franka_robotiq"
    sensor.local_origins_l = np.zeros((1, 3))
    sensor.local_origins_r = np.zeros((1, 3))
    sensor.local_dir_l = np.array([0.0, -1.0, 0.0])
    sensor.local_dir_r = np.array([0.0, -1.0, 0.0])
    sensor.tan_axes_l = (
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, -1.0]),
    )
    sensor.tan_axes_r = sensor.tan_axes_l
    sensor.taxim_left = object()
    sensor.taxim_right = object()
    sensor.tactile_type = "xense"
    sensor.hw_label = "OpenViTac XenseWS"

    read = SimTactileRead(
        frame=TactileFrame(np.zeros((2, 2, 3), dtype=np.uint8)),
        diagnostics=TactileDiagnostics(
            depth_m=np.zeros((2, 2), dtype=np.float32),
            marker_flow_mm=np.zeros((1, 1, 2), dtype=np.float32),
            metrics={"peak_mm": 0.0},
        ),
    )
    calls = []

    def fake_read(pad_key, *args):
        calls.append(pad_key)
        return read

    sensor._read_one_pad = fake_read
    robot = SimpleNamespace(
        body_names=["left_pad", "right_pad"],
        data=SimpleNamespace(
            body_link_pose_w=SimpleNamespace(
                torch=torch.zeros((1, 2, 7)),
            )
        ),
    )
    scene = {"robot": robot}

    snapshot = sensor.read(object(), object(), scene)

    assert calls == ["franka_l", "franka_r"]
    assert snapshot["left"] is snapshot["pads"]["left"]
    assert snapshot["right"] is snapshot["pads"]["right"]


def test_sensed_rgb_and_depth_project_one_read() -> None:
    read = SimTactileRead(
        frame=TactileFrame(np.full((2, 3, 3), 7, dtype=np.uint8)),
        diagnostics=TactileDiagnostics(
            depth_m=np.full((2, 3), 0.004, dtype=np.float32),
            marker_flow_mm=np.zeros((1, 1, 2), dtype=np.float32),
            metrics={},
        ),
    )

    class Sensor:
        calls = 0

        def set_contact_force(self, forces):
            self.forces = forces

        def contact_force_w(self):
            return np.zeros((1, 3), dtype=np.float32)

        def read(self, env=0):
            self.calls += 1
            return read

        def pose_w(self):
            return np.zeros((1, 7), dtype=np.float32)

    sensor = Sensor()
    env = SimpleNamespace(
        num_envs=1,
        scene={"tactile_pad_left": sensor},
        sim=SimpleNamespace(
            get_physics_step_count=lambda: 2,
            cfg=SimpleNamespace(dt=0.1),
        ),
        cfg=SimpleNamespace(
            sim=SimpleNamespace(dt=0.1),
            sensors=SimpleNamespace(
                tactile_observe=("pad_left",),
                resolved_mounts=lambda: (),
            ),
        ),
    )
    specs = {
        "tactile:pad_left": {
            "modality": "tactile_rgb",
            "source": "pad_left",
        },
        "tactile_depth:pad_left": {
            "modality": "tactile_depth",
            "source": "pad_left",
        },
    }

    output = read_sensed(env, specs)

    assert sensor.calls == 1
    assert np.array_equal(
        output["tactile:pad_left"]["values"][0],
        read.frame.rgb,
    )
    assert np.array_equal(
        output["tactile_depth:pad_left"]["values"][0, ..., 0],
        read.diagnostics.depth_m,
    )


def test_tactile_rgb_and_depth_keep_the_dataset_schema(tmp_path) -> None:
    timing = np.zeros((1, 4), dtype=np.float64)
    timing[:, 3] = 1.0
    pose = np.zeros((1, 7), dtype=np.float32)
    pose[:, 6] = 1.0
    rgb_spec = {
        "shape": [2, 3, 3],
        "dtype": "uint8",
    }
    depth_spec = {
        "shape": [2, 3, 1],
        "dtype": "float32",
    }
    series = {
        "tactile:pad_left": SensorSeries(
            values=np.zeros((1, 2, 3, 3), dtype=np.uint8),
            timing=timing,
            pose=pose,
            spec=rgb_spec,
        ),
        "tactile_depth:pad_left": SensorSeries(
            values=np.zeros((1, 2, 3, 1), dtype=np.float32),
            timing=timing,
            pose=pose,
            spec=depth_spec,
        ),
    }

    with h5py.File(tmp_path / "tactile.h5", "w") as handle:
        episode = handle.create_group("episode")
        write_hdf5_sensors(episode, series)
        restored = read_hdf5_sensors(episode)

    assert tuple(restored) == (
        "tactile:pad_left",
        "tactile_depth:pad_left",
    )
    assert restored["tactile:pad_left"].values.shape == (1, 2, 3, 3)
    assert restored["tactile_depth:pad_left"].values.dtype == np.float32
