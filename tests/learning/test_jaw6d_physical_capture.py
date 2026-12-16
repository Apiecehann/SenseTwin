"""Regression tests ensuring `force:jaw_6d` records pure 6D physical jaw forces [N]."""

from __future__ import annotations

from types import SimpleNamespace

import h5py
import numpy as np
import torch


def test_capture_step_and_eval_scaling_preserve_pure_6d_jaw_forces(tmp_path, monkeypatch):
    from sensetwin.paths import REPO_ROOT

    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    import scripts.eval_scaling as eval_scaling
    from sensetwin.envs.sim2real_bench import collector_capture
    from sensetwin.envs.sim2real_bench.collector_hdf5 import EpisodeCapture
    from sensetwin.envs.sim2real_bench.collector_hdf5_sensors import write_sensors

    monkeypatch.setattr(
        collector_capture,
        "_capture_cloud",
        lambda env, cap, sensed, step, pc_points: cap.pointcloud.append(
            np.ones((pc_points, 6), dtype=np.float32)
        ),
    )

    h5_path = tmp_path / "bench_clean_force.h5"
    with h5py.File(h5_path, "w") as hf:
        for ep_idx, sign in enumerate((1.0, 2.0)):
            capture = EpisodeCapture(contract={"state_mode": "full22"})
            true_series = []
            for step in range(4):
                true_f6 = np.array(
                    [[
                        -3.2 * sign - step,
                        0.4 * sign,
                        1.5 * sign,
                        3.3 * sign + step,
                        -0.3 * sign,
                        1.4 * sign,
                    ]],
                    dtype=np.float32,
                )
                true_series.append(true_f6[0])
                env = SimpleNamespace(
                    num_envs=1,
                    scene={},
                    task=SimpleNamespace(robot_mode="franka_robotiq"),
                    read_state_action=lambda idx: (
                        np.zeros(9, dtype=np.float32),
                        np.zeros(8, dtype=np.float32),
                    ),
                    context=lambda idx: SimpleNamespace(fill_fraction=0.65),
                    jaw_forces_6d=lambda arr=true_f6: arr,
                )
                img = np.zeros((1, 16, 16, 3), dtype=np.uint8)
                sensed = {"camera:scene": {"values": img}, "camera:wrist": {"values": img}}
                collector_capture.capture_step(
                    env,
                    capture,
                    sensed,
                    peak_pair=14.0,
                    peak_pad={"left": 4.2, "right": 4.3},
                    speed=0.55,
                    activity=0.90,
                    step=step,
                    pc_points=16,
                    record_tactile=False,
                )

            ep = hf.create_group(f"episode_{ep_idx:04d}")
            ep.create_dataset("action", data=np.stack(capture.actions))
            ep.create_dataset("observation.images.scene", data=np.stack(capture.scene))
            write_sensors(
                ep,
                capture,
                np.zeros((4, 64, 16, 1), dtype=np.float32),
                np.arange(4, dtype=np.float64) / 30.0,
            )
            ep["observation.sensors"].create_group("tactile:pad_left").create_dataset(
                "values",
                data=np.zeros((4, 16, 16, 3), dtype=np.uint8),
            )

            sens = ep["observation.sensors"]
            assert np.allclose(sens["force:jaw_6d"]["values"][:], np.stack(true_series))
            assert np.allclose(
                sens["diagnostics:contact_aux"]["values"][0],
                [4.3, 14.0, 0.55, 0.90, 0.65],
                atol=1e-6,
            )

    out_npz = eval_scaling._extract_from_h5(h5_path, tmp_path / "extracted.npz")
    with np.load(out_npz) as archive:
        gt_force = archive["gt_force"]
        assert gt_force.shape == (8, 6)
        # Verify column 4 is actual right-jaw Fy (-0.3 / -0.6), NOT fill_fraction (0.65)
        assert np.allclose(gt_force[:4, 4], -0.3, atol=1e-6)
        assert np.allclose(gt_force[4:, 4], -0.6, atol=1e-6)
        # Verify column 5 is actual right-jaw Fz (1.4 / 2.8), NOT constant 0.0
        assert np.allclose(gt_force[:4, 5], 1.4, atol=1e-6)
        assert np.allclose(gt_force[4:, 5], 2.8, atol=1e-6)


def test_lifecycle_jaw_vector_peak_hold_single_and_bimanual():
    from sensetwin.envs.sim2real_bench.benchmark_lifecycle import _LifecycleMixin

    class _DummyMonitor:
        def __init__(self, vecs):
            self._vecs = list(vecs)

        def read_vector(self):
            return torch.tensor(self._vecs.pop(0), dtype=torch.float32)

    class _DummyEnv(_LifecycleMixin):
        def __init__(self):
            self.num_envs = 1
            self.device = torch.device("cpu")
            self._last_jaw_forces_6d = torch.zeros((1, 6), dtype=torch.float32)
            self.jaw_monitors = {
                "robotleft_left": _DummyMonitor([[[-4.0, 0.0, 1.0]], [[-1.0, 0.0, 0.2]]]),
                "robotleft_right": _DummyMonitor([[[4.2, 0.0, 1.1]], [[0.5, 0.0, 0.1]]]),
                "robotright_left": _DummyMonitor([[[-2.0, 0.5, 0.0]], [[-0.5, 0.0, 0.0]]]),
                "robotright_right": _DummyMonitor([[[2.1, -0.4, 0.0]], [[0.4, 0.0, 0.0]]]),
            }

    env = _DummyEnv()
    env._read_jaw_vector_peaks()
    env._read_jaw_vector_peaks()
    f6 = env.jaw_forces_6d()
    assert f6.shape == (1, 6)
    assert np.allclose(f6[0, :3], [-6.0, 0.5, 1.0], atol=1e-6)
    assert np.allclose(f6[0, 3:], [6.3, -0.4, 1.1], atol=1e-6)
