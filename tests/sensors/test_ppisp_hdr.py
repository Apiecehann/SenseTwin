"""PPISP configuration and HDR camera-product tests."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from sensetwin.sensors.kinds import SensorCfg
from sensetwin.sensors.vision.camera import CAMERA_KIND
from sensetwin.sensors.vision.camera_optics import InstalledLens
from sensetwin.sensors.vision.camera_products import (
    camera_products_from_sensor,
)
from sensetwin.sensors.vision.isp import (
    isp_summary,
    normalize_isp,
)


def _camera_entry(**changes: Any) -> SensorCfg:
    values = {
        "name": "scene",
        "kind": "camera",
        "role": "record",
        "bind": "world",
        "eye": (1.0, -1.0, 1.0),
        "lookat": (0.0, 0.0, 0.3),
        "up": (0.0, 0.0, 1.0),
        "projection": "perspective",
        "fov_deg": 45.0,
        "width": 8,
        "height": 6,
        "clipping_range": (0.01, 10.0),
    }
    values.update(changes)
    return SensorCfg(**values)


def test_camera_isp_defaults_to_disabled() -> None:
    cfg = CAMERA_KIND.build(
        _camera_entry(),
        renderer="newton_warp",
    )

    assert cfg.isp_cfg is None
    assert cfg.data_types == ["rgb", "depth"]


def test_camera_isp_discovery_and_hdr_output() -> None:
    from isaaclab.sensors.camera import CameraISPMode

    cfg = CAMERA_KIND.build(
        _camera_entry(isp="auto_camera", record_hdr=True),
        renderer="newton_warp",
    )

    assert cfg.isp_cfg == CameraISPMode.AUTO_CAMERA
    assert "rgb_hdr" in cfg.data_types
    assert cfg.validate_config() is None


def test_camera_entry_accepts_a_file_compatible_isp_mapping() -> None:
    entry = SensorCfg.from_statement(
        "scene",
        "camera",
        {
            "bind": "world",
            "eye": [1.0, -1.0, 1.0],
            "lookat": [0.0, 0.0, 0.3],
            "up": [0.0, 0.0, 1.0],
            "projection": "perspective",
            "fov_deg": 45.0,
            "width": 8,
            "height": 6,
            "clipping_range": [0.01, 10.0],
            "isp": {"inputs": {"exposureOffset": 0.5}},
            "record_hdr": True,
        },
    )
    cfg = CAMERA_KIND.build(entry, renderer="newton_warp")

    assert cfg.isp_cfg.inputs["exposureOffset"] == 0.5
    assert "rgb_hdr" in cfg.data_types


def test_task_yaml_preserves_isp_mapping_for_normalization(
    tmp_path: Path,
) -> None:
    from sensetwin.envs.config_file import read_task_config

    path = tmp_path / "task.yaml"
    path.write_text(
        "\n".join(
            (
                "task: SenseTwin-CubePlate-v0",
                "sensors:",
                "  entries:",
                "    - name: scene",
                "      kind: camera",
                "      role: record",
                "      bind: world",
                "      eye: [1.0, -1.0, 1.0]",
                "      lookat: [0.0, 0.0, 0.3]",
                "      up: [0.0, 0.0, 1.0]",
                "      projection: perspective",
                "      fov_deg: 45.0",
                "      width: 8",
                "      height: 6",
                "      clipping_range: [0.01, 10.0]",
                "      isp:",
                "        inputs:",
                "          exposureOffset: 0.5",
                "      record_hdr: true",
            )
        ),
        encoding="utf-8",
    )

    entry = read_task_config(path).build().sensors.entries[0]
    cfg = CAMERA_KIND.build(entry, renderer="newton_warp")

    assert entry.isp == {"inputs": {"exposureOffset": 0.5}}
    assert cfg.isp_cfg.inputs["exposureOffset"] == 0.5
    assert "rgb_hdr" in cfg.data_types


def test_normalize_isp_accepts_mapping_and_rejects_unknowns() -> None:
    from isaaclab_ppisp import PpispCfg

    normalized = normalize_isp(
        {"inputs": {"exposureOffset": 1.5}}
    )
    assert isinstance(normalized, PpispCfg)
    assert normalized.inputs["exposureOffset"] == 1.5
    assert normalized.controller_responsivity == 1.0

    with pytest.raises(ValueError, match="unknown field"):
        normalize_isp({"not_a_ppisp_field": 1})
    with pytest.raises(ValueError, match="Unknown PPISP input"):
        normalize_isp({"inputs": {"not_an_input": 1}})


def test_isp_summary_digests_controller_weights() -> None:
    from isaaclab_ppisp import PpispCfg

    cfg = PpispCfg(
        controller_weights=(1.0, 2.0, 3.0),
        controller_prior_exposure=0.25,
    )
    summary = isp_summary(cfg)

    assert summary["mode"] == "explicit"
    assert summary["controller_enabled"] is True
    assert summary["controller_weights_count"] == 3
    assert len(summary["controller_weights_sha256"]) == 64
    assert "controller_weights" not in summary


def test_hdr_product_preserves_float_and_lens_blanking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = np.asarray(
        [
            [[1.0] * 3, [2.0] * 3],
            [[3.0] * 3, [4.0] * 3],
        ],
        dtype=np.float32,
    )
    columns = np.asarray([[0.0, 1.0], [0.0, 0.0]])
    rows = np.asarray([[0.0, 0.0], [1.0, 0.0]])
    seen = np.asarray(
        [[True, True], [True, False]],
        dtype=bool,
    )
    lens = InstalledLens(
        grid=None,
        resample=SimpleNamespace(
            columns=columns,
            rows=rows,
            seen=seen,
        ),
    )

    class _Tensor:
        def __init__(self, values: np.ndarray) -> None:
            self.values = values

        def detach(self) -> "_Tensor":
            return self

        def cpu(self) -> "_Tensor":
            return self

        def numpy(self) -> np.ndarray:
            return self.values

        def __getitem__(self, index: Any) -> "_Tensor":
            return _Tensor(self.values[index])

    buffer = SimpleNamespace(
        torch=_Tensor(
            np.stack([image, image + 10.0]).astype(np.float32)
        )
    )
    sensor = SimpleNamespace(
        cfg=SimpleNamespace(prim_path="/World/Camera"),
        data=SimpleNamespace(output={"rgb_hdr": buffer}),
    )
    rgb = np.zeros((2, 2, 2, 3), dtype=np.uint8)
    monkeypatch.setattr(
        "sensetwin.sensors.vision.camera_products.level_camera",
        lambda _sensor: None,
    )
    monkeypatch.setattr(
        "sensetwin.sensors.vision.camera_products.frames_from_sensor",
        lambda _sensor, env_ids=None: (rgb, None),
    )
    monkeypatch.setattr(
        "sensetwin.sensors.vision.camera_products.installed_lens",
        lambda _sensor: lens,
    )

    products = camera_products_from_sensor(
        sensor,
        ("rgb", "rgb_hdr"),
        env_ids=(1,),
    )
    hdr = products["rgb_hdr"]

    assert hdr.dtype == np.float32
    assert hdr.shape == (1, 2, 2, 3)
    assert hdr[0, 1, 1, 0] == 0.0
    assert hdr[0, 0, 0, 0] == 11.0
