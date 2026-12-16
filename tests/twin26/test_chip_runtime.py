"""T01 host and guest evidence may be compared but must not be interchanged."""

import json

import h5py
import numpy as np
import pytest

from scripts.inspect_twin26 import compare_chip_shards, compare_pickups, check_guest
from sensetwin.envs.sim2real_bench import current, resolve_task
from sensetwin.envs.sim2real_bench.multimodal import chip_runtime as rt


def test_runtime_fingerprint_includes_vendor_and_interpreter(tmp_path):
    for name in (
        "python/python.exe",
        "vendor/numpy/mock.py",
        "wine/usr/lib/wine/wine64",
        "wine/usr/lib/x86_64-linux-gnu/wine/file",
        rt.QEMU,
        "bottle/drive_c/windows/system32/zlib1.dll",
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    h = rt.fingerprint(tmp_path)
    assert h["count"] == 6
    (tmp_path / "vendor/numpy/mock.py").write_bytes(b"changed")
    assert rt.fingerprint(tmp_path) != h


def test_worker_requires_runtime_lock_before_process_start(tmp_path, monkeypatch):
    monkeypatch.setattr(rt.sys, "platform", "linux")
    monkeypatch.setattr(rt, "fingerprint", lambda directory: dict(count=0, sha256=""))
    with pytest.raises(ValueError, match="Unexpected T01 runtime"):
        rt.produce(tmp_path, None, 0, tmp_path, tmp_path)


@pytest.mark.parametrize("case", ["receipt", "chip.npz", "metrics.json", "platform", "case"])
def test_guest_cannot_be_relabelled(tmp_path, case):
    raw = tmp_path
    for name in ("chip.npz", "metrics.json"):
        (raw / name).write_bytes(b"locked")
    info = dict(
        **rt.IDENTITY,
        case=0,
        runtime_lock_sha256=rt.digest(rt.LOCK),
        chip_sha256=rt.digest(raw / "chip.npz"),
        metrics_sha256=rt.digest(raw / "metrics.json"),
    )
    (raw / "runtime.json").write_text(json.dumps(info))
    sha = rt.digest(raw / "runtime.json")
    record = dict(expert=dict(physics_runtime_sha256=sha), case=0)
    source = {"evidence": {"runtime.json": sha}}
    render = dict(physics_platform="Windows", producer=info)
    check_guest(record, render, source, raw)
    if case == "receipt":
        record["expert"].clear()
    elif case == "platform":
        render["physics_platform"] = "Linux"
    elif case == "case":
        record["case"] = 1
    else:
        (raw / case).write_bytes(b"replaced")
    with pytest.raises(ValueError):
        check_guest(record, render, source, raw)


def test_only_t01_uses_guest_when_enabled(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setenv("SENSETWIN_T01_RUNTIME", str(tmp_path))
    monkeypatch.setattr(rt, "produce", lambda *args: calls.append("guest"))
    monkeypatch.setattr(current, "invoke", lambda *args: calls.append("native"))
    (tmp_path / "metrics.json").write_text('{"passed":true}')
    for code in ("T01", "T02"):
        current.mechanical(resolve_task(code), 0, tmp_path, tmp_path)
    monkeypatch.delenv("SENSETWIN_T01_RUNTIME")
    current.mechanical(resolve_task("T01"), 0, tmp_path, tmp_path)
    assert calls == ["guest", "native", "native"]


def test_chip_shards_compare_past_first_window(tmp_path):
    paths = [tmp_path / name for name in ("a.h5", "b.h5")]
    for path in paths:
        with h5py.File(path, "w") as f:
            f["x"] = np.arange(90, dtype=np.float32)
            f["name"] = "T01"
    assert compare_chip_shards(*paths) == ["name", "x"]
    with h5py.File(paths[0], "a") as f:
        f["x"][72] = 0.0
    with pytest.raises(ValueError, match="near frame 64"):
        compare_chip_shards(*paths)


def test_chip_comparison_rejects_one_changed_contact(tmp_path):
    args = [tmp_path / name for name in ("producer", "other")]
    primary, other = [path / "raw/T01" for path in args]
    for i, path in enumerate((primary, other)):
        path.mkdir(parents=True)
        np.savez(
            path / "chip.npz",
            q0=[0],
            qpos=[[0]],
            ctrl=[1],
            poses=[1],
            contacts=[[i]],
            pickup="pickup",
            prefix=1,
            prefix_sha="digest",
            numpy="1.26.4",
            mujoco="3.12.0",
            platform="Windows",
        )
    with pytest.raises(ValueError, match="contacts"):
        compare_pickups(*args)
