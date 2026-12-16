"""A G1 asset trial may never inherit the 37.5 mm native box trajectory."""

import xml.etree.ElementTree as ET
import numpy as np
import pytest
from scripts.inspect_twin26 import swipe_events
from sensetwin.envs.sim2real_bench import resolve_task
from sensetwin.envs.sim2real_bench.multimodal import swipe_data as pad
from sensetwin.envs.sim2real_bench.multimodal.swipe_g1 import dimensions, resize
from sensetwin.envs.sim2real_bench.multimodal.pipeline import collect, publish


def boxes():
    root = ET.Element("mujoco")
    for name, idx in (("left", 17), ("right", 24)):
        body = ET.SubElement(root, "body", name=name + "_pad")
        ET.SubElement(body, "inertial", mass="0.06")
        for i in range(2):
            ET.SubElement(
                body,
                "geom",
                type="box",
                name=f"g{idx+i}_{name}_pad{i+1}",
                size=".011 .004 .009375",
                pos="0 -.0026 " + str(0.028125 - 0.01875 * i),
                friction="1.05 .005 .0001",
            )
    return ET.tostring(root, encoding="unicode")


def test_g1_changes_face_in_compiled_input_only():
    doc = boxes()
    xml, before = resize(doc, [0.0173, 0.02914])
    assert len(before) == 4
    for j, g in enumerate(ET.fromstring(xml).iter("geom")):
        old = before[j]
        assert old["friction"] == g.get("friction") and old["size"] == ".011 .004 .009375"
        size = np.fromstring(g.get("size"), sep=" ")
        pos = np.fromstring(g.get("pos"), sep=" ")
        np.testing.assert_allclose(size, [0.00865, 0.004, 0.007285])
        np.testing.assert_allclose(pos, [0, -0.0026, 0.01875 + (-1) ** j * 0.007285])
    assert boxes() == doc


def test_g1_rejects_moved_origin_or_wrong_mesh(tmp_path):
    with pytest.raises(ValueError, match="dimensions"):
        resize(boxes().replace("-.0026", "-.004"), [0.0173, 0.02914])
    p = tmp_path / "g1.npz"
    p.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Unknown G1"):
        dimensions(p)


@pytest.mark.parametrize(
    "code,case,pilot",
    [("T04", 0, "g1-face"), ("O04", 0, "g1-face"), ("T05", 1, "g1-face"), ("T05", 0, "arbitrary")],
)
def test_pilot_only_accepts_t05_regular_zero(tmp_path, code, case, pilot):
    with pytest.raises(ValueError, match="pad pilot"):
        collect(resolve_task(code), tmp_path, case=case, pad_pilot=pilot)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("previous,current", [(None, "g1-face"), ("g1-face", None)])
def test_no_asset_switch_on_resume(tmp_path, previous, current):
    task = resolve_task("T05")
    f = tmp_path / "progress/T05.json"
    publish(f, dict(code="T05", task_id=task.task_id, version=task.version, case=0, pad_pilot=previous))
    raw = f.read_bytes()
    root = tmp_path / "bundle"
    root.mkdir()
    with pytest.raises(ValueError, match="separate directories"):
        collect(task, tmp_path, root=root, pad_pilot=current, resume=True)
    assert f.read_bytes() == raw
    assert not (tmp_path / "history").exists()


def test_swipe_means_are_available_at_end_of_interval(monkeypatch):
    monkeypatch.setattr(pad, "synthesize_packets", lambda pcm, material: pcm)
    forces = np.zeros((17, 10))
    forces[[0, 3, 5, 15], 0] = 2.0
    wave = pad.synthesize(forces)
    assert len(wave) == 6400
    assert np.flatnonzero(wave).tolist() == [400, 1600, 2400]
    forces[0, 1] = -1
    with pytest.raises(ValueError, match="normal forces"):
        pad.synthesize(forces)


def test_swipe_event_rounding_uses_solved_samples(tmp_path):
    q = np.zeros((40, 23))
    q[11:24, 15] = 0.00002
    q[12, 15] = 0.00004
    pads = np.zeros((40, 10))
    pads[4:, :2] = 1.0
    np.savez(tmp_path / "trace.npz", qpos=q)
    np.savez(tmp_path / "pad.npz", data=pads)
    events = swipe_events(tmp_path)
    assert [v["tick"] for v in events.values()] == [5, 12, 13, 25]
    assert [v["step"] for v in events.values()] == [2, 3, 4, 7]
    np.savez(tmp_path / "pad.npz", data=np.zeros_like(pads))
    with pytest.raises(ValueError, match="Missing"):
        swipe_events(tmp_path)
