"""Verify and archive T05's separately labelled G1 face trial."""

from pathlib import Path
import numpy as np
from ..current import digest, read
from .dimm_data import synthesize_packets
from .swipe_g1 import MESH_SHA, PILOT
from .signals import MATERIALS

WORKER = Path(__file__).with_name("swipe_g1.py")
AUDIO = "worldsonus_120Hz_swipe_pad_energy"
CHECKS = {
    "limits",
    "no_interference",
    "no_return",
    "pickup",
    "retained",
    "corridor",
    "stroke",
    "contact",
    "clear",
}


def evidence(raw, record):
    m = read(raw / "pad_asset.json")
    folder = raw / "r000-touch"
    native = read(folder / "metrics.json")
    result = read(raw / "metrics.json")
    if (
        record.get("pad_pilot") != PILOT
        or record["code"] != "T05"
        or record["case"] != 0
        or record["version"] != "layout-v3"
        or m["pad_pilot"] != PILOT
        or m["case"] != 0
        or m["version"] != record["version"]
        or m["solver"] != "3.12.0"
        or m["mesh_sha256"] != MESH_SHA
        or m["worker_sha256"] != digest(WORKER)
        or m["native_xml_sha256"] == m["adapted_xml_sha256"]
        or len(m["original_boxes"]) != 4
        or not np.allclose(m["width_length_mm"], [17.30, 29.14], rtol=0, atol=0.00001)
        or digest(raw / "pad_asset.json") != record["pad_asset_sha256"]
        or digest(raw / "metrics.json") != record["metrics_sha256"]
        or digest(folder / "metrics.json") != record["scoring_sha256"]
        or digest(folder / "trace.npz") != record["trajectory_sha256"]
        or result != read(folder / "result.json")
        or result["policy"] != "touch"
        or result["band"] != "regular"
        or result["case"] != "r000"
        or not all(row["passed"] is True for row in (result, native, record))
        or set(native["checks"]) != CHECKS
        or not all(v is True for v in native["checks"].values())
    ):
        raise ValueError("Unverified T05 G1 geometry, controller or original score")
    return m, native


def energy_samples(pads):
    if pads.ndim != 2 or pads.shape[1] != 10 or not np.isfinite(pads).all() or np.any(pads[:, :2] < 0):
        raise ValueError("Expected measured normal forces for both fingers")
    energy = pads[:, :2] ** 2 / (2 * 25000.0)
    return np.maximum(np.diff(energy, axis=0, prepend=0.0), 0).sum(1)


def synthesize(pads):
    energy = energy_samples(pads)
    wave = np.zeros(len(pads) // 4 * 1600)
    # 120 Hz means from the 24 completed solves. First force becomes known at sample 400.
    wave[400::400] = energy[: len(wave) // 400 - 1]
    return synthesize_packets(wave, MATERIALS["T05"])


def attach(data, raw, record, source, hashes):
    asset, score = evidence(raw, record)
    with np.load(source.with_name("pad.npz"), allow_pickle=False) as f:
        pads = f["data"]
    n = len(data["state"])
    if len(pads) != 4 * n + data["tail"] or n != 650:
        raise ValueError("Mismatched T05 controller clock")
    rows = data["contacts"]
    if not np.all(abs(rows[:, 2:4]) <= np.array(asset["width_length_mm"]) * 0.5 + 0.05):
        raise ValueError("T05 loads outside the independently compiled pad dimensions")
    data.update(
        swipe_pads=pads,
        pcm=synthesize(pads),
        audio_source=AUDIO,
        energy=energy_samples(pads),
        source="T05_reintegrated_g1_face",
        hashes=hashes,
    )
    data["render"].update(
        pad_pilot=PILOT,
        asset=asset,
        native_score=score,
        physics_hz=2880,
        fidelity="FR3_G1_top_node_extent_with_original_thickness_and_inertia",
    )


def verify(ep, meta):
    render = meta["render"]
    sensors = ep["observation.sensors"]
    pads = ep["native/swipe_pads"][:]
    mic = sensors["audio:mic"]
    checks = render["native_score"]["checks"]
    if (
        meta["source"]["code"] != "T05"
        or meta["source"]["capture"] != "T05_reintegrated_g1_face"
        or render.get("pad_pilot") != PILOT
        or render["asset"]["mesh_sha256"] != MESH_SHA
        or render["asset"]["worker_sha256"] != digest(WORKER)
        or not np.allclose(render["asset"]["width_length_mm"], [17.30, 29.14], rtol=0, atol=0.00001)
        or set(checks) != CHECKS
        or not all(v is True for v in checks.values())
        or len(pads) != 4 * len(ep["timestamp"]) + render["unpaired_tail_ticks"]
        or mic.attrs["source"] != AUDIO
        or mic.attrs["driver_hz"] != 120
        or mic.attrs["driver_delay_samples"] != 400
        or not np.array_equal(energy_samples(pads), mic["energy_J"][:])
        or ep["native/contact_rows"].attrs["excluded_from_face"] != 0
        or not np.all((ep["native/normal_load_N"][:] > 0).any(0))
    ):
        raise ValueError("T05 G1 pilot lacks contact coverage, passed score or timed audio")
