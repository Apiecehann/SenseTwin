"""Portable, pickle-free IO for offline automatic-contact evidence."""
from dataclasses import dataclass
from io import BytesIO
import json
import math
from types import SimpleNamespace
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import numpy as np
from sensetwin.envs.automatic_contact_cfg import AutomaticContactCfg
from .automatic_contact_model import (
    AutomaticContactPolicy, PairAcousticSummary,
)
from .newton_contact import GroupFrame
from .automatic_contact_io_validation import (
    PAIR_SUMMARY_UNITS, SCHEMA_VERSION, UNITS, VERSION_WIDTHS, WIDTHS,
    validate_artifact_arrays, validate_artifact_data,
)
@dataclass(frozen=True)
class AutomaticContactArtifact:
    cfg: AutomaticContactCfg
    batches: tuple[object, ...]
    manifest: dict
@dataclass(frozen=True)
class AutomaticContactBatch:
    sample_index: int
    capture_sequence: int
    time_s: float
    duration_s: float
    contacts: tuple
    contact_body_poses: tuple
    event_body_poses: tuple
    shape_labels: dict
    body_labels: dict
    shape_body: dict
    shape_world: dict
    body_world: dict
    dropped_samples: int = 0; pair_summaries: tuple = ()
def save_automatic_contacts(cfg, batches, path) -> None:
    batches = tuple(batches)
    if not isinstance(cfg, AutomaticContactCfg):
        raise ValueError("automatic-contact cfg must be AutomaticContactCfg")
    _capacity(cfg, batches)
    arrays = {name: _rows(batches, name) for name in WIDTHS}
    payload = BytesIO()
    np.savez_compressed(payload, **arrays)
    with ZipFile(Path(path), "w", ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(
            _manifest(cfg, batches), sort_keys=True))
        archive.writestr("arrays.npz", payload.getvalue())
def load_automatic_contacts(path) -> AutomaticContactArtifact:
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        version = manifest.get("schema_version")
        if version not in VERSION_WIDTHS:
            raise ValueError("unsupported automatic-contact schema_version")
        with np.load(BytesIO(archive.read("arrays.npz")),
                     allow_pickle=False) as payload:
            try:
                arrays = {name: payload[name]
                          for name in VERSION_WIDTHS[version]}
            except KeyError as error:
                raise ValueError(
                    "artifact numeric array is missing") from error
    validate_artifact_arrays(manifest, arrays)
    cfg = _cfg(manifest["cfg"])
    batches = _batches(manifest, arrays)
    validate_artifact_data(manifest, arrays, batches)
    manifest["policy"] = _policy(manifest["policy"])
    return AutomaticContactArtifact(cfg, batches, manifest)
def _manifest(cfg, batches):
    first_sample, last_sample = _endpoints(batches, "sample_index")
    first_sequence, last_sequence = _endpoints(batches, "capture_sequence")
    return {
        "schema_version": SCHEMA_VERSION,
        "array_widths": WIDTHS,
        "pair_summary_units": PAIR_SUMMARY_UNITS,
        "solver": getattr(cfg, "solver", None),
        "backend": getattr(cfg, "backend", None),
        "units": UNITS, "time_semantics": {
            "batch_time": "control_end", "duration": "sampling_interval"},
        "world_semantics": {"body_id_-1": "global_static",
                            "shape_id_-1": "unresolved_sentinel",
                            "world": "newton_world_index"},
        "cfg": _cfg_values(cfg),
        "policy": _policy_values(cfg.runtime_policy()),
        "batches": [_batch_values(batch) for batch in batches],
        "first_sample_index": first_sample, "last_sample_index": last_sample,
        "first_capture_sequence": first_sequence,
        "last_capture_sequence": last_sequence,
        "missing": _missing(batches),
    }
def _endpoints(batches, name):
    values = [getattr(batch, name) for batch in batches]
    return tuple(values[index] if values else None for index in (0, -1))
def _cfg_values(cfg):
    return {"shape_members": dict(cfg.shape_members),
            "body_members": dict(cfg.body_members),
            "external_shapes": list(cfg.external_shapes),
            "ignored_shapes": list(cfg.ignored_shapes),
            "external_radii_m": dict(cfg.external_radii_m),
            "body_to_member": {
                member: _transform_values(value)
                for member, value in cfg.body_to_member.items()},
            "policy_values": _policy_values(cfg.runtime_policy())["values"],
            "world_frame": _policy_values(cfg.runtime_policy())["group_frame"],
            "summary_capacity": cfg.summary_capacity}
def _transform_values(value):
    if isinstance(value, dict):
        return {name: list(value[name]) for name in (
            "position_m", "quaternion_world_xyzw")}
    return [list(value.position_m), list(value.quaternion_world_xyzw)]
def _policy_values(policy):
    names = ("establish_force_n", "release_force_n",
             "establish_speed_m_s", "min_duration_s", "release_duration_s",
             "capture_radius_m", "preload_window_s",
             "impact_closing_speed_m_s", "impact_normal_impulse_ns",
             "macro_separation_s", "friction_slip_epsilon_m_s",
             "graph_rotation_drift_deg", "graph_normal_drift_deg",
             "graph_position_drift_m")
    return {"values": {name: getattr(policy, name) for name in names},
            "group_frame": _frame_values(policy.group_frame)}
def _frame_values(frame):
    if frame is None:
        return None
    return {"origin_world_m": list(frame.origin_world_m),
            "world_to_group_rotation": _rotation(
                frame.world_to_group_rotation)}
def _rotation(v): return None if v is None else [list(r) for r in v]
def _cfg(values):
    policy = values.get("policy_values")
    if policy is None:
        policy = _policy_values(AutomaticContactPolicy())["values"]
    cfg = AutomaticContactCfg(
        dict(values["shape_members"]), dict(values["body_members"]),
        tuple(values["external_shapes"]), tuple(values["ignored_shapes"]),
        dict(values["external_radii_m"]),
        {member: _transform_values(value)
         for member, value in values["body_to_member"].items()},
        summary_capacity=values.get("summary_capacity", 4096),
        **policy, world_frame=values.get("world_frame"))
    cfg.runtime_policy()
    return cfg
def _policy(values):
    frame = values["group_frame"]
    group = None if frame is None else GroupFrame(
        tuple(frame["origin_world_m"]),
        _rotation(frame["world_to_group_rotation"]))
    return AutomaticContactPolicy(**values["values"], group_frame=group)
def _batch_values(batch):
    return {"sample_index": int(batch.sample_index),
            "capture_sequence": int(batch.capture_sequence),
            "time_s": float(batch.time_s),
            "duration_s": float(batch.duration_s),
            "shape_labels": _map(batch.shape_labels),
            "body_labels": _map(batch.body_labels),
            "shape_body": _map(batch.shape_body),
            "shape_world": _map(batch.shape_world),
            "body_world": _map(batch.body_world),
            "dropped_samples": int(getattr(batch, "dropped_samples", 0)),
            "pair_summary_count": len(getattr(batch, "pair_summaries", ())),
            "pair_summary_occupancy": [
                getattr(row, "occupancy_packed_bits", None)
                for row in getattr(batch, "pair_summaries", ())]}
def _map(values):
    items = values.items() if hasattr(values, "items") else enumerate(values)
    return {str(key): value for key, value in items}
def _missing(batches):
    return {"capture_gaps": [(a.time_s, b.time_s)
                             for a, b in zip(batches, batches[1:])
                             if not _consecutive(a, b)],
            "dropped_samples": sum(int(getattr(b, "dropped_samples", 0))
                                   for b in batches)}
def _consecutive(a, b):
    return (b.sample_index == a.sample_index + 1
            and b.capture_sequence > a.capture_sequence
            and math.isclose(b.time_s, a.time_s + b.duration_s,
                             rel_tol=1e-9, abs_tol=1e-12))
def _rows(batches, name):
    rows = []
    for batch in batches:
        base = _capture_base(batch, name)
        rows.extend(tuple(base) + _row(sample, name, batch)
                    for sample in _capture_samples(batch, name))
    return np.asarray(rows, dtype=np.float64).reshape(-1, WIDTHS[name])

def _capture_base(batch, name):
    if name == "contacts":
        return (batch.sample_index, batch.capture_sequence, batch.time_s,
                batch.duration_s)
    if name == "pair_summaries":
        return (batch.sample_index, batch.capture_sequence)
    return (batch.sample_index,)

def _capture_samples(batch, name):
    if name == "pair_summaries":
        return getattr(batch, "pair_summaries", ())
    fields = {"contacts": "contacts", "contact_poses": "contact_body_poses",
              "event_poses": "event_body_poses"}
    return getattr(batch, fields[name])
def _row(sample, name, batch):
    if name == "pair_summaries":
        return _summary_row(sample)
    if name != "contacts":
        return (_pose_world(sample, batch), sample.body_id,
                *sample.position_world_m, *sample.quaternion_world_xyzw)
    return (sample.world, sample.shape0, sample.shape1,
            sample.body0, sample.body1, *sample.point0_world_m,
            *sample.point1_world_m,
            *sample.midpoint_world_m, *sample.normal_a_to_b,
            *sample.force_on_body0_world_n, *sample.torque_on_body0_contact_nm)

def _pose_world(sample, batch):
    world = getattr(sample, "world", None)
    if world is not None:
        return world
    world = _map(batch.body_world).get(str(sample.body_id))
    if world is None:
        raise ValueError("pose has no world or body-world mapping")
    return world
def _batches(manifest, arrays):
    cursors = dict.fromkeys(arrays, 0)
    batches = []
    for item in manifest["batches"]:
        rows = {name: _take(name, arrays[name], cursors, item["sample_index"],
                            item["capture_sequence"]) for name in arrays}
        batches.append(_batch(item, rows))
    if any(cursors[name] != len(arrays[name]) for name in arrays):
        raise ValueError("artifact contains unclaimed numeric rows")
    return tuple(batches)
def _take(name, array, cursors, sample, sequence):
    start, stop = cursors[name], cursors[name]
    while stop < len(array) and array[stop, 0] == sample:
        if array.shape[1] > 10 and array[stop, 1] != sequence:
            raise ValueError("artifact row capture sequence disagrees")
        stop += 1
    cursors[name] = stop
    return array[start:stop]
def _batch(item, rows):
    maps = {name: {int(key): value for key, value in item[name].items()}
            for name in ("shape_labels", "body_labels", "shape_body",
                         "shape_world", "body_world")}
    return AutomaticContactBatch(
        item["sample_index"], item["capture_sequence"], item["time_s"],
        item["duration_s"], tuple(_contact(row) for row in rows["contacts"]),
        tuple(_pose(row) for row in rows["contact_poses"]),
        tuple(_pose(row) for row in rows["event_poses"]), **maps,
        dropped_samples=item["dropped_samples"],
        pair_summaries=_summaries(item, rows.get("pair_summaries", ())))
def _contact(row):
    names = ("world", "shape0", "shape1", "body0", "body1",
             "point0_world_m", "point1_world_m", "midpoint_world_m",
             "normal_a_to_b", "force_on_body0_world_n",
             "torque_on_body0_contact_nm")
    values = (*map(int, row[4:9]), *(_point(row[i:i + 3])
                                    for i in range(9, 27, 3)))
    return SimpleNamespace(**dict(zip(names, values)))
def _pose(row):
    return SimpleNamespace(world=int(row[1]), body_id=int(row[2]),
                           position_world_m=_point(row[3:6]),
                           quaternion_world_xyzw=_point(row[6:10]))
def _summaries(item, rows):
    if len(rows) == 0:
        return ()
    values = item.get("pair_summary_occupancy", [None] * len(rows))
    if len(values) != len(rows):
        raise ValueError("pair-summary occupancy count disagrees")
    return tuple(_summary(row, bits) for row, bits in zip(rows, values))
def _summary(row, bits):
    names = ("world", "shape0", "shape1", "substep_count",
             "occupied_substeps", "first_occupied_substep",
             "last_occupied_substep", "longest_absent_substeps",
             "normal_impulse_ns", "tangential_impulse_ns", "friction_work_j",
             "slip_distance_m", "first_closing_speed_m_s",
             "first_midpoint_world_m", "first_normal_a_to_b",
             "occupancy_packed_bits", "first_contact_normal_impulse_ns")
    if len(row) == 24 and row[23] < 0 and row[23] != -1:
        raise ValueError("invalid representative impulse sentinel")
    impulse = None if len(row) == 23 or row[23] < 0 else float(row[23])
    values = (*map(int, row[2:10]), float(row[10]), _point(row[11:14]),
              float(row[14]), float(row[15]), float(row[16]),
              _point(row[17:20]), _point(row[20:23]), bits, impulse)
    return PairAcousticSummary(**dict(zip(names, values)))
def _summary_row(sample):
    impulse = getattr(sample, "first_contact_normal_impulse_ns", None)
    return (sample.world, sample.shape0, sample.shape1, sample.substep_count,
            sample.occupied_substeps, sample.first_occupied_substep,
            sample.last_occupied_substep, sample.longest_absent_substeps,
            sample.normal_impulse_ns, *sample.tangential_impulse_ns,
            sample.friction_work_j, sample.slip_distance_m,
            sample.first_closing_speed_m_s, *sample.first_midpoint_world_m,
            *sample.first_normal_a_to_b,
            -1.0 if impulse is None else impulse)
def _capacity(cfg, batches):
    for batch in batches:
        count = len(getattr(batch, "pair_summaries", ()))
        if count > cfg.summary_capacity:
            raise ValueError("pair summary count exceeds summary_capacity")
def _point(values): return tuple(float(value) for value in values)
