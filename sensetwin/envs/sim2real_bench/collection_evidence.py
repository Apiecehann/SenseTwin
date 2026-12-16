"""Conservative checks on the captured path, separate from native success.

This module is deliberately independent of the policy and of IsaacLab. These
are necessary checks for demonstration admission, not a new benchmark score.
"""
from __future__ import annotations

from collections import deque
import json
import math

import numpy as np

from .collection_v2 import CAVEATS, PROTOCOL

# Stop judging a still moving placement from a single favourable frame.
# Values are native entity names. Tasks ending in a moving tool are excluded.
SETTLE = {
    "D01": ("block_base", "block_mid", "block_top"), "D02": ("mug",),
    "D03": ("target_book",), "D04": ("block",), "D05": ("rose",),
    "D06": ("body_red", "cap_red", "body_blue", "cap_blue"),
    "D07": ("glasses",), "D08": ("frame",),
    "T01": ("chip_c",), "T02": ("plug",), "T04": ("bulb",),
    "T06": ("slider",), "T07": ("base", "lid"), "T08": ("jar", "cap"),
    "A02": ("pill_bottle",), "A03": ("tin_0", "tin_1", "tin_2"),
    "O01": ("screw",), "O02": ("ram",), "O03": ("box_lid", "wing_front", "wing_right"),
    "O04": ("card",), "O05": ("battery",),
}
# These monitors are defined on the actual native task. Positive load on one
# frame is insufficient for a support claim. D08 is an aggregate pair only.
SUPPORT = {"D01": ("mid_base", "top_mid"), "D08": ("frame_pegs",),
           "T01": ("target_support",), "T08": ("cap_table",)}
CONTACT = {"D06": ("mate_red", "mate_blue"), "T05": ("card_head",),
           "A05": ("peg_left", "peg_right"),
           "O01": ("driver_screw",), "O02": ("ram_slot",),
           "O03": ("finger_lid", "finger_front", "finger_right")}
PAD_KEYS = (
    {"screen_left_l", "screen_left_r", "screen_right_l", "screen_right_r"},
    {"left_pad_left", "left_pad_right", "right_pad_left", "right_pad_right"},
)
TAIL = 8
DRIFT_M = .003
EPS_N = .0001


class SwipeTrace:
    """Track a single uninterrupted in-slot entry, loaded traverse and exit."""

    # The straight part of the card covers the reader centre for either
    # sign of y. The crowned head extends 8 mm either side of that centre.
    HALF_STRAIGHT_M = .0395
    HEAD_HALF_SPAN_M = .008

    def __init__(self):
        self.previous = None
        self.loaded = 0
        self.load_start = None
        self.read = False
        self.backwards = 0.
        self.crossed = False
        self.complete = False

    def observe(self, y, in_slot, head_n):
        if self.complete:
            return
        if not math.isfinite(y) or not math.isfinite(head_n):
            self.__init__()
            return
        if self.previous is None:
            if not in_slot or y > -.075:
                return
        else:
            self.backwards += max(0., self.previous - y)
            if self.backwards >= .004 or abs(y - self.previous) > .020:
                self.__init__()
                return
        if not in_slot:
            # Keep tracking the last few mm between the rail and exit plane.
            if not self.crossed or y < .110 or self.previous < .095:
                self.__init__()
                return
            self.previous = y
            self.complete = y > .118
            return
        self.previous = y
        if head_n > .015 and abs(y) <= self.HALF_STRAIGHT_M:
            if not self.loaded:
                self.load_start = y
            self.loaded += 1
            if self.loaded >= 12 and y - self.load_start >= self.HEAD_HALF_SPAN_M:
                self.read = True
        else:
            self.loaded = 0
        if y >= .075 and self.read:
            self.crossed = True


class Evidence:
    def __init__(self, code):
        self.code = code
        self.targets = SETTLE.get(code, ())
        self.pairs = CONTACT.get(code, ()) + SUPPORT.get(code, ())
        self.tail = deque(maxlen=TAIL)
        self.peaks = dict.fromkeys(self.pairs, 0.)
        self.missing = set()
        self.frames = 0
        self.finite = True

    def push(self, positions, forces):
        # object_speed() refreshes these copied world positions after advance.
        self.frames += 1
        xyz, loads = {}, {}
        for name in self.targets:
            if name not in positions:
                self.missing.add(name)
                continue
            p = np.asarray(positions[name], dtype=float)
            if p.shape != (3,) or not np.isfinite(p).all():
                self.finite = False
                continue
            xyz[name] = p.copy()
        for key in self.pairs:
            if key not in forces:
                self.missing.add(key)
                continue
            value = float(forces[key])
            if not math.isfinite(value):
                self.finite = False
                continue
            loads[key] = value
            self.peaks[key] = max(self.peaks[key], value)
        self.tail.append((xyz, loads))

    def inspect(self):
        reasons = ["missing:" + s for s in sorted(self.missing)]
        if not self.finite:
            reasons.append("nonfinite_physics")
        if self.frames < TAIL:
            reasons.append("short_trace")
        drift, counts = {}, {}
        for key in self.targets:
            samples = np.asarray([xyz[key] for xyz, _ in self.tail if key in xyz])
            if len(samples) != TAIL:
                continue
            diameter = float(np.linalg.norm(samples[:, None] - samples[None, :], axis=-1).max())
            drift[key] = round(1000 * diameter, 5)
            if diameter > DRIFT_M:
                reasons.append("moving:" + key)
        for key in self.pairs:
            counts[key] = sum(loads.get(key, 0.) > EPS_N for _, loads in self.tail)
            if key in SUPPORT.get(self.code, ()) and counts[key] < TAIL // 2:
                reasons.append("unsupported:" + key)
            if key in CONTACT.get(self.code, ()) and self.peaks[key] <= EPS_N:
                reasons.append("no_contact:" + key)
        if self.code == "A05" and any(counts.values()):
            reasons.append("still_holding_peg")
        if self.code == "O03" and any(counts.values()):
            reasons.append("still_pressing_lid")
        return reasons, dict(samples=self.frames, tail_span_mm=drift,
                             peak_n=self.peaks, tail_contact_frames=counts)


def observed_recovery(trace, snag_m, stroke_m):
    """Reconstruct a loaded reversal and upward escape after first reaching the fold.
    Columns: time, two left loads, two right loads, shear, z, body drift, travel.
    """
    a = np.asarray(trace, dtype=float)
    if a.ndim != 2 or a.shape[1] != 9 or not np.isfinite(a).all():
        return False
    crossing = np.flatnonzero(a[:, 8] >= snag_m)
    if not len(crossing) or np.any(np.diff(a[:, 0]) <= 0):
        return False
    first = crossing[0]
    z, progress = a[first, [6, 8]]
    reverse = False
    for row in a[first + 1:-1]:
        if min(row[1:3]) < 1.5:
            continue
        if not reverse:
            reverse = row[5] < -.18
        elif row[8] >= progress + .0003:
            reverse = False
        elif progress - row[8] >= .0078 and row[6] - z >= .0016:
            return bool(a[-1, 8] >= stroke_m - .004)
    return False


def physics_checks(code, ctx, metrics):
    """Auxiliary diagnostics. Never use predicted class, audio channel or phase."""
    result = {}
    if code == "A01":
        pre = ctx.ep_spec.params["pre_fill_drops"]
        received = len(ctx.received)
        # The scripted fallback can weld a fully closed but unloaded jaw to
        # the handle. Only pre-weld readings can substantiate this grasp.
        loads = np.asarray(ctx.pinch_loads, dtype=float)
        valid = loads.ndim == 2 and loads.shape[1] == 2 and loads.size > 0 and np.isfinite(loads).all()
        metrics["handle_load_at_lock_n"] = loads[-1].tolist() if valid else None
        result["handle_contact_at_lock"] = valid and loads[-1].max() > EPS_N
        result["released_pitcher"] = not ctx.handle_locked and ctx.release_up is not None
        result["volume_in_range"] = abs(received - ctx.target_parcels) <= 2 and received - pre >= 3
        result["mass_consistent"] = (0 <= pre <= ctx.next_parcel
                                     and set(ctx.received) == set(range(ctx.next_parcel))
                                     and not ctx.in_flight
                                     and set(ctx.wetting_points) == {str(i) for i in range(pre, ctx.next_parcel)})
        metrics["flow_period_control_ticks"] = ctx.pour_ticks
    elif code == "A02":
        result["count_and_retention"] = (
            metrics["pills_in_cup"] == ctx.ep_spec.params["n_target"]
            and metrics["retained_in_jar"] + metrics["pills_in_cup"] == metrics["loaded"])
        # Check actual identities too. A pellet left in the jar cannot be
        # silently exchanged with a spilled one while preserving total counts.
        from .task_kit import obj_pos
        cup = obj_pos(ctx, "steel_cup")
        offsets = [obj_pos(ctx, f"pill_{i}") - cup for i in range(metrics["loaded"])]
        inside = {i for i, p in enumerate(offsets) if .001 < p[2] < .116 and np.linalg.norm(p[:2]) < .036}
        result["released_match"] = inside == set(ctx.unpacked)
    elif code == "A03":
        # Independent of the controller's guessed label and stroke counter.
        from .task_kit import obj_pos, obj_quat_xyzw, quat_up_z
        from .aud03_sorting import ZONE_X, Y
        for i, label in enumerate(ctx.ep_spec.params["contents"]):
            name = f"tin_{i}"
            p = obj_pos(ctx, name)
            result[name + "_placed"] = (np.linalg.norm(p[:2] - (ZONE_X, Y[label])) < .035
                                        and abs(p[2]) < .012 and quat_up_z(obj_quat_xyzw(ctx, name)) > .93)
    elif code == "A05":
        goal = ctx.ep_spec.params["target_hz"]
        result["released_tuning"] = (not ctx.clutched and ctx.gear_parked and ctx.bearing_hz > 0
                                     and abs(1200 * math.log2(ctx.bearing_hz / goal)) < 1)
    elif code == "T03":
        result["all_ink_removed"] = bool(np.all(ctx.erased)) and len(ctx.erased) == 4
    elif code == "T05":
        result["ordered_swipe"] = ctx.swipe_trace.complete
    elif code == "T06":
        from .tac_06_bimanual_zipper import STROKE
        result["snag_then_clear"] = observed_recovery(
            ctx.trace, STROKE * ctx.ep_spec.params["snag_y_frac"], STROKE)
    elif code == "O01":
        result["physical_gap"] = 0 <= metrics["remaining_gap_m"] <= .0015
        result["engaged_before_clutch"] = ctx.bit_engaged
    elif code == "O02":
        result["both_ends_retained"] = all(ctx.slot_ends) and not ctx.slot_rebounded
        result["unload_after_click"] = (ctx.click_time_s is not None and ctx.release_time_s is not None
                                        and 0 <= ctx.release_time_s - ctx.click_time_s <= 1.)
    elif code == "O03":
        result["seal_gap"] = 0 <= ctx.lid_dh <= .001
    elif code in ("O04", "O05"):
        metrics["mechanism_ticks"] = list(ctx.cycle.steps)
        result["ordered_mechanism"] = ctx.cycle.stage == 4
    return {k: bool(v) for k, v in result.items()}


def capture_issues(capture, n, bimanual, touch):
    """Frame-level checks before HDF5 creation. Never synthesize missing observations."""
    errors = []
    required = ["states", "actions", "scene", "wrist", "pointcloud", "jaw_force", "contact_aux", "proprio_extra"]
    if bimanual:
        required.extend(("wrist_left", "wrist_right"))
    if touch:
        required.extend(("tactile_left", "tactile_right", "depth_left", "depth_right"))
    streams = {k: getattr(capture, k) for k in required}
    if touch and bimanual:
        if set(capture.quad_rgb) not in PAD_KEYS or set(capture.quad_rgb) != set(capture.quad_depth):
            errors.append("missing_quad_pads")
        streams.update({"pad_rgb:" + k: v for k, v in capture.quad_rgb.items()})
        streams.update({"pad_depth:" + k: v for k, v in capture.quad_depth.items()})
    for name, frames in streams.items():
        if len(frames) != n or not n:
            errors.append("length:" + name)
            continue
        shape = np.shape(frames[0])
        if any(np.shape(f) != shape or not np.size(f) or not np.isfinite(f).all() for f in frames):
            errors.append("invalid:" + name)
        if name in ("contact_aux", "jaw_force") and shape != ((5,) if name == "contact_aux" else (6,)):
            errors.append("shape:" + name)
        if name == "actions" and shape != ((14,) if bimanual else (8,)):
            errors.append("action_shape")
        if name == "states":
            compact = capture.contract["state_mode"] == "real8"
            width = (14 if bimanual else 8) if compact else (40 if bimanual else 22)
            if shape != (width,):
                errors.append("state_shape")
        if name == "pointcloud" and (len(shape) != 2 or shape[-1] != 6):
            errors.append("cloud_shape")
        elif name == "pointcloud" and any(not np.any(np.asarray(f)[..., :3]) for f in frames):
            errors.append("empty_geometry")
        if name in ("scene", "wrist", "wrist_left", "wrist_right"):
            if len(shape) != 3 or shape[2] != 3 or min(shape[:2]) < 224:
                errors.append("image_shape:" + name)
        if name.startswith(("pad_rgb:", "tactile_")):
            if len(shape) != 3 or shape[2] != 3 or min(shape[:2]) < 224:
                errors.append("touch_shape:" + name)
            depth = streams.get(name.replace("pad_rgb:", "pad_depth:").replace("tactile_", "depth_"))
            if depth is not None and len(depth) and np.shape(depth[0]) != (*shape[:2], 1):
                errors.append("depth_shape:" + name)
    return errors


def decide(plan, draw, result, *, headless, bimanual, touch):
    native = bool(result["success"])
    reasons, observations = result.pop("evidence_v2")
    extra = result.pop("checks_v2")
    if not native:
        reasons.append("native_failure")
    reasons.extend(k for k, passed in extra.items() if not passed)
    n = observations["samples"]
    if len(result["times"]) != n or not np.allclose(result["times"], np.arange(1, n+1)/30., rtol=0, atol=1e-8):
        reasons.append("bad_clock")
    for k in ("forces", "activities", "speeds"):
        if len(result[k]) != n or not np.isfinite(result[k]).all():
            reasons.append("invalid:" + k)
    if not headless and native:
        reasons.extend(capture_issues(result["capture"], n, bimanual, touch))
    result["metrics"]["collection_v2"] = dict(
        protocol=PROTOCOL, split=plan.split, code=plan.code, axis=plan.axis, cell=draw.cell,
        slot=draw.slot, retry=draw.attempt, native_pass=native, reasons=reasons,
        evidence=observations, auxiliary=extra, reset=draw.spec,
        scope="scripted_demonstration", limitation=CAVEATS.get(plan.code),
    )
    result["success"] = not reasons
    plan.finish(draw, result["success"])


def verify_written(writer, index, n, seed):
    """Read back the schema actually consumed by Twin26, including per-sensor time."""
    group = writer[f"episode_{index:04d}"]
    doc = json.loads(group.attrs["meta"])
    audit = doc["metrics"]["collection_v2"]
    if (not doc["success"] or not audit["native_pass"] or audit["reasons"]
            or audit["reset"]["seed"] != seed or doc["spec"]["seed"] != seed):
        raise ValueError("invalid episode admission or seed")
    ts = np.arange(n, dtype=float) / 30.
    if not np.array_equal(group["timestamp"][:], ts):
        raise ValueError("HDF5 timestamp mismatch")
    for key in ("action", "observation.state", "observation.images.scene", "observation.images.wrist"):
        if len(group[key]) != n:
            raise ValueError(f"short HDF5 stream: {key}")
    root = group["observation.sensors"]
    if "diagnostics:contact_aux" in root or "assessment/contact_aux" not in group:
        raise ValueError("contact truth must be isolated from observations")
    if doc["robot_mode"] == "aloha_bimanual":
        for side in ("left", "right"):
            if len(group["observation.images.wrist_" + side]) != n:
                raise ValueError("short bimanual wrist stream")
        if doc["sim2real_contract"].get("tactile_type", "none") != "none":
            if not any(all(f"{kind}:{name}" in root for name in keys
                           for kind in ("tactile", "tactile_depth")) for keys in PAD_KEYS):
                raise ValueError("missing bimanual tactile stream")
    if root["audio:mic/values"].shape != (n, 64, 16, 1):
        raise ValueError("HDF5 audio shape mismatch")
    streams = dict(root.items())
    streams["assessment/contact_aux"] = group["assessment/contact_aux"]
    for key, sensor in streams.items():
        timing = sensor["timing"][:]
        if (len(sensor["values"]) != n or timing.shape != (n, 4)
                or not (timing[:, :3] == ts[:, None]).all() or not (timing[:, 3] == 1).all()):
            raise ValueError(f"misaligned HDF5 sensor: {key}")
    manifest = json.loads(writer.attrs["manifest"])
    manifest.update(chunk_size=8, observation_phase="post_action")
    for dest in (writer, writer["meta"]):
        dest.attrs["manifest"] = json.dumps(manifest, sort_keys=True)
    writer.flush()
