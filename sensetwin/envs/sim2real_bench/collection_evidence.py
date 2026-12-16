"""Validate captured sensor streams and HDF5 timing."""
import json
import numpy as np

PAD_KEYS = (
    {"screen_left_l", "screen_left_r", "screen_right_l", "screen_right_r"},
    {"left_pad_left", "left_pad_right", "right_pad_left", "right_pad_right"},
)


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
