"""Pilot-only multimodal shards. Keep task verdicts separate from observation integrity."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

from sensetwin.envs.sim2real_bench.current import LOCK, digest
from sensetwin.envs.sim2real_bench.sim26_registry import resolve_task
from sensetwin.envs.sim2real_bench.tactile_diff import compute_tactile_diff_u8
from sensetwin.learning.twin26.contracts import codec_for_robot_mode
from sensetwin.learning.twin26.data_manifest import _decode_policy_actions
from sensetwin.learning.twin26.dataset_protocol import Twin26WindowDataset
from .arm_pilots import PILOTS, TOOLS, protocol
from .visual_assets import FIDELITY, SUBJECTS, check_visual
from .geometry import CAMS, FLOW_CAMS, fuse, validate_rig
from .signals import (
    DUAL,
    SINGLE,
    MATERIALS,
    contact_audio,
    neote_frames,
    newton_contacts,
    organize,
    pre_action_mel,
    xense_frames,
)
from .geometry import newton_rig
from .fixture_data import FIXTURES, FixtureDataset
from .kinematic import KinematicDataset, PAD_IDS, tuning_mel
from .mill_data import MillDataset
from .tool_data import ToolDataset
from .jet_data import FlowDataset
from .bead_data import BeadDataset

CABINET_SCHEMA = "twin26.multimodal.cabinet_diagnostic.v1"
AUX_FORCE = {
    "A02": ("beads", "bead_force", "A02_mean_bead_contact_cup_bottle"),
    "O01": ("tool", "tool_force", "O01_observed_axial_force"),
    "A04": ("button", "button_force", "mill_v2_total_button_force"),
}
RAW_AUDIO_GROUPS = {
    "A01": "jet",
    "A02": "beads",
    "O01": "tool",
    "A03": "tins",
    "A04": "mill",
    "A05": "tuning",
}


def pilot_layout(task, arm_pilot=None, *, historical_pads=False):
    if arm_pilot is not None:
        if PILOTS.get(task.code) != arm_pilot:
            raise ValueError("Unknown whole-arm pilot")
        if task.code in ("O05", "A05"):
            return ("joint", 14, 14, (0, 1, 2, 3))
        return ("joint", 8, 8, (0, 1))
    dual = task.embodiment == "piper_neote"
    if task.code == "A01":
        return "flow_process", 4, 2, ()
    if task.code == "A02":
        return "bottle_velocity", 8, 3, ()
    if task.code == "O01":
        return "tool_velocity", 2, 2, ()
    if task.code == "A04":
        return "button_displacement", 8, 1, ()
    if task.code == "A05":
        return "prescribed_tool", 16, 13, PAD_IDS
    dim = FIXTURES.get(task.code, 14 if dual else 8)
    if task.track == "geometric" and not historical_pads:
        return "joint", dim, dim, ()
    return ("jaw_fixture" if task.code in FIXTURES else "joint"), dim, dim, tuple(range(4 if dual else 2))


def read_native(path, dual, *, geometry_only=False):
    with np.load(path / "pilot.npz", allow_pickle=False) as src:
        data = {k: src[k] for k in src.files}
    trace_name = "camera_stream.npz" if (path / "camera_stream.npz").is_file() else "contact_stream.npz"
    with np.load(path / trace_name, allow_pickle=False) as trace:
        data["K"], data["T"], data["timing"] = newton_rig(data, trace)
        if not geometry_only and trace_name == "contact_stream.npz":
            data["contacts"] = newton_contacts(trace, len(data["x"]), dual)
            data["jaw"] = trace["jaw_force_n"]
            data["phase"] = trace["phase"]
        data["render"] = json.loads(str(trace["render"]))
        data["render"]["original_depth_label"] = json.loads(str(data["specs"]))["depth:scene"][
            "coordinate_frame"
        ]
    codec = codec_for_robot_mode("aloha_bimanual" if dual else "franka_robotiq")
    data["state"] = codec.sim_state_to_policy_state(data["x"])
    data["target"] = _decode_policy_actions(data["action"], data["x"].shape[-1], codec)
    data["source"] = "newton_ovrtx_pre_action"
    data["hashes"] = {name: digest(path / name) for name in ("pilot.npz", trace_name)}
    return data


def save(parent, key, values):
    return parent.create_dataset(
        key,
        data=values,
        compression="lzf",
        shuffle=True,
        chunks=(1, *values.shape[1:]) if values.ndim >= 3 else True,
    )


def write_sensors(group, data, task, directions, device, *, cabinet_diagnostic=False, geometry_only=False):
    dual = task.embodiment == "piper_neote"
    n = len(data["state"])
    sensors = group.create_group("observation.sensors")
    for j, name in enumerate(data["cameras"]):
        save(group, "observation.images." + name, data["rgb"][:, j])
        depth = sensors.create_group("depth:" + name)
        depth.attrs.update(
            depth_kind="optical_axis_z", units="mm", invalid=0, pose="OpenGL_camera_to_world_m"
        )
        save(depth, "values", data["depth_mm"][:, j])
        save(depth, "valid", data["depth_mm"][:, j] > 0)
        depth["K"] = data["K"][j]
        depth["camera_to_world_m"] = data["T"][:, j]
        depth["timing"] = data["timing"][:, j]
    pc = sensors.create_group("pointcloud_fused:workspace")
    pc.attrs.update(units="XYZ_m_RGB_0_1", sampling="uniform_valid_pixels_without_replacement")
    xyz = pc.create_dataset("values", (n, 2048, 6), dtype="f4", chunks=(1, 2048, 6), compression="lzf")
    pix = pc.create_dataset("source_pixel", (n, 2048), dtype="i4", chunks=(1, 2048), compression="lzf")
    for k in range(n):
        xyz[k], pix[k] = fuse(data["rgb"][k], data["depth_mm"][k], data["T"][k], directions, k)
    if geometry_only:
        return
    pad_ids = pilot_layout(task, data["render"].get("arm_pilot"), historical_pads=True)[3]
    if task.code == "A01":
        flow = sensors.create_group("flow:jet")
        flow.attrs.update(units="mL/s", columns="outlet arrival")
        flow["values"] = data["flow"]
    if task.code in AUX_FORCE and not pad_ids:
        name, key, origin = AUX_FORCE[task.code]
        force = sensors.create_group("force:" + name)
        force.attrs.update(units="N", source=origin)
        force["values"] = data[key]
    elif pad_ids or cabinet_diagnostic:
        rows, loads, rejected = organize(data["contacts"], n, dual)
        save(group, "native/contact_rows", data["contacts"]).attrs["columns"] = "step pad x_mm y_mm normal_N"
        group["native/contact_rows"].attrs["excluded_from_face"] = rejected
        group["native/normal_load_N"] = loads[:, pad_ids]
    if "jaw" in data:
        save(sensors, "force:jaw_6d/values", data["jaw"])
    if "phase" in data:
        group["native/phase"] = np.asarray(data["phase"], dtype=h5py.string_dtype())
    for j in () if cabinet_diagnostic else pad_ids:
        name = (DUAL if dual else SINGLE)[j]
        points = rows[rows[:, 1] == j]
        if "stack" in data:
            from .stack_data import expose

            images, ref, peaks = expose(data["stack_window"], n, j, device)
        elif dual:
            images, ref, peaks = neote_frames(points, n, j)
        else:
            images, ref, peaks = xense_frames(
                points,
                n,
                j,
                device,
                surfaces=data["surface_index"] if task.code in ("A01", "A02", "A03", "A04", "O01") else None,
                gap_model=data["gap_model"] if task.code in ("A01", "A02", "A04", "O01") else None,
            )
        pad = sensors.create_group("tactile_raw:" + name)
        pad.attrs.update(
            source="S3_FEM_NeoTe_D" if dual else "G1_FEM_Xense_Taxim",
            hardware_calibrated=False,
            signal="normal_traction_simulation",
        )
        if "stack" in data:
            pad.attrs.update(surface_model="D01_chamfered_cube_240Hz", exposure_ticks=8, driver_hz=240)
        elif task.code == "A01":
            pad.attrs["surface_model"] = "pitcher_ear_collision_hulls"
        elif task.code == "A03":
            pad.attrs["surface_model"] = "native_40_sided_prism"
        elif task.code == "A02":
            pad.attrs["surface_model"] = "native_24_sided_bottle_barrel"
        elif task.code == "A04":
            pad.attrs["surface_model"] = "mill_v2_128_sided_inlay"
        elif task.code == "O01":
            pad.attrs["surface_model"] = "go2_retained_contact_hull"
        elif not dual:
            pad.attrs["assumed_shoe_radius_mm"] = 100.0
        pad["reference"] = ref
        pad["peak_mm"] = peaks
        save(pad, "values", images)
        diff = sensors.create_dataset(
            "tactile_diff:" + name + "/values",
            images.shape,
            dtype="u1",
            chunks=(1, 224, 224, 3),
            compression="lzf",
        )
        for k in range(0, n, 32):
            diff[k : k + 32] = compute_tactile_diff_u8(images[k : k + 32], ref)
    mic = sensors.create_group("audio:mic")
    if "pcm" in data:
        pcm = data["pcm"]
        if task.code in ("A01", "O01"):
            mel = data["mel"]
        elif task.code in ("A02", "A03"):
            mel = pre_action_mel(data[RAW_AUDIO_GROUPS[task.code]]["pcm"].astype("f") / 32768.0)[1:]
        elif task.code in RAW_AUDIO_GROUPS:
            mel = tuning_mel(data[RAW_AUDIO_GROUPS[task.code]]["pcm"])
        else:
            mel = pre_action_mel(pcm)
        mic.attrs.update(source=data["audio_source"])
        if "stack" in data:
            mic.attrs.update(driver_hz=240, driver_delay_samples=200, material=MATERIALS["D01"])
            mic["energy_J"] = data["stack"]["impacts"].sum(axis=1)
        if "swipe_pads" in data:
            mic.attrs.update(
                driver_hz=120, material=MATERIALS["T05"], stiffness_N_m=25000.0, driver_delay_samples=400
            )
            mic["energy_J"] = data["energy"]
        if data["render"].get("arm_pilot") == "piper-cell":
            mic.attrs.update(driver_hz=4000, driver_delay_samples=12)
        elif data["render"].get("arm_pilot") and task.code not in RAW_AUDIO_GROUPS:
            rate = protocol(task.code, data["render"]["arm_pilot"]).RATE
            mic.attrs.update(
                driver_hz=rate,
                material=MATERIALS[task.code],
                stiffness_N_m=25000.0,
                driver_delay_samples=48000 // rate,
            )
            mic["energy_J"] = data["energy"]
    else:
        material = MATERIALS[task.code]
        pcm, mel, impulses, stiffness = contact_audio(loads, material)
        mic.attrs.update(
            source="worldsonus_modal_force_input", material=material, stiffness_N_m=stiffness, driver_hz=30
        )
        mic["energy_J"] = impulses
    mic.attrs.update(sample_rate=48000, timing="packet_ending_at_decision", waveform_origin="decision_0")
    if task.code == "O01" and data["render"].get("arm_pilot"):
        mic.attrs.update(
            timing="packet_ending_320_samples_before_decision",
            waveform_origin="decision_0_minus_320_samples",
            latency_samples=320,
        )
    mic["waveform"] = pcm
    save(mic, "values", mel)


def write_shard(
    output, task, record, data, *, episode, instruction, device="cuda:0",
    cabinet_failure=None, historical_stack=False,
):
    if historical_stack and task.code != "D01":
        raise ValueError("Only the archived stack comparison uses historical sensors")
    geometry_only = task.track == "geometric" and cabinet_failure is None and not historical_stack
    if geometry_only and any(key in data for key in ("stack", "pcm", "jaw", "contacts")):
        raise ValueError("Expected a camera-only D-series source")
    if (
        record.get("passed") is not True
        or record.get("code") != task.code
        or record.get("task_id") != task.task_id
        or record.get("version") != task.version
        or record.get("lock_sha256") != digest(LOCK)
        or task.mode != "simulate"
    ):
        raise ValueError("Expected successful current-version expert and matching lock")
    dual = task.embodiment == "piper_neote"
    n = len(data["state"])
    if record.get("pad_pilot") != data["render"].get("pad_pilot") or bool(record.get("pad_pilot")) != (
        "swipe_pads" in data
    ):
        raise ValueError("Unexpected T05 pad source")
    arm_pilot = record.get("arm_pilot")
    tools = set(TOOLS.values()).intersection(data)
    if arm_pilot != data["render"].get("arm_pilot") or tools != (
        {TOOLS.get(task.code)} if arm_pilot else set()
    ):
        raise ValueError("Mismatched arm-pilot capture")
    space, state_dim, action_dim, _ = pilot_layout(task, arm_pilot)
    if (
        n < 8
        or not instruction
        or any(
            a.shape != (n, dim) or not np.isfinite(a).all()
            for a, dim in ((data["state"], state_dim), (data["target"], action_dim))
        )
    ):
        raise ValueError("Invalid control stream or missing instruction")
    if record.get("controller_pilot") != data["render"].get("controller_pilot"):
        raise ValueError("Mismatched expert and physical capture controller")
    directions, checks = validate_rig(data, dual)
    meta = dict(
        schema="twin26.multimodal.pilot.v1",
        observation_phase="pre_action",
        space=space,
        representation="absolute",
        control_hz=30,
        source=dict(
            task_id=task.task_id,
            task_version=task.version,
            code=task.code,
            case=record["case"],
            lock_sha256=record["lock_sha256"],
            episode=episode,
            evidence=data["hashes"],
            capture=data["source"],
        ),
        robot=None if task.code == "A01" else dict(name=task.embodiment),
        render=data["render"],
        plane_checks=checks,
        sim2real_contract=dict(
            collection_split="pilot",
            observation_phase="pre_action",
            modality_requirement=(
                "all"
                if arm_pilot
                else {
                    "A01": "audio_process",
                    "A02": "rigid_grasp_without_pad_forces",
                    "O01": "no_optical_pads",
                    "A04": "no_optical_contact",
                    "A05": "right_tactile_only",
                }.get(task.code, "all")
            ),
            hardware_calibrated=False,
        ),
    )
    if geometry_only:
        meta["sim2real_contract"]["modality_requirement"] = "geometry_only"
    if arm_pilot:
        meta["robot"] = dict(
            name=protocol(task.code, arm_pilot).ASSEMBLY, registry_embodiment=task.embodiment
        )
    if cabinet_failure is not None:
        if task.code != "D04" or "outside the finite-element model range" not in cabinet_failure:
            raise ValueError("Unexpected cabinet failure")
        meta.update(schema=CABINET_SCHEMA, space="cabinet_diagnostic", optical_failure=cabinet_failure)
        meta["sim2real_contract"]["modality_requirement"] = "optical_failed"
    with h5py.File(output, "x") as h:
        h.attrs["manifest"] = json.dumps(meta, ensure_ascii=False)
        ep = h.create_group("episode_0000")
        ep.attrs["meta"] = json.dumps(dict(control_hz=30, instruction=instruction), ensure_ascii=False)
        ep["timestamp"] = data["timing"][:, 0, 2]
        ep["observation.state"] = data["state"].astype("f")
        ep["action"] = data["target"].astype("f")
        ep.create_group("native")
        if "flange" in data:
            ep["native/flange"] = data["flange"]
        ep["native/state"] = data["x"]
        ep["native/command"] = data["action"]
        if task.code in RAW_AUDIO_GROUPS:
            native_group = RAW_AUDIO_GROUPS[task.code]
            for key, values in data[native_group].items():
                ep[f"native/{native_group}/" + key] = values
        if task.code == "A02" and not arm_pilot:
            ep["native/beads/forces"].attrs["columns"] = "steel_cup_N bottle_N"
            ep["native/beads/series"].attrs[
                "columns"
            ] = "across_m up_m tilt_rad bead_xyz_m[6,3] across_m_s up_m_s tilt_rad_s"
        if task.code == "A03":
            ep["native/tins/surfaces"].attrs["columns"] = (
                "decision pad tin center_relative_to_jaw_mm_xyz local_to_pad_axes_R_row_major"
                if arm_pilot
                else "decision pad tin center_relative_to_jaw_mm_xyz local_to_world_R_row_major"
            )
        if task.code == "A04":
            ep["native/mill/button"].attrs["columns"] = (
                "mean_pad_mm button_mm total_force_N powered"
                if arm_pilot
                else "fingertip_mm button_mm total_force_N powered"
            )
        if task.code == "A05":
            ep["native/tuning/substeps"].attrs["columns"] = "zero_based_tick pad_id x_mm y_mm normal_N"
        if "stack" in data:
            from .stack_data import PAIR_NAMES

            if task.code != "D01":
                raise ValueError("Unexpected stack sensor source")
            stack = ep.create_group("native/stack")
            for key, array in data["stack"].items():
                stack[key] = array
            stack["driver"].attrs.update(pairs=" ".join(PAIR_NAMES), columns="normal_N closing_m_s equivalent_mass_kg")
            stack["impacts"].attrs.update(units="J", pairs=" ".join(PAIR_NAMES), first_driver_row=8)
        if "swipe_pads" in data:
            ep["native/swipe_pads"] = data["swipe_pads"]
            ep["native/swipe_pads"].attrs[
                "columns"
            ] = "normal_LR_N shear_LR_N z_LR_N goal_xyz_m correction_mm"
        if arm_pilot:
            tool = TOOLS[task.code]
            native = ep.create_group("native/" + tool)
            for key, values in data[tool].items():
                save(native, key, values)
        if task.code in FIXTURES:
            for key in (
                "motor_controls",
                "rotation_controls",
                "decision_ticks",
                "finger_velocity",
                "force_stream",
            ):
                if key in data:
                    ep["native/" + key] = data[key]
        write_sensors(
            ep, data, task, directions, device,
            cabinet_diagnostic=cabinet_failure is not None, geometry_only=geometry_only,
        )


def check_geometry_profile(h, report):
    """Only validated D-series camera-only records are exempt from touch and audio audits."""
    meta = json.loads(h.attrs["manifest"])
    task = resolve_task(meta["source"]["task_id"])
    names = CAMS[int(task.embodiment == "piper_neote")]
    ep = h["episode_0000"]
    if (
        task.track != "geometric"
        or task.code != report["code"]
        or meta["space"] != "joint"
        or meta["sim2real_contract"].get("modality_requirement") != "geometry_only"
        or set(ep["observation.sensors"]) != {"pointcloud_fused:workspace", *("depth:" + name for name in names)}
        or set(ep["native"]) != {"state", "command"}
    ):
        raise ValueError("Invalid D-series geometry-only archive")


def readback(path, *, expected=None, cabinet_failure=None):
    """Inspect the file without permitting pilots at any official training entry."""
    with h5py.File(path, "r") as h:
        meta = json.loads(h.attrs["manifest"])
        src = meta["source"]
        task = resolve_task(src["task_id"])
        if task.code in SUBJECTS and (expected or meta["render"].get("fidelity") != "collision_geometry"):
            check_visual(task.code, meta["render"])
        diagnostic = cabinet_failure is not None
        if diagnostic and (task.code != "D04" or meta.get("optical_failure") != cabinet_failure):
            raise ValueError("Missing or changed D04 failure evidence")
        if expected and any(src.get(key) != value for key, value in expected.items()):
            raise ValueError("Stale shard, case, evidence or episode")
        if (
            src["code"] != task.code
            or meta.get("schema") != (CABINET_SCHEMA if diagnostic else "twin26.multimodal.pilot.v1")
            or task.version != src["task_version"]
            or src["lock_sha256"] != digest(LOCK)
            or meta["sim2real_contract"]["collection_split"] != "pilot"
            or meta["observation_phase"] != "pre_action"
        ):
            raise ValueError("Unexpected archive source, phase or version")
        ep = h["episode_0000"]
        s = ep["observation.sensors"]
        n = len(ep["action"])
        dual = task.embodiment == "piper_neote"
        ts = ep["timestamp"][:]
        if n < 8 or ts.shape != (n,) or not np.isfinite(ts).all():
            raise ValueError("Invalid clock or truncated episode")
        if "stack" in ep["native"] or "stack_profile" in meta["render"] or "stack.npz" in src["evidence"]:
            from .stack_data import verify as verify_stack

            verify_stack(ep, meta)
        if meta.get("render", {}).get("pad_pilot") or "swipe_pads" in ep["native"]:
            from .swipe_data import verify as verify_swipe

            verify_swipe(ep, meta)
        arm_pilot = meta.get("render", {}).get("arm_pilot")
        geometry_only = meta["sim2real_contract"].get("modality_requirement") == "geometry_only"
        space, state_dim, action_dim, pad_ids = pilot_layout(task, arm_pilot, historical_pads=not geometry_only)
        if arm_pilot:
            protocol(task.code, arm_pilot).verify_archive(ep, meta)
        if task.code in ("T01", "T04", "T05"):
            from .native_wrist import verify as verify_wrist

            verify_wrist(ep, meta["render"])
        if diagnostic:
            space = "cabinet_diagnostic"
        if meta["space"] != space:
            raise ValueError("Pilot control space mismatch")
        for key, dim in (("observation.state", state_dim), ("action", action_dim)):
            if ep[key].shape != (n, dim) or not np.isfinite(ep[key][:]).all():
                raise ValueError("Invalid robot signal")
        if not np.allclose(np.diff(ts), 1 / 30, rtol=0, atol=1e-6):
            raise ValueError("Uneven clock")
        clock = None
        camstats = {}
        names = FLOW_CAMS if task.code == "A01" and not arm_pilot else CAMS[int(dual)]
        for name in names:
            d = s["depth:" + name]
            image = ep["observation.images." + name]
            if (
                image.shape != (n, 224, 224, 3)
                or image.dtype != np.uint8
                or not np.ptp(image[::30])
                or d["values"].dtype != np.uint16
                or d["values"].shape != (n, 224, 224)
                or d.attrs["depth_kind"] != "optical_axis_z"
                or not np.allclose(d["timing"][:, 2], ts, rtol=0, atol=1e-6)
            ):
                raise ValueError("Invalid depth clock or resolution")
            times = d["timing"][:]
            if (
                times.shape != (n, 4)
                or not np.isfinite(times).all()
                or not (times[:, 3] == 1).all()
                or (np.diff(times[:, :3], axis=-1) < -1.0e-7).any()
                or not np.allclose(times[:, 2], ts, rtol=0, atol=1e-6)
                or (clock is not None and not np.allclose(times, clock, rtol=0, atol=1.0e-6))
            ):
                raise ValueError("Different camera exposure clock")
            clock = times
            if not np.array_equal(d["values"][:] > 0, d["valid"][:]):
                raise ValueError("Depth mask mismatch")
            camstats[name] = dict(focal_px=float(d["K"][0, 0]), mean_rgb=float(image[::30].mean()))
        # Reconstruct independent frames from on-disk source pixels and calibration.
        from .geometry import rays, plane_check, require_lab

        dep = [s["depth:" + name] for name in names]
        K = np.stack([d["K"][:] for d in dep])
        require_lab(K, dep[0]["camera_to_world_m"][:])
        directions = rays(K)
        for i in (0, n // 2, n - 1):
            rgb = np.stack([ep["observation.images." + name][i] for name in names])
            z = np.stack([d["values"][i] for d in dep])
            pose = np.stack([d["camera_to_world_m"][i] for d in dep])
            plane_check(z[0], directions[0], pose[0])
            points, ids = fuse(rgb, z, pose, directions, i)
            cloud = s["pointcloud_fused:workspace"]
            if not np.array_equal(ids, cloud["source_pixel"][i]) or not np.allclose(
                points, cloud["values"][i], rtol=0, atol=1e-6
            ):
                raise ValueError("Point cloud disagrees with RGB-D and pose")
        if geometry_only:
            check_geometry_profile(h, src)
            if (
                diagnostic
                or cloud["values"].shape != (n, 2048, 6)
                or cloud["source_pixel"].shape != (n, 2048)
            ):
                raise ValueError("Invalid D-series geometry-only archive")
            # A contact peak is undefined for this track. Use the midpoint for the preview.
            active = n // 2
            ds = Twin26WindowDataset(path, require_track_modalities=True, inspect_pilot=True)
            item = ds[active]
            if (
                len(ds) != n or not ds.manifest.has_pointcloud or ds.manifest.has_audio
                or ds.manifest.has_tactile or set(item["images"]) != set(names)
                or not np.array_equal(item["actions"][0].numpy(), ep["action"][active])
                or not np.array_equal(item["pointcloud"].numpy(), cloud["values"][active])
            ):
                raise ValueError("Loader lost D-series observations or action alignment")
            return dict(
                code=task.code, frames=n, contacts={}, excluded=None, cameras=camstats,
                audio=None, modality_requirement="geometry_only",
                shape={k: list(item[k].shape) for k in ("state", "actions", "pointcloud")},
                peak_frame=active, preview_selection="midpoint", render=meta["render"], source=src,
                sha256=digest(Path(path)), loadable=True, training_admitted=False,
            )
        pcm = s["audio:mic/waveform"][:]
        if (
            s["audio:mic"].attrs["sample_rate"] != 48000
            or len(pcm) != n * 1600
            or not np.any(pcm)
            or (
                task.code not in RAW_AUDIO_GROUPS
                and not np.allclose(s["audio:mic/values"][:], pre_action_mel(pcm), atol=1e-6)
            )
        ):
            raise ValueError("Missing or misaligned audio")
        counts = {}
        if task.code == "A01" and not arm_pilot:
            loads = s["flow:jet/values"][:]
        elif task.code in AUX_FORCE and not pad_ids:
            loads = s["force:" + AUX_FORCE[task.code][0] + "/values"][:]
            if "contact_rows" in ep["native"] or "normal_load_N" in ep["native"]:
                raise ValueError("Expected force signal without pad loads")
        else:
            loads = ep["native/normal_load_N"][:]
            if not np.allclose(organize(ep["native/contact_rows"][:], n, dual)[1][:, pad_ids], loads):
                raise ValueError("Inconsistent contact measurements")
        for j, pad_id in enumerate(() if diagnostic else pad_ids):
            name = (DUAL if dual else SINGLE)[pad_id]
            pad = s["tactile_raw:" + name]
            base = pad["reference"][:]
            if pad["values"].shape != (n, 224, 224, 3) or base.shape != (224, 224, 3):
                raise ValueError("Missing optical data")
            count = 0
            for i in range(0, n, 32):
                a = pad["values"][i : i + 32]
                if not np.array_equal(
                    compute_tactile_diff_u8(a, base), s["tactile_diff:" + name + "/values"][i : i + 32]
                ):
                    raise ValueError("Inconsistent tactile diff")
                count += int(np.any(a != base, axis=(1, 2, 3)).sum())
            if (loads[:, j] > 0).any() != bool(count):
                raise ValueError("Loaded pad with no response or phantom contact")
            counts[name] = count
        if pad_ids and not diagnostic and not any(counts.values()):
            raise ValueError("No optical response across any pads")
        if s["pointcloud_fused:workspace/values"].shape != (n, 2048, 6):
            raise ValueError("Missing point cloud")
        active = int(loads.max(1).argmax() if diagnostic else loads.sum(1).argmax())
        target = ep["action"][active]
        audio = str(s["audio:mic"].attrs["source"])
        dropped = int(ep["native/contact_rows"].attrs["excluded_from_face"]) if pad_ids else None
    if space != "joint":
        from .cabinet_data import CabinetDataset

        ds = (
            CabinetDataset(path)
            if diagnostic
            else {
                "A01": FlowDataset,
                "A02": BeadDataset,
                "O01": ToolDataset,
                "A04": MillDataset,
                "A05": KinematicDataset,
            }.get(task.code, FixtureDataset)(path)
        )
        item = ds[active]
        if len(ds) != n or not np.array_equal(item["actions"][0], target):
            raise ValueError("Inspection loader lost decision alignment")
    else:
        ds = Twin26WindowDataset(path, require_track_modalities=True, inspect_pilot=True)
        item = ds[active]
        if not (
            ds.manifest.has_tactile
            and ds.manifest.has_audio
            and ds.manifest.has_pointcloud
            and len(ds) == n
            and np.allclose(item["actions"][0].numpy(), target)
        ):
            raise ValueError("Loader lost modalities or action offset")
    return dict(
        code=task.code,
        frames=n,
        contacts=counts,
        excluded=dropped,
        cameras=camstats,
        audio=audio,
        shape={
            k: list(item[k].shape)
            for k in [
                "state",
                "actions",
                "pointcloud",
                (
                    "normal_load_N"
                    if diagnostic
                    else (
                        "tactile"
                        if pad_ids
                        else "flow_ml_s" if task.code == "A01" else AUX_FORCE[task.code][1] + "_N"
                    )
                ),
                "audio_mel",
            ]
        },
        peak_frame=active,
        render=meta["render"],
        source=src,
        sha256=digest(Path(path)),
        loadable=not diagnostic,
        **({"diagnostic_readback": True, "optical_failure": cabinet_failure} if diagnostic else {}),
        training_admitted=False,
    )


def read_replay(source, path, code):
    """Pre-action observations from a matched MuJoCo replay with identical joint states."""
    from .geometry import pinhole

    with np.load(path, allow_pickle=False) as replay:
        data = {
            k: replay[k] for k in replay.files
            if not (code in ("D05", "D07", "D08") and k == "contacts")
        }
    if code == "T08":
        data["x"] = data.pop("robot")
        n = len(data["x"])
        grip = np.load(source.with_name(source.stem + "_grip.npy"), allow_pickle=False)
        drive = np.load(source.with_name(source.stem + "_drive.npy"), allow_pickle=False)
        if len(grip) != len(drive) or len(grip) // 40 != n:
            raise ValueError("Invalid T08 motor targets")
        # The last 12 drive columns contain the commanded joint angles.
        # Preserve all 40 native targets, including both force limits.
        q = drive[: n * 40, -12:].reshape(n, 40, 2, 6)
        g = grip[: n * 40].reshape(n, 40, 2, 2).swapaxes(2, 3)
        data["action"] = np.concatenate([q, g], axis=-1)
        data["tail"] = len(grip) % 40
    else:
        with np.load(source, allow_pickle=False) as z:
            if code == "T04":
                data["x"] = data.pop("robot")
                cmd = data.pop("controls")
                n = len(data["x"])
                if len(cmd) != len(z["arm_rad"]) or len(cmd) // 2 != n:
                    raise ValueError("Incomplete T04 command group")
                data["action"] = cmd[: 2 * n].reshape(n, 2, 18)
                data["tail"] = len(cmd) % 2
            elif code in ("T01", "T05"):
                data["x"] = data.pop("robot")
                n = len(data["x"])
                cmd = z["ctrl"]
                if len(cmd) // 4 != n:
                    raise ValueError(f"Incomplete {code} command group")
                data["action"] = cmd[: 4 * n].reshape(n, 4, 18)
                data["tail"] = len(cmd) - n * 4
            elif code in ("T06", "T07"):
                data["x"] = data.pop("robot")
                data["action"] = z["commands" if code == "T06" else "action"]
                q0 = z["q0" if code == "T06" else "initial"]
                ref = np.vstack([q0[:16], z["state"][23:-1:24, :16]])
                if not np.array_equal(ref, data["x"]):
                    raise ValueError("Pre-action index mismatch")
            else:
                data["x"], data["action"] = z["x"], z["action"]
    if float(data["max_q_error"]) > 1e-7:
        raise ValueError("Drift between physics and camera trajectory")
    n, width = data["x"].shape
    if width not in (13, 15, 16):
        raise ValueError("Unknown replay robot mapping")
    dual = width == 16
    data["cameras"] = CAMS[int(dual)]
    data["K"] = np.stack([pinhole(112 / np.tan(np.deg2rad(f) / 2)) for f in data["fov"]])
    t = np.arange(n) / 30
    data["timing"] = np.broadcast_to(
        np.column_stack((t, t, t, np.ones(n)))[:, None, :], (n, len(data["cameras"]), 4)
    ).copy()
    for source_key, dest in (("x", "state"), ("action", "target")):
        q = data[source_key]
        if code == "T08" and source_key == "action":
            q = q[:, 0]
        if code in ("T01", "T04", "T05"):
            mapped = q[:, :8].copy() if source_key == "x" else q[:, -1, ::2][:, :8].copy()
            g = mapped[:, 7]
            mapped[:, 7] = 2 * (0.0057 + 0.037 * np.cos(g) - 0.044 * np.sin(g))
            data[dest] = mapped.astype("f")
        elif dual:
            # A T07 command additionally carries a force limit. Keep the entire
            # command under native/command, separate from the 14 joint targets.
            joints = q.reshape(n, 2, -1)[:, :, :7].copy()
            if source_key == "action" and code == "T06":
                joints[:, :, 6] *= 0.001
            data[dest] = joints.reshape(n, 14).astype("f")
        else:
            mapped = q[:, :8].copy()
            g = q[:, 7]
            mapped[:, 7] = 2 * (0.0436434 - 0.038209 + 0.038209 * np.cos(g) - 0.042505 * np.sin(g))
            data[dest] = mapped.astype("f")
    from .studio import FELT_SHA

    data["source"] = "mujoco_reintegrated_pre_action"
    data["render"] = dict(
        backend="mujoco_egl",
        fidelity="collision_geometry",
        lab_surface_sha256=FELT_SHA,
        depth_samples=1,
        studio="lab_felt_v5_heightfield",
        virtual_wrist=True,
        max_q_error=float(data["max_q_error"]),
        fov=data["fov"].tolist(),
    )
    if code in ("T01", "T04", "T05"):
        from .native_wrist import attach as attach_wrist

        attach_wrist(data)
    inputs = (source, path) if code.startswith("T") else (source, source.with_suffix(".json"), path)
    if code in SUBJECTS:
        receipt = path.with_suffix(".source.json")
        visual = json.loads(str(data.pop("visual")))
        data["render"].update(fidelity=FIDELITY, **visual)
        check_visual(code, data["render"])
        inputs = (*inputs, receipt)
    if "lab_from_native" in data:
        data["render"]["lab_from_native"] = data["lab_from_native"].tolist()
    if code == "T04":
        data["render"].update(
            native_hz=60,
            unpaired_tail_ticks=data["tail"],
            native_command="two 60 Hz servo targets, final target at 30 Hz",
        )
    if code in ("T01", "T05"):
        if code == "T01":
            data["source"] = "mujoco_recorded_state_pre_action"
            data["render"].update(
                physics_platform=str(data["origin"]),
                pickup="original frozen optical controller input",
                render_method="forward kinematics on recorded states",
            )
        if code == "T01" and source.with_name("runtime.json").exists():
            from .chip_runtime import check_evidence

            runtime = source.with_name("runtime.json")
            result = json.loads(source.with_name("result.json").read_text(encoding="utf8"))
            if result.get("physics_runtime_sha256") != digest(runtime) or str(data["origin"]) != "Windows":
                raise ValueError("T01 platform or runtime mismatch")
            data["render"]["producer"] = check_evidence(source.parent, result["case"])
            inputs = (*inputs, runtime)
        inputs = (*inputs, source.with_name("pad.npz" if code == "T05" else "metrics.json"))
        data["render"].update(
            native_hz=120,
            unpaired_tail_ticks=data["tail"],
            native_command="four 120 Hz servo targets, use final target for 30 Hz",
        )
    if code == "T08":
        from .pipeline import bottle_aux

        inputs = (*inputs, *bottle_aux(source))
        data["render"].update(
            native_hz=1200,
            unpaired_tail_ticks=data["tail"],
            native_command="40 substeps, each arm 6 rad + finger m + limit N, first reference at decision",
        )
    data["hashes"] = {p.name: digest(p) for p in inputs}
    if code in ("T06", "T07"):
        data["render"]["checked_physics_ticks"] = n * 24
        data["render"]["native_command"] = (
            "6 joints rad + finger mm per arm"
            if code == "T06"
            else "6 joints rad + finger m + limit N per arm"
        )
    return data
