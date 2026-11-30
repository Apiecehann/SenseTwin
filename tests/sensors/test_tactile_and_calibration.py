"""Comprehensive regression tests verifying every FR3 real-machine alignment & Codex P0/P1/P2 audit fix."""
from __future__ import annotations

import math
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest
import torch


# ---------------------------------------------------------------------------
# P0 #1 & #2: Official FR3 profiles, USD composition, & explicit wrist bind
# ---------------------------------------------------------------------------
def test_p0_fr3_profiles_and_usd_composition():
    import yaml
    from pxr import Usd, UsdGeom, UsdPhysics
    from sensetwin.assets.robot_composites import gelsight_robot_usd, xense_robot_usd
    from sensetwin.robots.profiles import robot_profile

    for name in ("franka_robotiq", "franka_robotiq_gelsight", "franka_robotiq_xense",
                 "franka_fr3_robotiq", "franka_fr3_robotiq_gelsight", "franka_fr3_robotiq_xense"):
        p = robot_profile(name)
        assert p.arm_joints == "fr3_joint.*"
        assert p.arm_model == "fr3"
        ready = p.ready_pose()
        assert "fr3_joint1" in ready and "fr3_joint7" in ready
        assert "panda_joint1" not in ready

    lims_yaml = yaml.safe_load(Path("assets/franka_fr3/robots/fr3/joint_limits.yaml").read_text(encoding="utf-8"))
    for usd_fn, collider_name in ((xense_robot_usd, "XenseHousingCollider"), (gelsight_robot_usd, "GelSightHousingCollider")):
        st = Usd.Stage.Open(usd_fn("fr3"))
        prims = list(Usd.PrimRange(st.GetDefaultPrim()))
        # Zero legacy panda_* prims
        assert not [p.GetName() for p in prims if "panda_" in p.GetName().lower()]
        # Official FR3 joint limits on all 7 joints
        for idx in range(1, 8):
            jp = next(p for p in prims if p.GetName() == f"fr3_joint{idx}")
            rj = UsdPhysics.RevoluteJoint(jp)
            lo_rad = math.radians(float(rj.GetLowerLimitAttr().Get()))
            hi_rad = math.radians(float(rj.GetUpperLimitAttr().Get()))
            assert abs(lo_rad - float(lims_yaml[f"joint{idx}"]["limit"]["lower"])) < 1e-3
            assert abs(hi_rad - float(lims_yaml[f"joint{idx}"]["limit"]["upper"])) < 1e-3
        # Exact -45.0 deg link7->base flange yaw matching real FR3+Robotiq & panda_hand
        c = UsdGeom.XformCache()
        l7 = next(p for p in prims if p.GetName() == "fr3_link7")
        base = st.GetPrimAtPath("/Robot/gripper/Geometry/base_mount/base")
        T_l7_base = np.linalg.inv(np.array(c.GetLocalToWorldTransform(l7)).T) @ np.array(c.GetLocalToWorldTransform(base)).T
        yaw_deg = math.degrees(math.atan2(T_l7_base[1, 0], T_l7_base[0, 0]))
        assert abs(yaw_deg - (-45.0)) < 0.05
        # Housing physics collider exists on both jaws as guide-purpose CollisionAPI
        for side in ("left", "right"):
            cp = st.GetPrimAtPath(f"/Robot/gripper/Geometry/base_mount/base/{side}_spring_link/{side}_follower/{side}_pad/{collider_name}")
            assert cp.IsValid() and cp.HasAPI(UsdPhysics.CollisionAPI)
            assert str(UsdGeom.Imageable(cp).ComputePurpose()) == "guide"


def test_p0_wrist_explicit_base_bind_and_symmetry():
    from sensetwin.sensors.presets import (
        LAB_REAL2SIM_WRIST_EYE,
        LAB_REAL2SIM_WRIST_LOOKAT,
        LAB_REAL2SIM_WRIST_UP,
        ROBOTIQ_BASE_BIND,
        realsense_d405_wrist,
    )

    cfg = realsense_d405_wrist(robot="franka_robotiq_xense")
    assert cfg.bind == ROBOTIQ_BASE_BIND
    # Verify jaws at (0, +/-0.0493, 0.16) sit symmetrically left/right in wrist camera frame
    eye = np.asarray(LAB_REAL2SIM_WRIST_EYE, dtype=np.float64)
    look = np.asarray(LAB_REAL2SIM_WRIST_LOOKAT, dtype=np.float64)
    up = np.asarray(LAB_REAL2SIM_WRIST_UP, dtype=np.float64)
    fwd = (look - eye); fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up); right /= np.linalg.norm(right)
    up_o = np.cross(right, fwd)
    p_l = np.array([0.0, -0.0493, 0.16]) - eye
    p_r = np.array([0.0, +0.0493, 0.16]) - eye
    # Both in front, symmetric horizontally, and in lower half of image
    assert p_l @ fwd > 0.05 and p_r @ fwd > 0.05
    assert (p_l @ right) * (p_r @ right) < 0.0
    assert abs((p_l @ right) + (p_r @ right)) < 0.015
    assert p_l @ up_o < 0.0 and p_r @ up_o < 0.0


# ---------------------------------------------------------------------------
# P0 #3: osl_eval.py CLI parser feeds cleanly into lab_real2sim_entries
# ---------------------------------------------------------------------------
def test_p0_osl_eval_cli_defaults_and_entries():
    import scripts.eval as osl_eval
    from sensetwin.sensors.presets import lab_real2sim_entries

    args = osl_eval._build_parser().parse_args(["--checkpoint", "dummy.pt"])
    assert args.tactile_width == 160
    assert args.tactile_height == 120
    assert args.depth_profile == "clean"

    gs_entries = {
        e.name: e
        for e in lab_real2sim_entries(
            robot="franka_robotiq_gelsight",
            include_tactile=True,
            tactile_width=args.tactile_width,
            tactile_height=args.tactile_height,
        )
    }
    assert (gs_entries["pad_left"].width, gs_entries["pad_left"].height) == (160, 120)

    xs_entries = {
        e.name: e
        for e in lab_real2sim_entries(
            robot="franka_robotiq_xense",
            include_tactile=True,
            tactile_width=args.tactile_width,
            tactile_height=args.tactile_height,
        )
    }
    assert (xs_entries["pad_left"].width, xs_entries["pad_left"].height) == (120, 210)


# ---------------------------------------------------------------------------
# P1 #1, P1 #2, P2 #3: Live Newton GPU BVH probes (same-tick reset, heterogeneous static, ComputePurpose, axial-Z, lens cache)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Warp BVH probes")
def test_p1_bvh_same_tick_reset_heterogeneous_purpose_and_axial_clip():
    import newton
    import warp as wp
    from pxr import Gf, Usd, UsdGeom
    from sensetwin.sensors.vision.bvh_depth import BvhDepthCaster
    from sensetwin.sensors.vision.lens import LensModel

    # Build a 2-env Newton model with 1 dynamic box per env
    builder = newton.ModelBuilder()
    for e in range(2):
        sub = newton.ModelBuilder()
        b = sub.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, -0.95), wp.quat_identity()))
        sub.add_shape_box(b, hx=0.30, hy=0.30, hz=0.05)
        builder.add_world(sub)
    model = builder.finalize(device="cuda:0")
    state = model.state()
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)

    lens = LensModel(mode="perspective", width=32, height=32, focal_length=24.0, horizontal_aperture=24.0)
    poses = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                      [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32)

    caster = BvhDepthCaster()
    # 1. P1 #1: Same-tick teleport after invalidate_dynamic()
    d0 = caster.cast(lens, poses, near_m=0.05, far_m=5.0, step_id=10, model=model, state=state, use_usd_visuals=False)
    assert abs(float(d0[0, 16, 16]) - 0.90) < 0.02

    bq = state.body_q.numpy()
    bq[0, 2] = -0.50  # front face at -0.45 m
    state.body_q = wp.array(bq, dtype=wp.transform, device="cuda:0")
    caster.invalidate_dynamic()
    d1 = caster.cast(lens, poses, near_m=0.05, far_m=5.0, step_id=10, model=model, state=state, use_usd_visuals=False)
    assert abs(float(d1[0, 16, 16]) - 0.45) < 0.02, f"Stale BVH depth after same-tick reset: {d1[0,16,16]}"
    assert abs(float(d1[1, 16, 16]) - 0.90) < 0.02

    # Also verify invalidate() clears _last_step
    caster.invalidate()
    assert caster._last_step == -1

    # 2. P1 #2: Heterogeneous static USD scenery + transform move + ComputePurpose inheritance
    # Move dynamic boxes out of the way to z = -4.0 m
    bq[:, 2] = -4.0
    state.body_q = wp.array(bq, dtype=wp.transform, device="cuda:0")
    caster.invalidate_dynamic()

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Xform.Define(stage, "/World/envs")
    for e, ox in ((0, 0.0), (1, 10.0)):
        exf = UsdGeom.Xform.Define(stage, f"/World/envs/env_{e}")
        exf.AddTranslateOp().Set(Gf.Vec3d(ox, 0.0, 0.0))
        # Back wall at z = -2.0 m (front face -1.95 m) in BOTH envs
        wall = UsdGeom.Cube.Define(stage, f"/World/envs/env_{e}/Wall")
        wall.CreateSizeAttr(1.0)
        wall.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -2.0))
        wall.AddScaleOp().Set(Gf.Vec3f(2.0, 2.0, 0.1))

    # Add static block ONLY in env_1 at z = -0.30 (front face -0.25 m)
    blk = UsdGeom.Cube.Define(stage, "/World/envs/env_1/NearBlock")
    blk.CreateSizeAttr(1.0)
    blk_t = blk.AddTranslateOp()
    blk_t.Set(Gf.Vec3d(0.0, 0.0, -0.30))
    blk.AddScaleOp().Set(Gf.Vec3f(1.0, 1.0, 0.1))

    # Add parent purpose="proxy" with child Cube (unset purpose) at z = -0.20 in env_0 -> MUST BE IGNORED!
    pxf = UsdGeom.Xform.Define(stage, "/World/envs/env_0/ProxyParent")
    pxf.CreatePurposeAttr(UsdGeom.Tokens.proxy)
    pchild = UsdGeom.Cube.Define(stage, "/World/envs/env_0/ProxyParent/ChildCube")
    pchild.CreateSizeAttr(1.0)
    pchild.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.20))
    pchild.AddScaleOp().Set(Gf.Vec3f(1.0, 1.0, 0.1))

    poses_2 = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                        [10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
    dh = caster.cast(lens, poses_2, near_m=0.05, far_m=5.0, step_id=11, model=model, state=state, stage=stage)
    assert abs(float(dh[0, 16, 16]) - 1.95) < 0.02, f"env_0 leaked or hit proxy child: {dh[0,16,16]}"
    assert abs(float(dh[1, 16, 16]) - 0.25) < 0.02, f"env_1 missed heterogeneous static block: {dh[1,16,16]}"

    # Move existing static prim in env_1 WITHOUT changing child count -> must detect transform change!
    blk_t.Set(Gf.Vec3d(0.0, 0.0, -0.65))  # front face at -0.60 m
    dh2 = caster.cast(lens, poses_2, near_m=0.05, far_m=5.0, step_id=12, model=model, state=state, stage=stage)
    assert abs(float(dh2[1, 16, 16]) - 0.60) < 0.02, f"Static move not detected: {dh2[1,16,16]}"

    # 3. P2 #3: Axial-Z far clip & full lens cache key
    # Wide FOV lens where corner cos_theta ~ 0.65; plane at z = -0.95 m has axial z = 0.95 < 1.0, Euclidean ~ 1.46 > 1.0!
    wide_lens = LensModel(mode="perspective", width=32, height=32, focal_length=12.0, horizontal_aperture=24.0)
    bq[:, 2] = -1.00  # front face at z = -0.95 m
    state.body_q = wp.array(bq, dtype=wp.transform, device="cuda:0")
    caster.invalidate_dynamic()
    # Set huge box so corner hits z = -0.95 plane
    wall0 = UsdGeom.Cube(stage.GetPrimAtPath("/World/envs/env_0/Wall"))
    wall0.ClearXformOpOrder()
    wall0.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -1.00))
    wall0.AddScaleOp().Set(Gf.Vec3f(10.0, 10.0, 0.1))
    d_ax = caster.cast(wide_lens, poses_2, near_m=0.05, far_m=1.00, step_id=13, model=model, state=state, stage=stage)
    # Corner pixel has axial z=0.95 <= 1.00 even though Euclidean ray_dist > 1.15 -> MUST NOT BE CLIPPED!
    assert float(d_ax[0, 1, 1]) > 1.05, f"Corner clipped on Euclidean instead of axial Z: {d_ax[0,1,1]}"

    # Lens cache key distinguishes principal_point
    lens_a = LensModel(mode="perspective", width=32, height=32, focal_length=24.0, horizontal_aperture=24.0, principal_point=(16.0, 16.0))
    lens_b = LensModel(mode="perspective", width=32, height=32, focal_length=24.0, horizontal_aperture=24.0, principal_point=(10.0, 22.0))
    _, da, _ = caster._camera_rays(lens_a)
    _, db, _ = caster._camera_rays(lens_b)
    assert not np.allclose(da, db), "Lens ray cache ignored principal_point!"


# ---------------------------------------------------------------------------
# P1 #3: OVRTX partial batch render leaves missing camera outdated
# ---------------------------------------------------------------------------
def test_p1_ovrtx_partial_batch_does_not_commit_missing_camera(monkeypatch):
    import warp as wp
    from sensetwin.sensors.vision.camera import pre_render_ovrtx_cameras

    read_calls = []

    class FakeRenderer:
        def update_transforms(self):
            pass

        def render_products_batch(self, rds):
            # Simulate OVRTX returning ONLY scene, dropping wrist!
            return {"/Render/scene"}

        def read_output(self, rd, data):
            read_calls.append(rd.product)

    class FakeSensor:
        def __init__(self, product: str):
            self._renderer = renderer
            self._render_data = SimpleNamespace(product=product)
            self._data = SimpleNamespace()
            self._num_envs = 1
            self._device = "cpu"
            self._is_outdated = wp.array([True], dtype=wp.bool, device="cpu")
            self._timestamp = wp.array([1.0], dtype=wp.float32, device="cpu")
            self._timestamp_last_update = wp.array([0.0], dtype=wp.float32, device="cpu")
            self.cfg = SimpleNamespace(update_latest_camera_pose=False)
            self.frame_ops = []

        def _env_mask_has_any(self, mask):
            return bool(mask.numpy().any())

        def _update_camera_state(self, env_mask=None, frame_op=0):
            self.frame_ops.append(frame_op)

    renderer = FakeRenderer()
    s_scene = FakeSensor("/Render/scene")
    s_wrist = FakeSensor("/Render/wrist")
    env = SimpleNamespace(scene={"camera_scene": s_scene, "camera_wrist": s_wrist})

    # Ensure SimulationContext.instance() returns None so fake renderer path runs cleanly
    import isaaclab.sim as isaac_sim
    monkeypatch.setattr(isaac_sim.SimulationContext, "instance", classmethod(lambda cls: None))

    pre_render_ovrtx_cameras(env, ("scene", "wrist"))
    assert read_calls == ["/Render/scene"]
    assert s_scene.frame_ops == [0, 1]
    assert not bool(s_scene._is_outdated.numpy()[0])
    # Missing wrist MUST NOT advance frame_op=1, MUST NOT call read_output, MUST stay outdated!
    assert s_wrist.frame_ops == [0]
    assert bool(s_wrist._is_outdated.numpy()[0])


# ---------------------------------------------------------------------------
# P1 #4: tasks/mdp/depth.py forwards depth_profile, view_name, step_id
# ---------------------------------------------------------------------------
def test_p1_mdp_depth_forwards_profile(monkeypatch):
    import warp as wp
    import sensetwin.envs.mdp.depth as mdp_depth
    from sensetwin.sensors.vision.lens import LensModel

    seen = {}

    def fake_sample_camera(sensor, lens, t, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(values=lambda mod: np.zeros((1, 4, 4, 2), dtype=np.float32))

    monkeypatch.setattr(mdp_depth, "sample_camera", fake_sample_camera)
    lens = LensModel(mode="perspective", width=4, height=4, focal_length=24.0, horizontal_aperture=24.0)
    env = SimpleNamespace(
        num_envs=1,
        device="cpu",
        sim=SimpleNamespace(get_physics_step_count=lambda: 77),
        scene={"camera_wrist": object()},
        cfg=SimpleNamespace(
            sim=SimpleNamespace(dt=1.0 / 60.0),
            sensors=SimpleNamespace(
                depth_profile="realsense",
                resolved_mounts=lambda: [SimpleNamespace(name="wrist", lens=lens)],
            ),
        ),
    )
    out = wp.zeros((1, 32), dtype=wp.float32, device="cpu")
    mdp_depth.camera_geometry(env, out, views=("wrist",), height=4, width=4, out_dim=32, modality="depth")
    assert seen["depth_profile"] == "realsense"
    assert seen["view_name"] == "wrist"
    assert seen["step_id"] == 77


# ---------------------------------------------------------------------------
# P1 #5: policy/data_sensed.py rejects 3-view [scene, scene_side, wrist] leakage
# ---------------------------------------------------------------------------
def test_p1_data_sensed_rejects_record_view_leakage():
    from sensetwin.learning.policies.data_sensed import sensed_from

    def make_ds(views):
        series = SimpleNamespace(
            values=np.zeros((5, 16, 6), dtype=np.float32),
            timing=np.ones((5, 4), dtype=np.float64),
            spec={"group": "pointcloud_fused", "source": "workspace", "views": views},
        )
        # len(series) support
        class _S:
            def __init__(self, s):
                self.__dict__.update(s.__dict__)
            def __len__(self):
                return len(self.values)
        return SimpleNamespace(rows=[SimpleNamespace(index=0, length=5, sensed={"pointcloud_fused:workspace": _S(series)})])

    sensors = SimpleNamespace(
        sensor_groups=lambda: ("pointcloud_fused",),
        inputs=lambda g: (SimpleNamespace(source="workspace"),),
        channels=lambda g: 6,
    )
    with pytest.raises(ValueError, match="scene_side"):
        sensed_from(make_ds(["scene", "scene_side", "wrist"]), sensors)
    ok = sensed_from(make_ds(["scene", "wrist"]), sensors)
    assert ok is not None


# ---------------------------------------------------------------------------
# P1 #7 & #9: Tactile relative shear (0 on carry, >0 on slip) + ROI physical scale match
# ---------------------------------------------------------------------------
def test_p1_vbd_soft_tactile_presets_lattices_and_recessed_composites():
    """Verify unified Newton VBD soft-body tactile presets, rectangular tet lattices, and USD backplate clearance."""
    import warp as wp
    from sensetwin.sensors.tactile.pad import read_pad
    from sensetwin.sensors.presets import lab_real2sim_entries
    from sensetwin.sensors.tactile.tactile import TACTILE_KIND, TACTILE_RENDERER_VBTS, TACTILE_RENDERERS, pad_spec

    assert TACTILE_RENDERERS == (TACTILE_RENDERER_VBTS,), "Legacy gelsight_bvh renderer should be retired"

    xs_rig = read_pad("xense_ws_pad_lattice")
    assert xs_rig.mesh.n_vertices == 594 and xs_rig.mesh.n_tets == 2040
    assert xs_rig.fabrication.n_markers == 220

    gs_rig = read_pad("gelsight_mini_pad_lattice")
    assert gs_rig.mesh.n_vertices == 429 and gs_rig.mesh.n_tets == 1440
    assert gs_rig.fabrication.n_markers == 63

    for robot, expected_pad, expected_wh in (
        ("franka_robotiq_xense", "xense_ws_pad_lattice", (120, 210)),
        ("franka_robotiq_gelsight", "gelsight_mini_pad_lattice", (160, 120)),
    ):
        entries = lab_real2sim_entries(robot=robot, include_tactile=True)
        tactiles = [e for e in entries if e.kind == "tactile"]
        assert [e.name for e in tactiles] == ["pad_left", "pad_right"]
        for e in tactiles:
            assert e.renderer == "vbts"
            assert e.pad == expected_pad
            assert (e.width, e.height) == expected_wh
            assert e.optical_backend == "taxim"
            assert e.cast_at == "shapes"
            assert abs(float(e.gel_viscosity) - 8.0) < 1e-3
            assert abs(float(e.gel_young) - 85_000.0) < 1e-3
            assert abs(float(e.gel_contact_pressure) - 2.9666e7) < 1.0
            R = np.asarray(wp.quat_to_matrix(wp.quat(*e.rot)), dtype=np.float64).reshape(3, 3)
            # Pad +z axis (coat z=0 -> backplate z=+4mm) MUST map to +Y_body (into finger!)
            assert np.allclose(R[:, 2], [0.0, 1.0, 0.0], atol=1e-6), f"{robot} {e.name}: +z={R[:, 2]}"
            assert np.isclose(np.linalg.det(R), 1.0, atol=1e-6)
            assert abs(float(e.pos[1]) - (-0.00660)) < 1e-6
            cfg = TACTILE_KIND.build(e)
            assert cfg.prim_path == "{ENV_REGEX_NS}/Robot"
            assert cfg.optical_backend == "taxim"
            spec = pad_spec(e)
            from sensetwin.sensors.tactile.gel_material import GelMaterial, lame_from_young
            exp_mu, exp_lam = lame_from_young(85_000.0, 0.4)
            assert spec.material.k_damp == pytest.approx(8.0)
            assert spec.material.k_mu == pytest.approx(exp_mu)
            assert spec.material.k_lambda == pytest.approx(exp_lam)
            assert spec.material.soft_contact_pressure == pytest.approx(2.9666e7)

    from pxr import Usd, UsdPhysics

    for usdc in (
        Path("assets/models/robot-composites/fr3-robotiq-xense-v1.usdc"),
        Path("assets/models/robot-composites/fr3-robotiq-gelsight-v1.usdc"),
    ):
        if not usdc.is_file():
            continue
        stage = Usd.Stage.Open(str(usdc))
        for prim in stage.Traverse():
            nm = prim.GetName()
            if nm in ("left_pad1", "left_pad2", "right_pad1", "right_pad2"):
                capi = UsdPhysics.CollisionAPI(prim)
                assert not bool(capi.GetCollisionEnabledAttr().Get()), f"{usdc.name}: rigid {nm} must be disabled"
            if nm in ("XenseHousingCollider", "GelSightHousingCollider"):
                capi = UsdPhysics.CollisionAPI(prim)
                assert bool(capi.GetCollisionEnabledAttr().Get()), f"{usdc.name}: housing backstop {nm} must stay enabled"


def test_p1_fem_marker_flow_geometric_sorting_unscrambled():
    """Verify 3D FEM marker flow geometrically sorts row-major rectangular lattices without scrambling."""
    from sensetwin.sensors.tactile.gel_material import GelMaterial
    from sensetwin.sensors.kinds import SensorCfg
    from sensetwin.sensors.tactile.pad import read_pad
    from sensetwin.sensors.tactile.tactile import TACTILE_KIND, TactileSensor, pad_spec
    from sensetwin.sensors.tactile.vbts import PadState, VbtsRenderer

    # Default SensorCfg without gel_young/gel_contact_pressure keeps legacy 500 kPa GelMaterial bit-identical
    legacy_spec = pad_spec(SensorCfg(name="pad_left", kind="tactile", bind="panda_leftfinger", pad="xense_ws_pad_lattice"))
    assert legacy_spec.material == GelMaterial()

    for pad_name, w, h, px_size, exp_rc in (
        ("xense_ws_pad_lattice", 120, 210, 0.016164 / 120.0, (20, 11)),
        ("gelsight_mini_pad_lattice", 160, 120, 0.01888 / 160.0, (7, 9)),
    ):
        rig = read_pad(pad_name)
        entry = SensorCfg(
            name="pad_left",
            kind="tactile",
            bind="left_pad",
            pad=pad_name,
            cast_at="coat",
            width=w,
            height=h,
            pixel_size=px_size,
        )
        tcfg = TACTILE_KIND.build(entry)
        grid = tcfg.grid()
        renderer = VbtsRenderer(rig, device="cpu")

        # Synthesize radial-outward Poisson bulge on all free (non-stick) vertices around rest centroid
        rest_v = np.asarray(rig.rest_vertices(), dtype=np.float64)
        deformed_v = rest_v.copy()
        stick_set = set(int(i) for i in rig.fabrication.stick)
        free_idx = np.array([i for i in range(len(rest_v)) if i not in stick_set], dtype=np.int64)
        center_xy = rest_v[free_idx, :2].mean(axis=0)
        dxy = rest_v[free_idx, :2] - center_xy
        deformed_v[free_idx, :2] = rest_v[free_idx, :2] + 0.10 * dxy

        pad_stub = SimpleNamespace(rig=rig)
        sensor_stub = SimpleNamespace(cfg=tcfg, renderer=lambda r=renderer: r)
        state = PadState(vertices=deformed_v.astype(np.float32), pad_frame=np.eye(4, dtype=np.float32))
        flow = TactileSensor._fem_marker_flow_mm(sensor_stub, state, pad_stub, grid_rc=exp_rc)

        assert flow.shape == (exp_rc[0], exp_rc[1], 2), f"{pad_name}: got {flow.shape}"
        # Image axes: row 0 is top (smallest y), row -1 is bottom (largest y), col 0 is left, col -1 is right.
        # Under radial outward bulge, top row MUST move UP (dv < 0), bottom row DOWN (dv > 0),
        # left col LEFT (du < 0), right col RIGHT (du > 0) — EVERY marker consistent, ZERO scrambling!
        assert np.all(flow[0, :, 1] < -0.1), f"{pad_name}: top row dv={flow[0, :, 1]}"
        assert np.all(flow[-1, :, 1] > 0.1), f"{pad_name}: bottom row dv={flow[-1, :, 1]}"
        assert np.all(flow[:, 0, 0] < -0.1), f"{pad_name}: left col du={flow[:, 0, 0]}"
        assert np.all(flow[:, -1, 0] > 0.1), f"{pad_name}: right col du={flow[:, -1, 0]}"
        # Monotonic row-mean dv top->bottom and col-mean du left->right
        assert np.all(np.diff(flow[:, :, 1].mean(axis=1)) > 0.0), f"{pad_name}: dv not monotonic across rows"
        assert np.all(np.diff(flow[:, :, 0].mean(axis=0)) > 0.0), f"{pad_name}: du not monotonic across cols"


def test_p1_unified_jaw_forces_6d():
    from sensetwin.envs.sensed import jaw_forces_6d

    nf = np.array([[[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [4.0, 0.0, 0.0]]], dtype=np.float32)
    # Scrambled body order: right(1), left(2), right(3), left(4) -> left=6, right=4!
    cs = SimpleNamespace(
        body_names=["right_pad", "left_silicone_pad", "right_silicone_pad", "left_pad"],
        data=SimpleNamespace(net_forces_w=nf),
    )
    env = SimpleNamespace(num_envs=1, scene={"contact": cs})
    f6 = jaw_forces_6d(env)
    assert np.allclose(f6[0, 0:3], [6.0, 0.0, 0.0])
    assert np.allclose(f6[0, 3:6], [4.0, 0.0, 0.0])


# ---------------------------------------------------------------------------
# P2 #1, #2, #3: RealSense D435i, dark dropout, true hole completion, per-env RNG, & 0.5px rasterizer
# ---------------------------------------------------------------------------
def test_p2_realsense_d435_dark_dropout_completion_and_rng():
    from sensetwin.sensors.vision.camera_sample import sample_camera
    from sensetwin.sensors.geometry.geometry_3d import CameraViewSample, FusedPointCloud, render_pointcloud_studio
    from sensetwin.sensors.vision.lens import LensModel
    from sensetwin.sensors.vision.realsense_depth import apply_realsense_depth_model, resolve_depth_profile

    assert resolve_depth_profile("realsense", "scene") == "d435"
    assert resolve_depth_profile("realsense_completed", "scene") == "d435_completed"
    assert resolve_depth_profile("realsense", "wrist") == "d405"

    lens = LensModel(mode="perspective", width=64, height=48, focal_length=24.0, horizontal_aperture=24.0)

    # Pure black surface at 1.0 m -> D435 dark dropout MUST actually drop ~20% (previously 0%!)
    d_flat = np.full((48, 64), 1.0, dtype=np.float32)
    rgb_black = np.zeros((48, 64, 3), dtype=np.uint8)
    d_dark = apply_realsense_depth_model(d_flat, lens, profile="d435", rgb=rgb_black, seed=42)
    drop_frac = float((d_dark <= 0.0).mean())
    assert 0.08 < drop_frac < 0.38, f"Unexpected dark dropout fraction: {drop_frac}"

    # True hole completion: place a foreground step on left half (0.5 m) & background on right half (1.2 m);
    # inject a hidden bump strictly inside the stereo shadow -> d435_completed MUST NOT peek at that hidden bump!
    d_step_a = np.full((48, 64), 1.2, dtype=np.float32)
    d_step_a[:, :24] = 0.5
    d_step_b = d_step_a.copy()
    d_step_b[20:28, 25:27] = 0.85  # inside stereo shadow of the 0.5 m step (disp ~ 6.4 px!)
    d_raw_a = apply_realsense_depth_model(d_step_a, lens, profile="d435", seed=7)
    assert float((d_raw_a[20:28, 25:27] <= 0.0).mean()) > 0.5  # indeed shadowed!
    d_comp_a = apply_realsense_depth_model(d_step_a, lens, profile="d435_completed", seed=7)
    d_comp_b = apply_realsense_depth_model(d_step_b, lens, profile="d435_completed", seed=7)
    # Zero holes after completion, and shadow region filled from valid neighbors (not GT!)
    assert float((d_comp_a[20:28, 25:27] > 0.0).all())
    assert abs(float(d_comp_b[24, 25]) - 0.85) > 0.15, "Completed depth leaked GT inside stereo shadow!"

    # P2 #2: Per-env independent RNG determinism in sample_camera
    class FakeCam:
        def __init__(self, frames):
            self.frame = np.asarray(frames, dtype=np.int64)
            self._timestamp_last_update = np.array([1.0, 1.0], dtype=np.float64)
            self._timestamp = np.array([1.0, 1.0], dtype=np.float64)
            self.cfg = SimpleNamespace(spawn=SimpleNamespace(clipping_range=(0.05, 5.0)))
            self.data = SimpleNamespace(
                pos_w=np.zeros((2, 3), dtype=np.float32),
                quat_w_opengl=np.tile([0.0, 0.0, 0.0, 1.0], (2, 1)).astype(np.float32),
                output={
                    "rgb": SimpleNamespace(torch=torch.full((2, 48, 64, 3), 120, dtype=torch.uint8)),
                    "depth": SimpleNamespace(torch=torch.full((2, 48, 64, 1), 1.0, dtype=torch.float32)),
                },
            )

    c_both = FakeCam([5, 5])
    s_both = sample_camera(c_both, lens, 1.0, depth_profile="d435", view_name="scene")

    c_one = FakeCam([4, 4])
    sample_camera(c_one, lens, 1.0, depth_profile="d435", view_name="scene")
    c_one.frame = np.array([4, 5], dtype=np.int64)  # ONLY env_1 refreshes to frame 5!
    s_one = sample_camera(c_one, lens, 1.0, depth_profile="d435", view_name="scene")
    assert np.array_equal(s_both.depth[1], s_one.depth[1]), "Env 1 RealSense RNG depended on whether Env 0 refreshed!"

    # P2 #3: Rasterizer 0.5 px center alignment
    pc = FusedPointCloud(
        xyz=np.array([[0.0, 0.0, -1.0]], dtype=np.float32),
        rgb=np.array([[255, 0, 0]], dtype=np.uint8),
        source_ids=np.array([0], dtype=np.int32),
        source_names=("scene",),
        bounds=((-2.0, -2.0, -2.0), (2.0, 2.0, 2.0)),
    )
    view = CameraViewSample(
        name="scene",
        rgb=np.zeros((48, 64, 3), dtype=np.uint8),
        depth=np.ones((48, 64), dtype=np.float32),
        pose_w=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        lens=lens,
    )
    img = render_pointcloud_studio(pc, width=64, height=48, point_radius=1, from_view=view, bg_color=(0, 0, 0))
    # Peak red must sit at round(64*0.5 - 0.5)=32 (or 31), symmetric center (31/32, 23/24)
    cy, cx = np.unravel_index(int(np.argmax(img[..., 0])), (48, 64))
    assert abs(cx - 31.5) <= 0.6 and abs(cy - 23.5) <= 0.6


# ---------------------------------------------------------------------------
# Tactile Physics & Optics Upgrade: Newton VBD soft coat + Taxim bilinear LUT + 3D FEM markers
# ---------------------------------------------------------------------------
def test_tactile_vbd_taxim_pre_deformed_and_explicit_fem_markers():
    """Verify calibrated Taxim bilinear LUT accepts VBD pre-deformed coat depth and explicit 3D FEM marker flow."""
    from sensetwin.sensors.tactile.taxim_optical import TaximOpticalModel, default_xense_calib_dir

    calib = default_xense_calib_dir("OG000846")
    if not (calib / "polycalib.npz").is_file():
        pytest.skip("XenseWS calibration not present")

    m = TaximOpticalModel(calib_dir=calib, use_clean_bg=True, device="cpu")
    H, W = 210, 120
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, H, dtype=np.float32),
        np.linspace(-1.0, 1.0, W, dtype=np.float32),
        indexing="ij",
    )
    indent = np.clip(0.55 * (1.0 - (xx * xx + yy * yy) / 0.55), 0.0, 0.55).astype(np.float32)

    rgb_rest, _, _ = m.render_batch(np.zeros((1, H, W), dtype=np.float32), pre_deformed=True, draw_markers=True)
    flow_in = np.zeros((1, 20, 11, 2), dtype=np.float32)
    flow_in[0, :, :, 0] = 0.45
    flow_in[0, :, :, 1] = -0.30
    rgb_vbd, dep_vbd, flow_out = m.render_batch(
        indent[None],
        pre_deformed=True,
        explicit_marker_flow_mm=flow_in,
        draw_markers=True,
    )
    assert rgb_vbd.shape == (1, H, W, 3) and rgb_vbd.dtype == np.uint8
    assert float(dep_vbd.max()) > 0.48, f"pre_deformed smoothing attenuated peak too much: {dep_vbd.max()}"
    assert np.allclose(flow_out, flow_in, atol=1e-5), "Explicit FEM marker flow must pass through unmodified"
    drgb = np.abs(rgb_vbd[0].astype(np.float32) - rgb_rest[0].astype(np.float32))
    assert float(drgb.max()) >= 18.0, f"Taxim bilinear shading too weak on VBD coat: max={drgb.max()}"
    assert not Path("hardware/sensors/gelsight_bvh.py").exists(), "Legacy gelsight_bvh.py should be retired"


def test_gelsight_mini_franka_calibration_alignment():
    """Verify GelSight Mini optical calibration matches real Franka L/R illumination, 7x9 ink dots, and LED azimuth."""
    import numpy as np
    from sensetwin.sensors.tactile.taxim_optical import TaximOpticalModel, default_gelsight_calib_dir

    cdir = default_gelsight_calib_dir()
    assert (cdir / "0_clean.png").is_file()
    assert (cdir / "0_clean_right.png").is_file()

    ml = TaximOpticalModel(calib_dir=cdir, use_clean_bg=True, device="cpu")
    mr = TaximOpticalModel(calib_dir=cdir, bg_override_path=cdir / "0_clean_right.png", device="cpu")
    assert ml.default_marker_grid == (7, 9)
    assert abs(ml.dot_radius_rel - 0.0175) < 1e-4
    assert abs(ml.dot_opacity - 0.86) < 1e-4

    z0 = np.zeros((1, 120, 160), dtype=np.float32)
    r0_l, _, _ = ml.render_batch(z0, draw_markers=True)
    r0_r, _, _ = mr.render_batch(z0, draw_markers=True)
    # Left unit has warmer pink-emerald balance (higher R than Right unit's cyan-emerald balance)
    assert float(r0_l[0, :, :, 0].mean()) > float(r0_r[0, :, :, 0].mean()) + 20.0

    yy, xx = np.meshgrid(np.linspace(-1, 1, 120), np.linspace(-1, 1, 160), indexing="ij")
    ridge = np.clip(1.1 * np.maximum(0.0, 1.0 - (xx / 0.16) ** 2) * (np.abs(yy) < 0.65), 0.0, 1.2).astype(np.float32)
    rc_l, _, _ = ml.render_batch(ridge[None], draw_markers=False)
    r0_nomk, _, _ = ml.render_batch(z0, draw_markers=False)
    diff = rc_l[0].astype(np.float32) - r0_nomk[0].astype(np.float32)
    # Right rim (xx in [0.05, 0.16]) has positive R-G (magenta) matching real Franka insert_usb_real
    r_rim = diff[(xx > 0.05) & (xx < 0.16) & (np.abs(yy) < 0.45)]
    assert float(r_rim[:, 0].mean() - r_rim[:, 1].mean()) > 15.0
    assert float(np.percentile(np.abs(diff), 99)) >= 60.0 and float(np.abs(diff).max()) >= 95.0
