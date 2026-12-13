"""Index a concealed socket gate, then screw an E27 bulb down a physical cam."""
from __future__ import annotations

import math
import os

import numpy as np
import warp as wp
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade
from .mesh_kit import bind_pbr_material
from .tac04_marble import marble_texture

from sensetwin.envs.sim2real_bench.harness import BenchTaskDef, TaskAudioMeta
from sensetwin.envs.sim2real_bench.mesh_kit import MeshAsset
from sensetwin.envs.sim2real_bench.randomization import EpisodeSpec, pose7_from_pos_quat, sample_arm_joint_noise
from sensetwin.envs.sim2real_bench.servos import rot_euler
from sensetwin.envs.sim2real_bench.task_kit import (
    poise_ready, FrankaWaypoint, FrankaWaypointController, obj_pos, obj_quat_xyzw, quat_up_z,
    quat_yaw, quat_rotate_vec, rigid_cfg, yaw_quat,
)
from sensetwin.sim.backends import RigidBodyMaterialBaseCfg
from sensetwin.sim.backends.newton_materials import bind_materials

SRC = np.array([0.44, -0.14, 0.0])
DST = np.array([0.50, 0.08, 0.0])
GATE = 0.086
RIM = 0.110
LUG_BOTTOM = 0.0055
PERCH = GATE - LUG_BOTTOM
SEAT = PERCH - 0.009
SEATED_Z_MAX = SEAT + 0.00055
NECK_Z = 0.065
GRASP_TILT = math.radians(-30)
START_ANGLE = math.radians(-55)


def _sector(a, name, a0, a1, top0, top1, thickness, mat):
    """One solid sector. Adjacent cam faces share both end heights."""
    pts = [(r*math.cos(t), r*math.sin(t), h-d)
           for d in (thickness, 0.0)
           for t, h in ((a0, top0), (a1, top1)) for r in (0.01361, 0.0157)]
    faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3),
             (1, 3, 7, 5), (0, 4, 6, 2)]
    for layer in ("Visual", "Collision"):
        prim = UsdGeom.Mesh.Define(a.stage, f"{a.root_path}/{layer}/{name}")
        prim.CreatePointsAttr([Gf.Vec3f(*p) for p in pts])
        prim.CreateFaceVertexCountsAttr([4]*6)
        prim.CreateFaceVertexIndicesAttr([j for face in faces for j in face])
        prim.CreateSubdivisionSchemeAttr("none")
        if layer == "Visual":
            UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(mat)
        else:
            prim.CreateVisibilityAttr("invisible")
            UsdPhysics.CollisionAPI.Apply(prim.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(prim.GetPrim()).CreateApproximationAttr("convexHull")


def _socket():
    a = MeshAsset("MarkfrostSocket", mass_kg=1.55, kinematic=True)
    marble = bind_pbr_material(a.stage, a.mat_root+"/NeroMarquina", texture_file=marble_texture(),
                               roughness=.18, clearcoat=.65)
    black = a.mat("BlackPhenolic", (.014,.015,.016), roughness=.68)
    rubber = a.mat("CableRubber", (.012,.012,.013), roughness=.73)
    brass = a.mat("BrassInsert", (.58,.42,.20), roughness=.37, metallic=.82)
    bevel = .0016
    lower = [(.0206+bevel*math.cos(t), bevel+bevel*math.sin(t))
             for t in np.linspace(-math.pi/2,0,8)]
    plinth_top = [(.0206+bevel*math.cos(t), .011-bevel+bevel*math.sin(t))
                  for t in np.linspace(0,math.pi/2,8)]
    a.add_lathe("Marble", [(0,0)]+lower+plinth_top+[(.0173,.013),(.0171,.048),(.0171,.100),(.0155,.100),(.0155,SEAT)], marble, segments=128)
    a.add_lathe("SocketCollar", [(.0171,.048),(.0174,.049),(.0174,.100),(.0173,.1094),(.0170,RIM),
                                 (.0162,RIM),(.0155,RIM-.0006),(.0155,.100)], black, segments=96)
    a.add_col_cylinder("Foot",(0,0,.0055),.0222,.011)
    a.add_col_cylinder("ContactStop",(0,0,(.011+SEAT)/2),.0171,SEAT-.011)
    a.add_lathe("StrainRelief", [(.0040,0),(.0040,.004),(.0034,.006),(.0027,.009)],
                rubber, center=(.0236,0,.0065), euler_deg=(0,90,0))
    lead=[(.030+.114*u, .014*u*u, .0022+.0043*(1-u)**3) for u in np.linspace(0,1,24)]
    a.add_tube_sweep("PowerLead", lead, .0022, rubber)
    a.add_col_capsule("Grommet",(.0236,0,.0065),(.0296,0,.0065),.0034)
    for i in range(0,21,3):
        a.add_col_capsule(f"Lead{i}",lead[i],lead[i+3],.0022)
    a.add_col_capsule("LeadEnd",lead[21],lead[-1],.0022)
    # Apothem is the bore radius. Facets add less than 0.08 mm at vertices.
    n = 32
    outer = 0.0175 / math.cos(math.pi/n)
    inner = 0.0155 / math.cos(math.pi/n)
    a.add_col_hollow_wedges("Shroud", (RIM+SEAT)/2, outer, outer, RIM-SEAT,
                            wall=outer-inner, segments=n, closed_bottom=False)
    for i, (a0,a1) in enumerate(zip(np.linspace(12,348,39)[:-1], np.linspace(12,348,39)[1:])):
        _sector(a, f"IndexGate{i}", math.radians(a0), math.radians(a1), GATE, GATE, 0.0013, brass)
    # A 6.1 mm entry drop is followed by 2.9 mm travel over 90 degrees.
    # The lug is captured below the collar as soon as it turns clockwise.
    angles = np.linspace(-100, 12, 17)
    def ramp(deg):
        return GATE-0.0061 + 0.00315*np.clip(deg/90, -1, 0)
    for i, (a0,a1) in enumerate(zip(angles, angles[1:])):
        _sector(a, f"Helix{i}", math.radians(a0), math.radians(a1),
                ramp(a0), ramp(a1), 0.0014, brass)
    _sector(a, "EndWall", math.radians(-106), math.radians(-100),
            GATE-0.0013, GATE-0.0013, 0.008, brass)
    return a


def _bulb():
    a = MeshAsset("E27Lightbulb", mass_kg=0.052, kinematic=False)
    metal = a.mat("NickelPlating", (0.79,0.80,0.79), roughness=0.30, metallic=0.94)
    glass = a.mat("OpalDiffuser", (.94,.93,.89), roughness=.38, clearcoat=.09)
    neck = a.mat("WhiteThermoplastic", (.88,.88,.85), roughness=.43)
    insulator = a.mat("VitreousInsulator", (0.09,0.085,0.08), roughness=0.44)
    a.add_lathe("Base", [(.007,.0012),(.010,.0016),(.0125,.0023),
                          (0.0125,0.0238),(0.012,0.024)], metal, segments=80)
    ts = np.linspace(0,2*math.pi*5.3,352)
    a.add_tube_sweep("ScrewThread", [(0.01276*math.cos(t),0.01276*math.sin(t),
                                     0.0024+0.00362*t/(2*math.pi)) for t in ts],
                     0.00064, metal, segments=10)
    a.add_col_cylinder("ThreadRoot", (0,0,0.0126), 0.01250, 0.0224)
    # Model the actual 26.8 mm major diameter along its helix. The root
    # and the crest have distinct contact surfaces at the thread entrance.
    # One convex contact mesh per quarter-turn spans the same crest.
    # The chord on its inner side is embedded in the metal root.
    limits = np.linspace(0, ts[-1], 23)
    for k, (lo,hi) in enumerate(zip(limits,limits[1:])):
        arc = [(0.01276*math.cos(t), 0.01276*math.sin(t),
                0.0024+0.00362*t/(2*math.pi)) for t in np.linspace(lo,hi,9)]
        ridge = a.add_tube_sweep(f"CrestHull{k}", arc, 0.00064, metal, segments=8)
        ridge.CreateVisibilityAttr("invisible")
        UsdPhysics.CollisionAPI.Apply(ridge.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(ridge.GetPrim()).CreateApproximationAttr("convexHull")
    a.add_col_cylinder("Tip", (0,0,0.0012), 0.008, 0.0024)
    a.add_col_box("IndexLug", (0.01345,0,LUG_BOTTOM+0.00055), (0.0031,0.0018,0.0011))
    a.add_beveled_box("IndexLug", (0.01345,0,LUG_BOTTOM+0.00055), (0.0031,0.0018,0.0011),
                      metal, bevel=0.00015)
    a.add_lathe("BottomInsulator", [(.0058,.0005),(.008,.0007),(.011,.0024)], insulator)
    a.add_lathe("SolderContact", [(0,0),(.0066,0),(.007,.00035),(.0068,.00085)], metal)
    skirt = [(.012,.024),(.0124,.025),(.0127,.036),(.0130,.0395),
             (.015,.0415),(.0179,.0447),(.0201,.0474)]
    a.add_lathe("NeckSkirt",skirt,neck,segments=96)
    # Separate convex frusta retain the concave transition above the thread.
    # A single hull would fill the waist and wedge across the socket mouth.
    for i,((r0,z0),(r1,z1)) in enumerate(zip(skirt,skirt[1:])):
        hull=a.add_lathe(f"SkirtHull{i}",[(0,z0),(r0,z0),(r1,z1),(0,z1)],neck,segments=32)
        hull.MakeInvisible()
        UsdPhysics.CollisionAPI.Apply(hull.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(hull.GetPrim()).CreateApproximationAttr("convexHull")
    # G45 diffuser is a spherical cap terminating flush with the molded skirt.
    angles = np.linspace(math.asin((.0474-.0575)/.0225), math.pi/2, 57)
    globe = [(.0225*math.cos(t), .0575+.0225*math.sin(t)) for t in angles]
    shell = a.add_lathe("Diffuser", globe, glass, segments=96)
    shell.CreateNormalsAttr([Gf.Vec3f(float(math.cos(t)*math.cos(v)),float(math.cos(t)*math.sin(v)),float(math.sin(t)))
                             for t in angles for v in np.linspace(0,math.tau,96,endpoint=False)])
    shell.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    sphere = a.add_lathe("EnvelopeHull", [(0,.0474)]+globe, glass, segments=40)
    sphere.CreateVisibilityAttr("invisible")
    UsdPhysics.CollisionAPI.Apply(sphere.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(sphere.GetPrim()).CreateApproximationAttr("convexHull")
    return a


def _poses(dst, yaw):
    return dict(bulb=pose7_from_pos_quat(SRC), socket=pose7_from_pos_quat(dst, yaw_quat(yaw)))


def _entities():
    # Use the finite torsional contact patch of the repo's FR3 bulb task.
    # Sliding and torsion at the brass gate have separate material parameters.
    bind_materials({"*/left_pad/*": {"condim": 4, "mu": 1.05, "mu_torsional": 0.005},
                    "*/right_pad/*": {"condim": 4, "mu": 1.05, "mu_torsional": 0.005},
                    "*/E27Lightbulb/Collision/Tip": {"condim": 6, "mu": .9, "mu_rolling": .0004},
                    "*/MarkfrostSocket/Collision/*": {"priority": 1, "condim": 3,
                                                        "mu": 0.26, "ke": 250000., "kd": 1000.}})
    poses = _poses(DST, 0)
    entities = {}
    for key, a in (("socket",_socket()), ("bulb",_bulb())):
        # Broad-phase proximity on these millimetre-scale features needs only
        # a fraction of a millimetre. A centimetre collects idle contact rows
        # from distant ridges and can overflow the solver's contact buffer.
        for prim in a.stage.Traverse():
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                prim.CreateAttribute("newton:contactGap", Sdf.ValueTypeNames.Float).Set(0.00035)
        cfg = rigid_cfg(a.root_name, a.export("tac04_"+key), tuple(poses[key][:3]),
                        kinematic=key!="bulb", angular_damping=0.012)
        mu = 0.30 if key=="socket" else 0.90
        cfg.spawn.physics_material = RigidBodyMaterialBaseCfg(static_friction=mu,dynamic_friction=mu*0.9)
        entities[key] = cfg
    return entities


def _sample(rng, variant_id, seed):
    dst = DST + (*rng.uniform(-0.018,0.018,2),0)
    yaw = float(rng.uniform(-math.pi, math.pi))
    return EpisodeSpec(seed=seed, variant_id=variant_id, entity_poses=_poses(dst,yaw),
                       robot_joint_noise=sample_arm_joint_noise(rng, "franka_robotiq", scale_rad=0.008),
                       params={"socket_thread_yaw":yaw})


def _tool(c):
    return c.servo.tool_pos()[0].detach().cpu().numpy().astype(float)


@wp.kernel
def _axial_reaction(count: wp.array[int], shape0: wp.array[int], shape1: wp.array[int],
                    force: wp.array[wp.spatial_vector], shape_role: wp.array[int],
                    result: wp.array[float]):
    idx = wp.tid()
    if idx < count[0]:
        a, b = shape0[idx], shape1[idx]
        if a >= 0 and b >= 0:
            role = shape_role[a]
            if role * shape_role[b] == -1:
                # Newton reports force on shape 0. Retain its signed axial
                # component on the bulb, including shear on the bore wall.
                wp.atomic_add(result, 0, float(role) * force[idx][2])


class _SocketLoad:
    """Resolve the stock contact-pair masks along the fixed socket axis."""

    def __init__(self, monitor):
        pair = monitor.pair if isinstance(monitor, _SocketLoad) else monitor
        self.pair = pair
        self.role = wp.from_torch((pair.second.int() - pair.first.int()).contiguous())
        self.load = wp.zeros(1, dtype=float, device=pair.device)

    def read(self):
        c = self.pair.manager.get_contacts()
        self.load.zero_()
        wp.launch(_axial_reaction, dim=c.rigid_contact_max,
                  inputs=[c.rigid_contact_count, c.rigid_contact_shape0, c.rigid_contact_shape1,
                          c.force, self.role, self.load], device=self.pair.device)
        return wp.to_torch(self.load).clamp_min(0.)


def _controller(c):
    mode = os.environ.get("SENSETWIN_TAC_MODE", "tactile_closed_loop")
    if mode not in ("tactile_closed_loop", "blind_no_tactile"):
        raise ValueError(f"Unknown tactile mode {mode!r}")
    closed = mode=="tactile_closed_loop"
    poise_ready(c, [(c.servo, (0.44, -0.12, 0.175), rot_euler(math.pi, device=c.device), 0.032)],
                franka_joint_noise=True)
    c.pair_monitors["socket_load"] = _SocketLoad(c.pair_monitors["socket_load"])
    # The controller sees the bulb and the exterior's centre. The notch angle
    # is used solely by the evaluator after the robot has withdrawn.
    src, dst = obj_pos(c,"bulb"), obj_pos(c,"socket")
    pick = src+(0,0,NECK_Z)
    above = dst+(0,0,RIM+NECK_Z+0.026)
    yaw = START_ANGLE
    w = 0.032
    xy_trim = np.zeros(2)
    bearing_offset = np.zeros(2)
    centering = np.zeros(2)
    coax_trim = np.zeros(2)
    entry_angle = None
    bearing_yaw = START_ANGLE
    bearing_rotation = None
    tilt_trim = np.zeros(2)
    z = above[2]
    held = False
    pickup_offset = None
    grip_center_trim = np.zeros(3)
    used_ratchet = False
    pads = [c.servo.robot.body_names.index(side+"_pad") for side in ("left","right")]
    contact_z = entry_z = drop_yaw = previous_yaw = None
    contact_force = 0.
    unloaded = False
    c.bulb_damaged = c.thread_dropped = c.perched = False
    c.peak_housing = c.peak_socket = c.peak_pinch = c.seat_load = c.clockwise = 0.
    c.drop_depth = c.preload = 0.
    c.entry_kind = "none"
    c.released_frames = 0
    c.transfer_rim_gap_m = math.inf
    c.seated = False
    c.damage_reason = ""
    c.damage_event = None
    c.min_held_pinch = math.inf
    c.search_stage = "approach"
    regrasp_tick = 0
    stable_grip_ticks = 0
    ratchet_yaw = 0.
    ratchet_tcp = np.zeros(3)
    touch_tick = None
    axial_standoff = NECK_Z

    def axis():
        tilt = GRASP_TILT
        return np.array([math.sin(tilt)*math.cos(yaw),math.sin(tilt)*math.sin(yaw),-math.cos(tilt)])

    def grip_current(ctx):
        ctx.servo.robot.write_joint_effort_limit_to_sim_index(limits=0.24, joint_ids=ctx.servo.driver_ids)

    def grip(ctx):
        nonlocal w
        if not closed:
            w = max(0.0191, w - 0.00016)
            return w
        fl, fr = ctx.pair_forces["left_bulb"], ctx.pair_forces["right_bulb"]
        f = (fl+fr)/2 if max(fl,fr) < 6 else max(fl,fr)
        target = 3.3
        if ctx.thread_dropped:
            # Both jaws must keep purchasing the collar while the bottom
            # stop carries an increasing share of the axial load.
            target += 0.55*np.clip((ctx.clockwise-math.radians(32))/math.radians(40),0.,1.)
        if min(fl,fr)<2.0 and max(fl,fr)<6.0:
            f = min(f,min(fl,fr)+0.45)
        w = float(np.clip(w + np.clip(0.000035*(f-target), -0.00019,0.00012),0.007,0.034))
        ctx.grip_width = w
        return w

    def start_insert(ctx):
        nonlocal z, axial_standoff, pickup_offset
        z = _tool(ctx)[2]
        p = obj_pos(ctx,"bulb")
        centre = p + .0575*quat_rotate_vec(obj_quat_xyzw(ctx,"bulb"),(0,0,1))
        wrist = ctx.servo.hand_rot()[0].detach().cpu().numpy()
        pickup_offset = wrist.T @ (_tool(ctx)-centre)
        axial_standoff = z - p[2]
        xy_trim[:] = _tool(ctx)[:2] - p[:2]

    def insert(ctx):
        nonlocal z, yaw, regrasp_tick, ratchet_yaw, w, touch_tick, bearing_yaw, bearing_rotation, entry_angle
        nonlocal used_ratchet, stable_grip_ticks
        p = obj_pos(ctx,"bulb")
        f = ctx.pair_forces["socket_load"] if closed else 0.
        # Register the visible rigid envelope to the outside of the shroud.
        # Integral trim compensates the measured TCP-to-bulb offset during yaw.
        tcp = _tool(ctx)
        in_notch = False
        if closed and ctx.search_stage!="regrasp":
            axis_z = quat_rotate_vec(obj_quat_xyzw(ctx,"bulb"), (0,0,1))
            # Keep the pilot concentric even if the compliant jaws deflect.
            error = dst[:2] - p[:2]
            if ctx.perched or ctx.thread_dropped:
                if bearing_rotation is None:
                    bearing_offset[:] = tcp[:2] - p[:2]
                    bearing_yaw = yaw
                    bearing_rotation = ctx.servo.hand_rot()[0].detach().clone()
                angle = yaw-bearing_yaw
                cs,sn = math.cos(angle),math.sin(angle)
                offset = np.array([[cs,-sn],[sn,cs]]) @ bearing_offset
                in_notch = p[2] < PERCH-.001 and ctx.pair_forces["gate_load"] < .55
                pilot_xy = p[:2] + axis_z[:2]*(GATE-p[2])/max(axis_z[2],.5)
                error = dst[:2]-pilot_xy
                centering[:] = np.clip(centering+np.clip(.045*error,-.00004,.00004),-.0035,.0035)
                limit = .17 if used_ratchet else .08
                coax_trim[:] = np.clip(coax_trim+.015*np.array([axis_z[1],-axis_z[0]]),-limit,limit)
                pivot_shift = (tcp[2]-GATE)*np.array([coax_trim[1],-coax_trim[0]])
                xy_trim[:] = offset+centering+pivot_shift+np.clip(.25*error,-.00045,.00045)
            else:
                measured_offset = tcp[:2] - p[:2]
                xy_trim[:] += np.clip(0.24*(measured_offset-xy_trim) + 0.20*error,
                                      -0.00032, 0.00032)
                tilt_trim[:] = np.clip(tilt_trim + 0.045*np.array([axis_z[1],-axis_z[0]]),
                                      -0.14,0.14)
        if closed:
            if ctx.seated:
                return np.array([*(dst[:2]+xy_trim), z])
            if ctx.search_stage=="regrasp":
                # Let the gate bear the weight, clear the glass, unwind in
                # free space, then approach and re-acquire opposed contact.
                regrasp_tick += 1
                def blend(t):
                    u = np.clip(t, 0., 1.)
                    return u*u*(3-2*u)
                centre = p + .0575*quat_rotate_vec(obj_quat_xyzw(ctx,"bulb"),(0,0,1))
                wrist = ctx.servo.hand_rot()[0].detach().cpu().numpy()
                neck = centre + wrist @ pickup_offset + grip_center_trim
                if regrasp_tick <= 20:
                    return ratchet_tcp
                if regrasp_tick <= 72:
                    return ratchet_tcp - axis()*0.085*blend((regrasp_tick-20)/50)
                if regrasp_tick <= 180:
                    s = blend((regrasp_tick-72)/100)
                    yaw = ratchet_yaw + s*(START_ANGLE-ratchet_yaw)
                    tilt_trim[:] *= 0.94
                    return (ratchet_tcp*(1-s)+neck*s) - axis()*0.085
                if regrasp_tick <= 250:
                    return neck-axis()*0.085*(1-blend((regrasp_tick-180)/62))
                left,right = (ctx.pair_forces[k] for k in ("left_bulb","right_bulb"))
                if min(left,right)<2.0 or abs(left-right)>1.6:
                    stable_grip_ticks = 0
                    centers = ctx.servo.robot.data.body_link_pose_w.torch[0,pads,:3].detach().cpu().numpy()
                    closing = centers[1]-centers[0]
                    closing /= max(np.linalg.norm(closing),1.e-6)
                    grip_center_trim[:] = np.clip(grip_center_trim+closing*np.clip(.000015*(right-left),-.00005,.00005),
                                                  -.002,.002)
                    return neck
                # Let the grip settle on the supported bulb before loading the gate.
                stable_grip_ticks += 1
                if stable_grip_ticks < 12:
                    return neck
                used_ratchet = True
                xy_trim[:] = tcp[:2]-dst[:2]
                z = tcp[2]
                bearing_rotation = None
                # Resume from the actual TCP, then remove the pilot offset gradually.
                centering[:] = p[:2] - dst[:2]
                coax_trim[:] = 0.
                entry_angle = None
                touch_tick = ctx.step_idx
                ctx.search_stage = "search"
                regrasp_tick = 0
            if ctx.thread_dropped:
                ctx.search_stage="tighten"
                if ctx.clockwise < math.radians(97) and (ctx.clockwise < math.radians(74)
                                                       or ctx.pair_forces["stop_load"] < 1.5):
                    yaw -= math.radians(0.32)
                preload = 6.2 if ctx.clockwise>math.radians(72) else 1.95
                z += float(np.clip(0.000075*(f-preload),-0.00020,0.00025))
            elif ctx.perched:
                ctx.search_stage="search"
                # Pause on loss of bearing load to let the lug fall through
                # the narrow notch without sweeping past its far edge.
                if touch_tick is None:
                    touch_tick = ctx.step_idx
                if in_notch:
                    if entry_angle is None:
                        entry_angle=yaw
                    yaw += max(0.,min(math.radians(0.12),entry_angle+math.radians(7)-yaw))
                elif ctx.step_idx-touch_tick > 18 and 0.55<f<3.4 and p[2] > PERCH-0.0016:
                    if ctx.pair_forces["gate_load"]>0.8:
                        entry_angle=None
                    yaw += math.radians(0.32)*min(1.0, (ctx.step_idx-touch_tick-18)/65)
                z += float(np.clip(0.000023*(f-1.32),-0.00010,0.00012))
                if yaw >= math.radians(96):
                    grip_center_trim[:] = 0.
                    stable_grip_ticks = 0
                    ratchet_yaw = yaw
                    ratchet_tcp[:] = tcp
                    w = 0.0365
                    ctx.search_stage="regrasp"
            else:
                if np.linalg.norm(dst[:2]-p[:2]) < 0.00045 and np.linalg.norm(axis_z[:2])<0.04:
                    z -= 0.000065 if p[2]<PERCH+0.0018 else 0.00033
        else:
            if z <= PERCH+axial_standoff:
                yaw = max(START_ANGLE-math.radians(100), yaw-math.radians(1.1))
            z -= 0.00042
        if closed:
            z = max(tcp[2] - 0.0018, z)
        else:
            z = max(SEAT+axial_standoff-0.006, z)
        return np.array([*(dst[:2]+xy_trim), z])

    def insert_width(ctx):
        if ctx.search_stage=="regrasp" and regrasp_tick <= 250:
            return 0.0365
        return grip(ctx)

    def post(ctx):
        nonlocal held, contact_z, entry_z, previous_yaw, drop_yaw, contact_force, unloaded
        is_scripted = bool(getattr(ctx, "scripted", True))
        p = obj_pos(ctx,"bulb")
        if ctx.phase == "transfer" or (not is_scripted and p[2] > 0.045):
            # The origin is the solder contact. Include the tilted outer tip edge.
            up_z = float(np.clip(quat_up_z(obj_quat_xyzw(ctx, "bulb")), -1., 1.))
            tip_z = p[2] - 0.008 * math.sqrt(1. - up_z**2)
            ctx.transfer_rim_gap_m = min(ctx.transfer_rim_gap_m, tip_z - (dst[2] + RIM))
        fl,fr = ctx.pair_forces["left_bulb"],ctx.pair_forces["right_bulb"]
        load = ctx.pair_forces["socket_load"]
        ctx.peak_pinch = max(ctx.peak_pinch,fl,fr)
        ctx.peak_housing = max(ctx.peak_housing, ctx.pair_forces["housing_socket"])
        ctx.peak_socket = max(ctx.peak_socket,load)
        if max(fl,fr)>9.5:
            ctx.bulb_damaged=True
            ctx.damage_reason="pinch overload"
        if load>10:
            ctx.bulb_damaged=True
            ctx.damage_reason="socket overload"
        if min(fl,fr)>=0.8:
            held=True
        if held and (ctx.phase in ("lift","transfer","insert") or (not is_scripted and p[2] > 0.035)) and not ctx.seated:
            supported_regrasp = ((ctx.search_stage=="regrasp" or not is_scripted) and p[2]<=PERCH+0.0018
                                 and np.linalg.norm(p[:2]-dst[:2])<0.004)
            if not supported_regrasp:
                ctx.min_held_pinch = min(ctx.min_held_pinch,fl,fr)
                if min(fl,fr)<0.8:
                    ctx.bulb_damaged=True
                    if not ctx.damage_reason:
                        ctx.damage_reason="lost opposed contact"
        if ctx.bulb_damaged and ctx.damage_event is None:
            ctx.damage_event=dict(reason=ctx.damage_reason, step=ctx.step_idx, phase=ctx.phase,
                                  left_n=fl,right_n=fr,socket_n=load)
        qyaw = quat_yaw(obj_quat_xyzw(ctx,"bulb"))
        if ctx.phase=="insert" or not is_scripted:
            gate_load = ctx.pair_forces["gate_load"]
            if contact_z is None and gate_load>0.8 and abs(p[2]-PERCH)<0.002:
                contact_z=p[2]
                ctx.perched=True
            if entry_z is None and abs(p[2]-PERCH)<0.0005:
                entry_z=p[2]
            # A lug initially opposite the notch can pass the gate without
            # touching its top. Require measured travel and bearing on the cam.
            if (not ctx.perched and not ctx.thread_dropped and entry_z is not None
                    and entry_z-p[2]>=0.005 and ctx.pair_forces["ramp_load"]>0.4):
                ctx.thread_dropped=True
                ctx.entry_kind="direct"
                ctx.drop_depth=entry_z-p[2]
                drop_yaw=qyaw
            if contact_z is not None:
                if not ctx.thread_dropped:
                    contact_force=max(contact_force,gate_load)
                    if gate_load < 0.55*contact_force and p[2]<contact_z-0.001:
                        unloaded=True
                    if unloaded and p[2]<=contact_z-0.005:
                        ctx.thread_dropped=True
                        ctx.entry_kind="indexed"
                        ctx.drop_depth=contact_z-p[2]
                        drop_yaw=qyaw
                if gate_load and (ctx.search_stage=="search" or not is_scripted):
                    ctx.preload=gate_load if not ctx.preload else 0.95*ctx.preload+0.05*gate_load
            if ctx.thread_dropped and previous_yaw is not None:
                ctx.clockwise -= math.remainder(qyaw-previous_yaw,2*math.pi)
            if (drop_yaw is not None and ctx.clockwise>=math.pi/4 and p[2]<=SEATED_Z_MAX
                    and ctx.pair_forces["stop_load"]>=4.5):
                if not ctx.seated:
                    ctx.seat_load=ctx.pair_forces["stop_load"]
                ctx.seated=True
        previous_yaw=qyaw
        if ((ctx.phase=="withdraw" or not is_scripted) and max(fl,fr)<0.1 and ctx.pair_forces["stop_load"]>0.08
                and np.linalg.norm(_tool(ctx)-p)>0.09):
            ctx.released_frames+=1
            withdraw = np.array([*dst[:2], z+0.045])-axis()*0.035
            if (closed and ctx.seated and ctx.released_frames >= 8
                    and np.linalg.norm(_tool(ctx)-withdraw) < 0.002
                    and not hasattr(ctx, "episode_end_step")):
                ctx.withdraw_settled_step = ctx.step_idx
                ctx.episode_end_step = ctx.step_idx + round(2.5 / ctx.dt)
        else:
            ctx.released_frames=0

    c.on_post_physics=post
    def rotation(ctx):
        if ctx.phase == "orient":
            t = np.clip(ctx.step_idx / 96, 0., 1.)
            blend = t*t*(3-2*t)
            return rot_euler(math.pi, -GRASP_TILT*blend, yaw*blend, device=ctx.device)
        if bearing_rotation is not None and ctx.search_stage!="regrasp":
            return (rot_euler(*coax_trim,device=ctx.device)
                    @ rot_euler(rz=yaw-bearing_yaw,device=ctx.device) @ bearing_rotation)
        return (rot_euler(*tilt_trim, device=ctx.device)
                @ rot_euler(math.pi,-GRASP_TILT,yaw,device=ctx.device))

    def step(name,pos,width,n,speed=0.005,**kw):
        return FrankaWaypoint(name,pos,rotation,width,
                              dwell=n,max_steps=n,speed=speed,ori_weight=0.85,symmetric_jaws=False,**kw)
    def travel(name, end, width, count):
        start = None
        tick = 0

        def position(ctx):
            nonlocal start, tick
            if start is None:
                start = _tool(ctx)
            tick += 1
            t = min(tick / (count-12), 1.)
            s = t*t*t*(10-15*t+6*t*t)
            return start + s*(end-start)
        return step(name, position, width, count, 0.007)

    controller = FrankaWaypointController([
        travel("orient",pick-axis()*0.070+(0,0,0.045),w,125),
        travel("pregrasp",pick-axis()*0.078,w,64),
        travel("approach_collar",pick,w,82),
        step("pinch",pick,grip,105,on_enter=grip_current),
        travel("lift",pick+(0,0,RIM+0.026),grip,124),
        travel("transfer",above,grip,123),
        step("insert",insert,insert_width,2700,speed=0.008,on_enter=start_insert),
        step("release",lambda ctx:np.array([*(dst[:2]+xy_trim),z]),0.034,16),
        step("withdraw",lambda ctx:np.array([*dst[:2],z+0.045])-axis()*0.035,0.034,54),
    ])

    def finish(ctx, ticks):
        # The post-physics watcher latches the first bottom-stop reading.
        # End axial drive on its next control frame. The blind stroke is timed.
        if (closed and ctx.seated) or (not closed and ticks >= 250):
            controller.phase_steps = controller.wps[controller.idx].max_steps
    next(wp for wp in controller.wps if wp.name == "insert").on_step = finish
    return controller


def _check(c):
    p, dst = obj_pos(c,"bulb"), obj_pos(c,"socket")
    q = obj_quat_xyzw(c,"bulb")
    err = float(np.linalg.norm(p[:2]-dst[:2]))
    up = quat_up_z(q)
    rel = math.degrees(math.remainder(quat_yaw(q)-quat_yaw(obj_quat_xyzw(c,"socket")),2*math.pi))
    z = p[2]-dst[2]
    ok = (up>0.96 and err<0.004 and SEAT-0.00055<=z<=SEATED_Z_MAX
          and c.thread_dropped and c.drop_depth>=0.005 and c.clockwise>=math.pi/4
          and -103<=rel<=-65 and c.seated and c.released_frames>=8 and not c.bulb_damaged)
    return bool(ok),dict(up_z=up, xy_mm=err*1000, tip_z_mm=z*1000, seated_z_max_mm=1000*SEATED_Z_MAX,
                         relative_yaw_deg=rel, thread_dropped=c.thread_dropped, entry_kind=c.entry_kind, perched=c.perched,
                         drop_mm=c.drop_depth*1000, post_drop_clockwise_deg=math.degrees(c.clockwise),
                         damaged=c.bulb_damaged,damage_reason=c.damage_reason,first_damage=c.damage_event,
                         min_held_pinch_n=c.min_held_pinch if math.isfinite(c.min_held_pinch) else None,
                         released_frames=c.released_frames, withdraw_settled_step=getattr(c, "withdraw_settled_step", None),
                         min_transfer_bulb_tip_to_rim_m=c.transfer_rim_gap_m,
                         peak_pinch_n=c.peak_pinch,peak_socket_n=c.peak_socket,peak_housing_n=c.peak_housing,
                         gate_preload_n=c.preload,seat_load_n=c.seat_load)


def task_tac_04_lightbulb_screw() -> BenchTaskDef:
    # The fixed blind stroke ends after 250 insertion frames. Retain a
    # post-release settling interval in both modes.
    blind = os.environ.get("SENSETWIN_TAC_MODE", "tactile_closed_loop") == "blind_no_tactile"
    return BenchTaskDef(task_id="tac_04_lightbulb_screw", modality="tactile",robot_mode="franka_robotiq",
                        title_en="Indexing a SOLHETTA bulb in a MARKFROST marble base", title_zh="黑大理石灯座灯泡对扣旋入",
                        duration_s=32.0 if blind else 115.0,build_entities=_entities,sample_episode=_sample,controller_factory=_controller,
                        check_success=_check,audio_meta=TaskAudioMeta(mass_kg=0.052),
                        contact_pairs=[("left_bulb",("/left_pad/",),("E27Lightbulb",)),
                                       ("right_bulb",("/right_pad/",),("E27Lightbulb",)),
                                       ("socket_load", ("MarkfrostSocket",), ("E27Lightbulb",)),
                                       ("gate_load",("MarkfrostSocket/Collision/IndexGate",),("E27Lightbulb/Collision/IndexLug",)),
                                       ("ramp_load", ("MarkfrostSocket/Collision/Helix",), ("E27Lightbulb/Collision/IndexLug",)),
                                       ("housing_socket", ("XenseHousingCollider",), ("MarkfrostSocket",)),
                                       ("stop_load",("MarkfrostSocket/Collision/ContactStop",),("E27Lightbulb",))],
                        video_width=640,video_height=640,
                        camera_eye=(.83,-.48,.36),camera_lookat=(.475,-.015,.095),camera_fov=42)
