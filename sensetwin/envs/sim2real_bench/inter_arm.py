"""Cross-arm solver contacts and triangle-surface distances for the installed ALOHA tool."""
from functools import lru_cache
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

DISTAL = ("aloha_lower_forearm_link", "aloha_wrist_link", "aloha_gripper_base",
          "aloha_left_finger_link", "aloha_right_finger_link")


@lru_cache(maxsize=6)
def _surfaces(usd_path, body_names):
    import coal
    import trimesh
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(usd_path)
    xforms = UsdGeom.XformCache()
    bodies = {p.GetName(): p for p in stage.Traverse() if p.GetName() in body_names}
    groups = {}
    found = set()
    for prim in stage.Traverse():
        img = UsdGeom.Imageable(prim)
        if not (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Cube)):
            continue
        if img.ComputeVisibility() == "invisible" or img.ComputePurpose() == "guide":
            continue
        # The converter duplicates each proximal CAD visual as a collision mesh.
        if prim.HasAPI(UsdPhysics.CollisionAPI) and prim.GetName().endswith("_1"):
            continue
        parents = [p.name for p in prim.GetPath().GetPrefixes()]
        matching = [n for n in parents if n in DISTAL]
        if not matching:
            continue
        found.add(matching[-1])
        body = next(n for n in reversed(parents) if n in bodies)
        matrix = np.asarray(xforms.ComputeRelativeTransform(prim, bodies[body])[0])
        if prim.IsA(UsdGeom.Cube):
            cube = trimesh.creation.box(np.full(3, UsdGeom.Cube(prim).GetSizeAttr().Get()))
            verts, faces = cube.vertices, cube.faces
        else:
            mesh = UsdGeom.Mesh(prim)
            verts = np.asarray(mesh.GetPointsAttr().Get())
            counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
            indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
            if np.all(counts == 3):
                faces = indices.reshape(-1, 3)
            else:
                faces = [(indices[i], indices[i+j], indices[i+j+1])
                         for i, n in zip(np.cumsum(counts)-counts, counts) for j in range(1, n-1)]
        points = verts @ matrix[:3, :3] + matrix[3, :3]
        groups.setdefault(body, []).append(points[np.asarray(faces)])
    if found != set(DISTAL):
        raise RuntimeError(f"Missing distal visual geometry in {usd_path}: {set(DISTAL)-found}")
    result = []
    for name, triangles in groups.items():
        triangles = np.concatenate(triangles)
        bvh = coal.BVHModelOBBRSS()
        bvh.beginModel(len(triangles), 3 * len(triangles))
        for a, b, c in triangles:
            bvh.addTriangle(a, b, c)
        bvh.endModel()
        lo = triangles.min(axis=(0, 1))
        hi = triangles.max(axis=(0, 1))
        result.append((body_names.index(name), bvh, np.array(list(product(*zip(lo, hi))))))
    return result


class InterArmGate:
    def __init__(self, ctx):
        import coal
        self.coal = coal
        self.arms = (ctx.servo.left.robot, ctx.servo.right.robot)
        self.surfaces = [_surfaces(str(a.cfg.spawn.usd_path), tuple(a.body_names)) for a in self.arms]
        solver = ctx.sim.physics_manager._solver
        self.data = solver.mjw_data
        names = [solver.mj_model.geom(i).name or "" for i in range(solver.mj_model.ngeom)]
        self.side = np.array([int("/RobotLeft/" in n) - int("/RobotRight/" in n) for n in names])
        if not (-1 in self.side and 1 in self.side):
            raise RuntimeError("Both arms must have named solver collision geometry")
        self.steps = set()
        self.minimum = np.inf
        self.closest = None
        self.request = coal.DistanceRequest()
        self.request.abs_err = self.request.rel_err = 0.0
        self.request.enable_signed_distance = False

    def contacts(self, step):
        if step in self.steps:
            return
        count = int(self.data.nacon.numpy()[0])
        if count:
            pairs = self.data.contact.geom.numpy()[:count]
            near = self.data.contact.dist.numpy()[:count] <= 0.0002
            valid = pairs[near & (pairs >= 0).all(axis=1)]
            if np.any(self.side[valid[:, 0]] * self.side[valid[:, 1]] == -1):
                self.steps.add(step)

    def sample(self, step, phase):
        objects = []
        for arm, surfaces in zip(self.arms, self.surfaces):
            poses = arm.data.body_link_pose_w.torch[0].detach().cpu().numpy()
            entries = []
            for i, bvh, corners in surfaces:
                pos = poses[i, :3].astype(float)
                rot = Rotation.from_quat(poses[i, 3:]).as_matrix()
                box = corners @ rot.T + pos
                entries.append((bvh, self.coal.Transform3s(rot, pos), box.min(0), box.max(0), arm.body_names[i]))
            objects.append(entries)
        # An AABB gap is a lower bound. Evaluate closest candidates first and
        # discard only pairs provably farther than this frame's exact minimum.
        candidates = []
        for l, r in product(*objects):
            gaps = np.maximum(0, np.maximum(l[2] - r[3], r[2] - l[3]))
            candidates.append((np.linalg.norm(gaps), l, r))
        best = np.inf
        for bound, l, r in sorted(candidates, key=lambda x: x[0]):
            if bound >= best:
                break
            dist = self.coal.distance(l[0], l[1], r[0], r[1], self.request, self.coal.DistanceResult())
            if not np.isfinite(dist):
                raise RuntimeError("Invalid inter-arm triangle distance")
            best = min(best, max(0., dist))
            if best < self.minimum:
                self.minimum = best
                self.closest = [int(step), phase, l[-1], r[-1]]
        self.contacts(step)

    def apply(self, ok, metrics):
        mm = self.minimum * 1000.
        metrics.setdefault("kinematics", {}).update(inter_arm_contact_steps=len(self.steps),
            min_inter_arm_clearance_mm=float(mm), closest_inter_arm_step_phase_links=self.closest)
        return bool(ok and not self.steps and np.isfinite(mm) and mm >= 12.0)
