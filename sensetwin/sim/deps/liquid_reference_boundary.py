"""Analytical rigid boundary velocities for Blender liquid (tasks §22.1)."""
import ctypes
import gc
import re
import types
import numpy as np


def rotation_matrix(quaternion):
    x, y, z, w = quaternion / np.linalg.norm(quaternion)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def motion_at(poses, frame, fps):
    """Linear translation and normalized-linear quaternion interpolation.

    Frames are one-based. Velocities are physical m/s and world-axis rad/s.
    """
    row = np.clip(float(frame)-1, 0, len(poses)-1)
    lower = int(row)
    upper = min(lower+1, len(poses)-1)
    t = row-lower
    a, b = poses[lower], poses[upper]
    qa, qb = a[3:]/np.linalg.norm(a[3:]), b[3:]/np.linalg.norm(b[3:])
    if qa @ qb < 0:
        qb = -qb
    raw = (1-t)*qa+t*qb
    length = np.linalg.norm(raw)
    q = raw/length
    derivative = (qb-qa)*fps
    derivative = (derivative-q*(q @ derivative))/length
    omega = 2*(q[3]*derivative[:3]-derivative[3]*q[:3]+np.cross(q[:3],derivative[:3]))
    return (1-t)*a[:3]+t*b[:3], rotation_matrix(q), (b[:3]-a[:3])*fps, omega


def box_distance(points, half):
    q = np.abs(points)-half
    return np.linalg.norm(np.maximum(q,0),axis=-1)+np.minimum(q.max(axis=-1),0)


def vessel_distance(points, inner_half):
    """Closed 6 mm shell; local internal floor -37 mm and rim +40 mm."""
    outer = inner_half+.006
    result = box_distance(points-[0,0,-.04],[outer,outer,.003])
    for sign in (-1,1):
        xwall = box_distance(points-[sign*(inner_half+.003),0,.0015],[.003,outer,.0385])
        ywall = box_distance(points-[0,sign*(inner_half+.003),.0015],[inner_half,.003,.0385])
        result = np.minimum(result,np.minimum(xwall,ywall))
    return result


class RigidWallVelocity:
    """Supply rigid velocities before pressure and particle boundary handling.

    This adapter targets Blender's embedded Mantaflow, whose generated Python
    solver exposes grids through getDataPointer(). No vendored code is edited.
    """
    def __init__(self, poses, fps, lo, dx, panels):
        self.poses = np.asarray(poses,dtype=float)
        self.fps, self.lo, self.dx = fps, np.asarray(lo), dx
        self.panels = [(np.asarray(c),np.asarray(h),rotation_matrix(np.asarray(q))) for c,h,q in panels]
        self.calls = 0
        self.failure = None
        self.installed = set()
        self.handler = None
        self.cached_key = None
        self.cached_velocity = None

    def update(self, scope, sid, frame):
        grid = scope[f'obvel_s{sid}']
        dims = (grid.getSizeZ(),grid.getSizeY(),grid.getSizeX(),3)
        pointer = int(grid.getDataPointer(),0)
        if not pointer or type(grid).__name__ != 'MACGrid':
            raise RuntimeError('Mantaflow obstacle velocity must be a dense MAC grid')
        values = np.ctypeslib.as_array((ctypes.c_float*int(np.prod(dims))).from_address(pointer)).reshape(dims)
        key = (float(frame), dims)
        if key == self.cached_key:
            values[:] = self.cached_velocity
            self.calls += 1
            return
        position, rotation, velocity, omega = motion_at(self.poses,frame,self.fps)
        values[:] = -velocity*(.4/self.dx)
        centre = self.poses[0,:3]
        lower = np.maximum(np.floor((centre-.08-self.lo)/self.dx).astype(int),0)
        upper = np.minimum(np.ceil((centre+.08-self.lo)/self.dx).astype(int),dims[2::-1])
        x,y,z = [np.arange(a,b) for a,b in zip(lower,upper)]
        zz,yy,xx = np.meshgrid(z,y,x,indexing='ij')
        cells = np.stack((xx,yy,zz),axis=-1).reshape(-1,3)
        for component in range(3):
            coordinates = cells.astype(float)+.5
            coordinates[:,component] -= .5
            relative = coordinates*self.dx+self.lo-centre
            cup = vessel_distance(relative @ rotation,.025)
            world = relative+position
            fixed = box_distance(world-[.5,0,-.01],[.7,.7,.01])
            fixed = np.minimum(fixed,vessel_distance(world-[.5,.1,.044],.087))
            for origin,half,orientation in self.panels:
                fixed = np.minimum(fixed,box_distance((world-origin) @ orientation,half))
            use_cup = cup < fixed
            chosen = cells[use_cup]
            speed = np.cross(omega,relative[use_cup])[:,component]*(.4/self.dx)
            values[chosen[:,2],chosen[:,1],chosen[:,0],component] = speed
        self.cached_key, self.cached_velocity = key, values.copy()
        self.calls += 1

    def attach(self):
        import bpy

        def install(namespace,sid):
            name = f'liquid_step_{sid}'
            original = namespace[name]
            if getattr(original,'_rigid_wall_velocity',False):
                return
            scope = original.__globals__

            def step():
                try:
                    self.update(scope,sid,bpy.context.scene.frame_current_final)
                    return original()
                except Exception as error:
                    self.failure = error
                    raise

            step._rigid_wall_velocity = True
            namespace[name] = scope[name] = step
            self.installed.add(sid)

        @bpy.app.handlers.persistent
        def discover(scene,*args):
            for module in gc.get_objects():
                if not isinstance(module,types.ModuleType):
                    continue
                namespace = vars(module)
                for key,value in list(namespace.items()):
                    match = re.fullmatch(r'liquid_step_(\d+)',key)
                    if match and callable(value):
                        install(namespace,match.group(1))
            if scene.frame_current > 2 and self.calls:
                bpy.app.handlers.frame_change_post.remove(discover)

        self.handler = discover
        bpy.app.handlers.frame_change_post.append(discover)

    def finish(self):
        import bpy
        if self.handler in bpy.app.handlers.frame_change_post:
            bpy.app.handlers.frame_change_post.remove(self.handler)
        if self.failure is not None:
            raise RuntimeError('Analytical wall velocity failed during baking') from self.failure
        if not self.calls:
            raise RuntimeError('Analytical wall velocity did not attach to the liquid solver')
