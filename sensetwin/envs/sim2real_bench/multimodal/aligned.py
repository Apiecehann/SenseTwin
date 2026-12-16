"""Place native geometry and wrist poses in lab coordinates for both RGB and depth."""

import numpy as np


def lab_from_native(code):
    mat = np.eye(4)
    if code == "D08":
        # The board faces native -X. Rotate around the bench centre before rendering.
        mat[:2, :2] *= -1.0
        mat[0, 3] = 0.8
    elif code in ("T06", "T07"):
        # The PiPER tasks use the centre of the table as their world origin.
        mat[0, 3] = 0.4
    return mat


class LabView:
    """Apply one rigid change of frame to the render scene. Never touch simulation state."""

    def __init__(self, renderer, transform):
        self.renderer = renderer
        self.transform = transform

    def __getattr__(self, name):
        return getattr(self.renderer, name)

    def update_scene(self, state):
        self.renderer.update_scene(state)
        R, t = self.transform[:3, :3], self.transform[:3, 3]
        for i in range(self.scene.ngeom):
            g = self.scene.geoms[i]
            g.pos[:] = R @ g.pos + t
            g.mat[:] = (R @ g.mat.reshape(3, 3)).reshape(g.mat.shape)
        for i in range(self.scene.nlight):
            lamp = self.scene.lights[i]
            if not lamp.headlight:
                lamp.pos[:] = R @ lamp.pos + t
                lamp.dir[:] = R @ lamp.dir
