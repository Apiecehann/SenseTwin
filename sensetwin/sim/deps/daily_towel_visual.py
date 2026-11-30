"""Bind thick two-sided, filtered fabric to the live particle deformation."""
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom
from sensetwin.sim.deps.towel_visual import TowelVisual


class DailyTowelVisual:
    def __init__(self,env,points,triangles):
        if env.num_envs!=1:
            raise ValueError('The free towel renderer requires exactly one physical environment')
        entries=env.scene.sim.render_context._renderer_entries
        self.backend=next((r for _,r in entries if hasattr(r,'invalidate_stage')),None)
        if self.backend is None:
            raise ValueError('the approved terry towel requires the ovrtx renderer')
        # Keep the approved workaround for missing arm meshes on stage reload.
        # Expand only visual instances; the built physics model is unchanged.
        robot=self.backend._stage.GetPrimAtPath('/World/envs/env_0/Robot')
        for prim in list(Usd.PrimRange(robot)):
            if prim.IsInstance() and prim.GetName()=='visuals':prim.SetInstanceable(False)
        self.bound_renderer=None
        cfg=dict(grid=[env.cfg.cloth_grid_size]*2,size_m=[.37,.37],seed=31,terry_spacing_m=.0013,
                 terry_height_m=.001,terry_yarn_width_m=.00038,
                 render_thickness_m=.0036,collision_thickness_m=.004,
                 pile_mode='filtered',pile_compression=True,floor_z=.02,device=env.device)
        out=Path('temp/four-tasks/towel-material-square');out.mkdir(parents=True,exist_ok=True)
        # The single free sheet already uses world-space particle coordinates.
        self.visual=TowelVisual(self.backend._stage,cfg,points,triangles,out,root='/World')
        self.backend.invalidate_stage()

    def bind(self):
        if self.bound_renderer is self.backend._renderer:return
        self.visual.bind(self.backend._renderer)
        self.bound_renderer=self.backend._renderer

    def update(self,points):
        if self.bound_renderer is not None and (
            self.backend._stage_dirty or self.bound_renderer is not self.backend._renderer):
            self.close()
        self.visual.update(np.asarray(points,np.float32))
        # Keep the USD scene current as well as the GPU binding, so appearance
        # reloads cannot put the cloth back into its undeformed state.
        for path,name,value in self.visual.updates:
            prim=self.backend._stage.GetPrimAtPath(path)
            prim.GetAttribute(name).Set(value)
            if name=='points':
                UsdGeom.Boundable(prim).CreateExtentAttr(np.stack((value.min(0),value.max(0))))
        if self.bound_renderer is None and self.backend._loaded is not None and not self.backend._stage_dirty:
            self.bind()

    def close(self):
        if self.bound_renderer is self.backend._renderer:self.visual.close()
        else:self.visual.bindings=[]
        self.bound_renderer=None
