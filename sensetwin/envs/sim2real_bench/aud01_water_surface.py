"""Read-only surface view of the A01 solver."""

import numpy as np
import torch
import warp as wp
from pxr import UsdGeom

from .aud01_boundary import COUNT, SPACING
from .aud01_field import (
    compute_relaxed_anisotropy,
    exclude_solid_vessel_walls,
    splat_anisotropic_field,
)
from .aud01_glass import WATER_PRIM_PATH, author_omniglass_water_prim, bounces
from .aud01_mesh import buffers


class Surface:
    def __init__(self, ctx, liquid):
        self.device_str = str(ctx.device)
        self.t_device = torch.device(ctx.device)
        self.enabled = "camera_scene" in ctx.scene.sensors
        self.backend = None
        self.mesh = None
        self.pt_bind = None
        self.nm_bind = None
        self.bound_renderer = None

        self.wp_device = liquid.device
        self.n_particles = COUNT
        self.spacing_m = SPACING / 100
        self.h_cm = SPACING * 2.65
        self.x_cm = liquid.x
        self.v_cm = liquid.v
        self.phase = liquid.region
        entries = getattr(ctx.sim.render_context, "_renderer_entries", [])
        self.backend = next(
            (r for _, r in entries if hasattr(r, "invalidate_stage")), None
        )
        if self.backend is None:
            self.enabled = False
            return
        stage = self.backend._stage
        self.mesh = UsdGeom.Mesh.Get(stage, WATER_PRIM_PATH)

        self.setup(stage)
        with wp.ScopedDevice(self.wp_device):
            self.grid = wp.HashGrid(128, 128, 128)
            self.grid.reserve(self.n_particles)

            self.gnx, self.gny, self.gnz = 128, 168, 184
            self.n_vox = self.gnx * self.gny * self.gnz
            self.field_1d = wp.zeros(self.n_vox, dtype=float)
            self.mc = wp.MarchingCubes(nx=self.gnx, ny=self.gny, nz=self.gnz)

            self.centres_m = wp.zeros(self.n_particles, dtype=wp.vec3)
            self.inv_G = wp.zeros(self.n_particles, dtype=wp.mat33)
            self.extents_m = wp.zeros(self.n_particles, dtype=wp.vec3)
            self.amps = wp.zeros(self.n_particles, dtype=float)

        self.publish_mesh(liquid.kettle[:3], liquid.kettle[3:], liquid.cup)

    def setup(self, stage):
        if not self.mesh or not self.mesh.GetPrim().IsValid():
            author_omniglass_water_prim(stage)
            self.mesh = UsdGeom.Mesh.Get(stage, WATER_PRIM_PATH)
        else:
            bounces(stage)
        self.backend.invalidate_stage()

    def field(self):
        self.grid.build(self.x_cm, self.h_cm * 1.15)
        wp.launch(
            compute_relaxed_anisotropy,
            dim=self.n_particles,
            inputs=[
                self.grid.id,
                self.x_cm,
                self.v_cm,
                self.phase,
                self.centres_m,
                self.inv_G,
                self.extents_m,
                self.amps,
                self.h_cm * 1.15,
                self.spacing_m * 2.25,
            ],
        )

        c_torch = wp.to_torch(self.centres_m)
        a_torch = wp.to_torch(self.amps)
        active_c = c_torch[a_torch > 0.0]
        if active_c.numel() == 0:
            active_c = c_torch

        pad = 0.011
        lo_t = active_c.min(dim=0).values - pad
        hi_t = active_c.max(dim=0).values + pad
        dims = torch.tensor(
            [self.gnx - 1, self.gny - 1, self.gnz - 1],
            device=self.t_device,
            dtype=torch.float32,
        )
        cell_t = ((hi_t - lo_t) / dims).clamp(min=0.00120)
        hi_t = lo_t + cell_t * dims

        lo_wp = wp.vec3(
            float(lo_t[0].item()),
            float(lo_t[1].item()),
            float(lo_t[2].item()),
        )
        cell_wp = wp.vec3(
            float(cell_t[0].item()),
            float(cell_t[1].item()),
            float(cell_t[2].item()),
        )

        self.field_1d.zero_()
        wp.launch(
            splat_anisotropic_field,
            dim=self.n_particles,
            inputs=[
                self.centres_m,
                self.extents_m,
                self.inv_G,
                self.amps,
                self.field_1d,
                lo_wp,
                cell_wp,
                self.gnx,
                self.gny,
                self.gnz,
            ],
        )
        return lo_wp, cell_wp, lo_t, cell_t

    def smooth(self):
        f3 = wp.to_torch(self.field_1d).view(self.gnx, self.gny, self.gnz)
        zx = torch.zeros(
            (1, self.gny, self.gnz), device=self.t_device, dtype=torch.float32
        )
        fx = (
            0.60 * f3
            + 0.20 * torch.cat([zx, f3[:-1]], dim=0)
            + 0.20 * torch.cat([f3[1:], zx], dim=0)
        )
        zy = torch.zeros(
            (self.gnx, 1, self.gnz), device=self.t_device, dtype=torch.float32
        )
        fy = (
            0.60 * fx
            + 0.20 * torch.cat([zy, fx[:, :-1]], dim=1)
            + 0.20 * torch.cat([fx[:, 1:], zy], dim=1)
        )
        zz = torch.zeros(
            (self.gnx, self.gny, 1), device=self.t_device, dtype=torch.float32
        )
        fs_1d = (
            (
                0.60 * fy
                + 0.20 * torch.cat([zz, fy[:, :, :-1]], dim=2)
                + 0.20 * torch.cat([fy[:, :, 1:], zz], dim=2)
            )
            .reshape(-1)
            .contiguous()
        )
        field_1d_wp = wp.from_torch(fs_1d)

        return fs_1d, field_1d_wp

    def publish_mesh(
        self,
        ket_pos_m: np.ndarray,
        ket_quat: np.ndarray,
        mug_pos_m: np.ndarray,
    ) -> None:
        if not self.enabled:
            return

        with wp.ScopedDevice(self.wp_device):
            lo_wp, cell_wp, lo_t, cell_t = self.field()
            fs_1d, field_1d_wp = self.smooth()
            ket_tf_m = wp.transform(
                wp.vec3(
                    float(ket_pos_m[0]),
                    float(ket_pos_m[1]),
                    float(ket_pos_m[2]),
                ),
                wp.quat(
                    float(ket_quat[0]),
                    float(ket_quat[1]),
                    float(ket_quat[2]),
                    float(ket_quat[3]),
                ),
            )
            mug_wp_m = wp.vec3(
                float(mug_pos_m[0]), float(mug_pos_m[1]), float(mug_pos_m[2])
            )
            wp.launch(
                exclude_solid_vessel_walls,
                dim=self.n_vox,
                inputs=[
                    field_1d_wp,
                    lo_wp,
                    cell_wp,
                    ket_tf_m,
                    mug_wp_m,
                    self.gny,
                    self.gnz,
                ],
            )

            fs_3d = fs_1d.view(self.gnx, self.gny, self.gnz)
            field_wp = wp.from_torch(fs_3d)
            self.mc.surface(field=field_wp, threshold=0.34)

            pts_np, nrm_np = buffers(self, field_wp, lo_t, cell_t)
        self.write(pts_np, nrm_np)

    def write(self, pts_np, nrm_np):
        self.mesh.GetPointsAttr().Set(pts_np)
        self.mesh.GetNormalsAttr().Set(nrm_np)

        self.rebind()
        if self.pt_bind is not None:
            self.pt_bind.write([pts_np])
        if self.nm_bind is not None:
            self.nm_bind.write([nrm_np])

    def rebind(self):
        if self.pt_bind is not None and (
            self.backend._stage_dirty
            or self.bound_renderer is not self.backend._renderer
        ):
            self.close()
        if (
            self.pt_bind is None
            and self.backend._loaded is not None
            and not self.backend._stage_dirty
        ):
            self.pt_bind = self.backend._renderer.bind_array_attribute(
                [WATER_PRIM_PATH], "points", dtype="float32", shape=(3,)
            )
            self.nm_bind = self.backend._renderer.bind_array_attribute(
                [WATER_PRIM_PATH], "normals", dtype="float32", shape=(3,)
            )
            self.bound_renderer = self.backend._renderer

    def close(self) -> None:
        if (
            self.nm_bind is not None
            and self.bound_renderer is self.backend._renderer
        ):
            self.nm_bind.unbind()
        if (
            self.pt_bind is not None
            and self.bound_renderer is self.backend._renderer
        ):
            self.pt_bind.unbind()
        self.pt_bind = None
        self.nm_bind = None
        self.bound_renderer = None
