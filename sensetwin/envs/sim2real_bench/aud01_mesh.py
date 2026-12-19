"""Mesh smoothing and outward winding from the particle density field."""

import torch
import warp as wp

from .aud01_glass import MAX_WATER_TRIS, MAX_WATER_VERTS


def degrees(v_world, tris):
    n_v = len(v_world)
    n_t = len(tris)
    deg = torch.zeros((n_v, 1), device=v_world.device, dtype=torch.float32)
    ones = torch.ones((n_t, 1), device=v_world.device, dtype=torch.float32)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        ia, ib = tris[:, a], tris[:, b]
        deg.index_add_(0, ia, ones)
        deg.index_add_(0, ib, ones)
    inv_deg = 1.0 / deg.clamp(min=1.0)
    has_nb = deg > 0

    return inv_deg, has_nb


def smooth(v_world, tris):
    inv_deg, has_nb = degrees(v_world, tris)
    for lam_s in (0.45, -0.47) * 4:
        acc = torch.zeros_like(v_world)
        for a, b in ((0, 1), (1, 2), (2, 0)):
            ia, ib = tris[:, a], tris[:, b]
            acc.index_add_(0, ia, v_world[ib])
            acc.index_add_(0, ib, v_world[ia])
        lap = acc * inv_deg - v_world
        v_world = torch.where(has_nb, v_world + lam_s * lap, v_world)

    return v_world


def outward(field_wp, cell_t, lo_t, v_world):
    nx, ny, nz = field_wp.shape
    fs_post = wp.to_torch(field_wp)
    gx_f = torch.zeros_like(fs_post)
    gy_f = torch.zeros_like(fs_post)
    gz_f = torch.zeros_like(fs_post)
    gx_f[1:-1] = (-0.5 * (fs_post[2:] - fs_post[:-2])) / cell_t[0]
    gy_f[:, 1:-1] = (-0.5 * (fs_post[:, 2:] - fs_post[:, :-2])) / cell_t[1]
    gz_f[:, :, 1:-1] = (
        -0.5 * (fs_post[:, :, 2:] - fs_post[:, :, :-2])
    ) / cell_t[2]
    grad_f = torch.stack([gx_f, gy_f, gz_f], dim=-1)

    vc = (v_world - lo_t[None, :]) / cell_t[None, :]
    vc_x = vc[:, 0].clamp(1.0, nx - 2.001)
    vc_y = vc[:, 1].clamp(1.0, ny - 2.001)
    vc_z = vc[:, 2].clamp(1.0, nz - 2.001)
    x0, y0, z0 = vc_x.floor().long(), vc_y.floor().long(), vc_z.floor().long()
    tx = (vc_x - x0.to(torch.float32))[:, None]
    ty = (vc_y - y0.to(torch.float32))[:, None]
    tz = (vc_z - z0.to(torch.float32))[:, None]
    c00 = grad_f[x0, y0, z0] * (1.0 - tx) + grad_f[x0 + 1, y0, z0] * tx
    c01 = (
        grad_f[x0, y0, z0 + 1] * (1.0 - tx) + grad_f[x0 + 1, y0, z0 + 1] * tx
    )
    c10 = (
        grad_f[x0, y0 + 1, z0] * (1.0 - tx) + grad_f[x0 + 1, y0 + 1, z0] * tx
    )
    c11 = (
        grad_f[x0, y0 + 1, z0 + 1] * (1.0 - tx)
        + grad_f[x0 + 1, y0 + 1, z0 + 1] * tx
    )
    g_out = (c00 * (1.0 - ty) + c10 * ty) * (1.0 - tz) + (
        c01 * (1.0 - ty) + c11 * ty
    ) * tz

    return g_out


def buffers(self, field_wp, lo_t, cell_t):
    n_v = int(self.mc.verts.shape[0])
    n_t = min(MAX_WATER_TRIS, int(self.mc.indices.shape[0]) // 3)

    pts_buf = torch.zeros(
        (MAX_WATER_VERTS, 3), device=self.t_device, dtype=torch.float32
    )
    pts_buf[:, 2] = -2.0
    nrm_buf = torch.zeros(
        (MAX_WATER_VERTS, 3), device=self.t_device, dtype=torch.float32
    )
    nrm_buf[:, 2] = 1.0

    if n_v > 0 and n_t > 0:
        v_grid = wp.to_torch(self.mc.verts)[:n_v].clone()
        tris = (
            wp.to_torch(self.mc.indices)[: n_t * 3]
            .view(n_t, 3)
            .to(torch.long)
        )
        v_world = lo_t[None, :] + v_grid * cell_t[None, :]

        v_world = smooth(v_world, tris)
        g_out = outward(field_wp, cell_t, lo_t, v_world)
        p0 = v_world[tris[:, 0]]
        p1 = v_world[tris[:, 1]]
        p2 = v_world[tris[:, 2]]
        fn = torch.cross(p1 - p0, p2 - p0, dim=-1)
        g_face = g_out[tris].mean(dim=1)
        flip = (fn * g_face).sum(dim=-1) < 0.0
        if flip.any():
            tris[flip] = tris[flip][:, [0, 2, 1]]
            p1 = v_world[tris[:, 1]]
            p2 = v_world[tris[:, 2]]
            fn = torch.cross(p1 - p0, p2 - p0, dim=-1)

        vn = torch.zeros_like(v_world)
        vn.index_add_(0, tris[:, 0], fn)
        vn.index_add_(0, tris[:, 1], fn)
        vn.index_add_(0, tris[:, 2], fn)
        vn = vn / torch.linalg.norm(vn, dim=-1, keepdim=True).clamp(min=1e-12)

        kv = n_t * 3
        pts_buf[:kv] = v_world[tris].reshape(kv, 3)
        nrm_buf[:kv] = vn[tris].reshape(kv, 3)

    pts_np = pts_buf.detach().cpu().numpy()
    nrm_np = nrm_buf.detach().cpu().numpy()

    return pts_np, nrm_np
