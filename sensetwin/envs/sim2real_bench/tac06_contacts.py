"""Read four assigned GelSight contact patches."""

import torch
from warp import to_torch
from .score_tac import tool as tool

from sensetwin.sim.backends.newton_pair_force import PairNormalForce


def pad_monitors(c, targets):
    labels = c.sim.physics_manager.get_model().shape_label
    c.assigned_pads = {}
    c.contact_normals = {s: [0.0, 0.0] for s in ("left", "right")}
    for side, prop in zip(("left", "right"), targets):
        for jaw in ("left", "right"):
            pads = tuple(
                s
                for s in labels
                if f"/Robot{side.title()}/" in s
                and f"aloha_{jaw}_finger_grip_pad_col" in s
            )
            c.assigned_pads[side, jaw] = PairNormalForce(
                c.sim.physics_manager,
                pads,
                (prop,),
                c.scene.num_envs,
                c.device,
            )


def normals(c, side):
    return c.contact_normals[side]


def pad_resultant(c, side, torque_body=None):
    """World force and optional moment around the local screw axis."""
    pm = c.assigned_pads[side, "left"]
    contacts = pm.manager.get_contacts()
    n = min(
        int(contacts.rigid_contact_count.numpy()[0]),
        contacts.rigid_contact_max,
    )
    a, b = (
        to_torch(buf)[:n].long()
        for buf in (
            contacts.rigid_contact_shape0,
            contacts.rigid_contact_shape1,
        )
    )
    valid = (a >= 0) & (b >= 0)
    a, b = a.clamp(min=0), b.clamp(min=0)
    valid &= (pm.world[a] == c.env_id) & (pm.world[b] == c.env_id)
    wrench = to_torch(contacts.force)[:n]
    load = (
        (wrench[:, :3] * to_torch(contacts.rigid_contact_normal)[:n])
        .sum(-1)
        .abs()
    )
    for i, jaw in enumerate(("left", "right")):
        pad = c.assigned_pads[side, jaw].first
        pair = ((pad[a] & pm.second[b]) | (pad[b] & pm.second[a])) & valid
        c.contact_normals[side][i] = float(load[pair].sum().item())
    pads = pm.first | c.assigned_pads[side, "right"].first
    sign = (
        (pads[b] & pm.second[a]).float() - (pads[a] & pm.second[b]).float()
    ) * valid
    force = wrench[:, :3] * sign[:, None]
    total = force.sum(0).cpu().numpy()
    if torque_body is None:
        return total
    # Contact points are body-local. Rotate the force into the cap frame before
    # forming r x F. The solver supplies the torsional couple at the contact.
    q = c.scene[torque_body].data.root_link_pose_w.torch[c.env_id, 3:]
    r = torch.where(
        pm.second[a, None],
        to_torch(contacts.rigid_contact_point0)[:n],
        to_torch(contacts.rigid_contact_point1)[:n],
    )

    def local(v):
        axis = -q[:3].expand_as(v)
        t = 2 * torch.cross(axis, v, dim=-1)
        return v + q[3] * t + torch.cross(axis, t, dim=-1)

    moment = torch.cross(r, local(force), dim=-1) + local(
        wrench[:, 3:] * sign[:, None]
    )
    return total, float(moment[:, 2].sum().item())
