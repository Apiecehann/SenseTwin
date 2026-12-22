"""Preallocated, switchable Newton/MuJoCo weld rows (docs/sim/physics.md)."""

from dataclasses import dataclass
import warp as wp
from sensetwin.sim.upstream import resolve_symbol
from sensetwin.sim.backends.newton_builder import current_builder


@dataclass(frozen=True)
class Weld:
    name: str
    body0: str
    body1: str
    enabled: bool = True


class WeldBank:
    def __init__(self, specs, num_envs):
        self.specs = tuple(specs)
        self.num_envs = num_envs
        self.rows = {}
        self.handle = None

    def bind(self):
        manager = resolve_symbol("NewtonManager")[0]
        event = resolve_symbol("PhysicsEvent")[0]

        def once(payload=None):
            self.handle.deregister()
            builder = current_builder()
            labels = {
                label: i for i, label in enumerate(builder.body_label)
            }
            # Newton requires monotonic world IDs across equality rows.
            self.rows = {spec.name: [] for spec in self.specs}
            for env_id in range(self.num_envs):
                for spec in self.specs:
                    row = _append(builder, labels, spec, env_id)
                    self.rows[spec.name].append(row)
            _order_rows(builder, self.rows)

        self.handle = manager.register_callback(
            once, event=event.MODEL_INIT
        )
        return self

    def set_enabled(
        self, name, enabled, *, env_ids=None, relative_poses=None
    ):
        from newton import ModelFlags

        manager = resolve_symbol("NewtonManager")[0]
        model = manager.get_model()
        ids = (
            list(range(self.num_envs))
            if env_ids is None
            else [int(i) for i in env_ids]
        )
        rows = [self.rows[name][i] for i in ids]
        flags = wp.to_torch(model.mujoco.equality_constraint_enabled)
        flags[rows] = bool(enabled)
        if relative_poses is not None:
            target = wp.to_torch(model.mujoco.equality_constraint_relpose)
            target[rows] = relative_poses.to(
                device=target.device, dtype=target.dtype
            )
        manager.add_model_change(ModelFlags.CONSTRAINT_PROPERTIES)

    def reset(self, env_ids=None):
        for spec in self.specs:
            self.set_enabled(spec.name, spec.enabled, env_ids=env_ids)


def relative_pose(a, b):
    """Express pose b in frame a; both use xyzw quaternions."""
    import torch

    av = -a[:, 3:6]
    aw = a[:, 6:7]
    delta = b[:, :3] - a[:, :3]
    twice = 2 * torch.cross(av, delta, dim=-1)
    position = delta + aw * twice + torch.cross(av, twice, dim=-1)
    bv, bw = b[:, 3:6], b[:, 6:7]
    vector = aw * bv + bw * av + torch.cross(av, bv, dim=-1)
    scalar = aw * bw - (av * bv).sum(dim=-1, keepdim=True)
    return torch.cat((position, vector, scalar), dim=-1)


def _append(builder, labels, spec, env_id):
    prefix = f"/World/envs/env_{env_id}/"
    a, b = (labels[prefix + name] for name in (spec.body0, spec.body1))
    relative = wp.transform_multiply(
        wp.transform_inverse(builder.body_q[a]),
        builder.body_q[b],
    )
    world = int(builder.body_world[a])
    if world != int(builder.body_world[b]):
        raise ValueError("a weld cannot connect different environments")
    values = {
        "mujoco:equality_constraint_type": 1,  # MuJoCo mjEQ_WELD
        "mujoco:equality_constraint_objtype": 1,
        "mujoco:equality_constraint_body1": a,
        "mujoco:equality_constraint_body2": b,
        "mujoco:equality_constraint_anchor": wp.vec3(),
        "mujoco:equality_constraint_torquescale": 1.0,
        "mujoco:equality_constraint_relpose": relative,
        "mujoco:equality_constraint_joint1": -1,
        "mujoco:equality_constraint_joint2": -1,
        "mujoco:equality_constraint_polycoef": [0.0] * 5,
        "mujoco:equality_constraint_label": prefix + spec.name,
        "mujoco:equality_constraint_enabled": spec.enabled,
        "mujoco:equality_constraint_world": world,
    }
    row = builder.add_custom_values(**values)[
        "mujoco:equality_constraint_type"
    ]
    return row


def _order_rows(builder, rows):
    # Robot equalities may already span all worlds before the callback.
    attrs = builder.custom_attributes
    world = attrs["mujoco:equality_constraint_world"]
    ids = world.values
    order = sorted(range(len(ids)), key=ids.__getitem__)
    if order == list(range(len(ids))):
        return
    _reorder_columns(attrs, world, order)
    _remap(rows, order)


def _reorder_columns(attrs, world, order):
    for attr in attrs.values():
        if attr.frequency == world.frequency:
            _reorder(attr, order)


def _remap(rows, order):
    mapping = dict(zip(order, range(len(order))))
    for indices in rows.values():
        indices[:] = map(mapping.__getitem__, indices)


def _reorder(attr, order):
    if attr.values is None:
        return
    values = attr.values
    values.extend([None] * (len(order) - len(values)))
    attr.values = [values[i] for i in order]
