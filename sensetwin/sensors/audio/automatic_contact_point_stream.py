"""Transactional point rendering from automatic observations."""

from dataclasses import dataclass, replace

from .automatic_contact_impact_lineage import ImpactCursor
from .automatic_contact_normal_ports import NormalPorts, map_normals
from .automatic_contact_recovery import recover
from .newton_contact import GroupFrame
from .pbr_engine.render.point_interval import advance_interval
from .pbr_engine.render.point_patch import PatchResult, advance_point
from .pbr_engine.render.point_reconstruction import reconstruction
from .pbr_engine.render.point_trial import Verified


@dataclass(frozen=True)
class PointStep:
    normals: NormalPorts
    verified: Verified

    def residuals(self):
        return self.verified.residuals(self.normals.binding)


def render_point_interval(batch, observation, scenes, *, previous=None,
                          confirmations=None, trajectory=None, patches=None,
                          reconstruct=None):
    """Return all PointSteps or raise without consuming the opening.

    Supply a NativeBatch, frozen Scenes by world and the last PointStep
    returned by a successful interval (None declares rest). Confirmations
    are original detector events by absolute capture index. Legacy events
    and resampled sources never drive this path. Optional PatchSeries
    supplies a stationary replacement for the entire interval.

    Override the default with reconstruct(normals, index, loads).
    Return replacement world wrenches by point ordinal, shaped
    (6, samples), for the current substep.
    Pass through negative keys unchanged to preserve prediction expiry.
    """
    bindings = observation.point_bindings
    if not bindings:
        raise ValueError("missing core point bindings")
    items, opening = _interval(bindings, scenes, previous, confirmations,
                               trajectory or _stationary)
    if all((patches is None, reconstruct is None)):
        seed = getattr(observation, "seed", 0)
        reconstruct = reconstruction(batch, items, seed)
    values = _render(batch, items, opening, patches, reconstruct)
    return tuple(PointStep(current, value)
                 for (current, _), value in zip(items, values, strict=True))


def _stationary(binding):
    return ()


def _interval(bindings, scenes, previous, confirmations, trajectory):
    cursor, opening = _resume(previous)
    pending = dict(confirmations or {})
    result = []
    prior = getattr(previous, "normals", None)
    for binding in bindings:
        events = pending.pop(binding.sample_index, ())
        steps = trajectory(binding)
        mapped = _map(binding, scenes, cursor, events, steps)
        mapped = recover(mapped, prior)
        result.extend(_items(mapped, steps))
        prior = mapped
    if pending:
        raise ValueError("confirmation outside core interval")
    return result, opening


def _items(mapped, steps):
    for index in range(len(mapped.binding.clock)):
        yield _current(mapped, steps, index), index


def _resume(previous):
    cursor = ImpactCursor()
    if previous is None:
        return cursor, None
    cursor.previous = previous.normals.capture
    return cursor, previous.verified


def _map(binding, scenes, cursor, events, steps=()):
    try:
        context = binding.context
        if context is None:
            raise ValueError("missing frozen point context")
        _scene(context, scenes.get(context.world))
        return map_normals(binding, scenes, context.registry, context.policy,
                           cursor, events, steps)
    except ValueError as exc:
        raise ValueError(f"capture {binding.sample_index} {exc}") from exc


def _scene(context, scene):
    if scene is None or not scene.plan.groups:
        raise ValueError("missing compiled scene")
    if scene.frame != (context.policy.group_frame or GroupFrame()):
        raise ValueError("inconsistent capture frame")
    _coverage(context, scene)


def _coverage(context, scene):
    names = {m.id for g in scene.plan.groups for m in g.group.members}
    for shape, member in context.registry.shape_members.items():
        if context.shape_world.get(shape) in (-1, context.world):
            _member(scene, shape, member, names)


def _member(scene, shape, member, names):
    if scene.shape_members.get(shape) != member:
        raise ValueError(f"inconsistent shape mapping for {shape}")
    if member not in names:
        raise ValueError(f"missing compiled member {member}")


def _render(batch, items, opening, patches, reconstruct):
    if patches is None:
        _require_prescribed(opening)
        return advance_interval(batch, items, opening, reconstruct)
    if reconstruct is not None:
        raise ValueError("patch already replaces the measured load")
    return _patches(batch, items, opening, patches)


def _require_prescribed(opening):
    if isinstance(opening, PatchResult):
        raise ValueError("missing patch continuation")


def _patches(batch, items, opening, patches):
    result = []
    for current, index in items:
        try:
            opening = advance_point(batch, current, index, opening, patches)
        except ValueError as exc:
            capture = current.binding.sample_index
            location = f"capture {capture} substep {index}"
            raise type(exc)(f"{location} {exc}") from exc
        result.append(opening)
    return result


def _current(mapped, steps, index):
    if steps:
        return replace(mapped, scenes=steps[index].scenes)
    return mapped
