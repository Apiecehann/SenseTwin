"""Transactional point rendering from automatic observations."""

from dataclasses import dataclass, replace

from .automatic_contact_impact_lineage import ImpactCursor
from .automatic_contact_normal_ports import NormalPorts, map_normals
from .automatic_contact_recovery import recover
from .newton_contact import GroupFrame
from .pbr_engine.render.point_patch import advance_point
from .pbr_engine.render.point_trial import Verified


@dataclass(frozen=True)
class PointStep:
    normals: NormalPorts
    verified: Verified

    def residuals(self):
        return self.verified.residuals(self.normals.binding)


def render_point_interval(batch, observation, scenes, *, previous=None,
                          confirmations=None, trajectory=None, patches=None):
    """Return all PointSteps or raise without consuming the opening.

    Supply a NativeBatch, frozen Scenes by world and the last PointStep
    returned by a successful interval (None declares rest). Confirmations
    are original detector events by absolute capture index. Legacy events
    and resampled sources never drive this path. Optional PatchSeries
    supplies a stationary replacement for the entire interval.
    """
    bindings = observation.point_bindings
    if not bindings:
        raise ValueError("missing core point bindings")
    return _interval(batch, bindings, scenes, previous, confirmations,
                     trajectory or _stationary, patches)


def _stationary(binding):
    return ()


def _interval(batch, bindings, scenes, previous, confirmations, trajectory,
              patches):
    cursor, opening = _resume(previous)
    pending = dict(confirmations or {})
    result = []
    prior = getattr(previous, "normals", None)
    for binding in bindings:
        events = pending.pop(binding.sample_index, ())
        steps = trajectory(binding)
        mapped = _map(binding, scenes, cursor, events, steps)
        mapped = recover(mapped, prior)
        opening = _render(batch, mapped, opening, result, steps, patches)
        prior = mapped
    if pending:
        raise ValueError("confirmation outside core interval")
    return tuple(result)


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


def _render(batch, mapped, opening, result, steps, patches):
    binding = mapped.binding
    for index in range(len(binding.clock)):
        current = _current(mapped, steps, index)
        try:
            opening = advance_point(batch, current, index, opening, patches)
        except ValueError as exc:
            location = f"capture {binding.sample_index} substep {index}"
            raise type(exc)(f"{location} {exc}") from exc
        result.append(PointStep(current, opening))
    return opening


def _current(mapped, steps, index):
    if steps:
        return replace(mapped, scenes=steps[index].scenes)
    return mapped
