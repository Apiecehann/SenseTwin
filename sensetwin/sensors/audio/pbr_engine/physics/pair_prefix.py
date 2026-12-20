"""Verify coupled point ownership and timing on the current step."""

from collections import defaultdict


def verified(binding, step):
    if not step.coupled_solves:
        return {}
    points = participants(step)
    claims = unique(tuple((c.interaction, c) for c in step.coupled_solves))
    for key, claim in claims.items():
        _scope(binding, step, claim)
        _coverage(points[key], claim)
    return claims


def participants(step):
    points = defaultdict(list)
    for point in step.points:
        if point.participates:
            points[point.interaction].append(point)
    return points


def _scope(binding, step, claim):
    clock = (step.substep_index, step.start_s, step.end_s)
    if clock != (claim.substep_index, claim.start_s, claim.end_s):
        raise ValueError("stale coupled solve")
    capture = binding.sample_index, binding.capture_sequence
    if capture != (claim.sample_index, claim.capture_sequence):
        raise ValueError("wrong coupled capture")
    _identity(claim.solve_id)


def _identity(solve_id):
    if not isinstance(solve_id, str) or not solve_id.strip():
        raise ValueError("missing coupled solve identity")


def _coverage(points, claim):
    if not points or tuple(points) != claim.points:
        raise ValueError("incomplete coupled solve")
    _owners(points, claim.interaction[0])


def _owners(points, world):
    if len({p.owner for p in points}) != 1:
        raise ValueError("ambiguous coupled owners")
    owner = points[0].owner
    if owner is not None and owner.world != world:
        raise ValueError("wrong coupled owner world")


def unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate claim")
    return result
