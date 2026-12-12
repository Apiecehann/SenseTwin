"""Classify captured shapes without guessing from their names."""
from __future__ import annotations


def contact_roles(batch, registry):
    """Return unresolved shapes, ignored pairs and unsupported contacts."""
    unresolved, ignored = set(), set()
    for sample in batch.contacts:
        _classify(sample, registry, unresolved, ignored)
    return tuple(sorted(unresolved)), tuple(sorted(ignored)), ()


def _classify(sample, registry, unresolved, ignored):
    shapes = (sample.shape0, sample.shape1)
    if _ignored(shapes, registry):
        ignored.add(shapes)
    elif _has_unresolved(shapes, registry):
        unresolved.update(_unresolved(shapes, registry))


def _ignored(shapes, registry):
    members = tuple(registry.shape_members.get(shape) for shape in shapes)
    same_member = None not in members and members[0] == members[1]
    return (same_member or shapes[0] == shapes[1]
            or any(shape in registry.ignored_shapes for shape in shapes))


def _has_unresolved(shapes, registry):
    participating = any(shape in registry.shape_members for shape in shapes)
    return participating and any(
        shape not in registry.external_shapes
        and registry.shape_members.get(shape) is None for shape in shapes)


def _unresolved(shapes, registry):
    return tuple(shape for shape in shapes
                 if registry.shape_members.get(shape) is None)
