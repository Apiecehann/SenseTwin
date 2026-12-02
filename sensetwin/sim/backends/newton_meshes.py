"""Preserve task-critical concavities during upstream replication (docs/02-tasks §14).

The pinned Isaac Lab cloner applies convex hulls to all collision meshes, including
USD SDF thread geometry. Limit that approximation inside one scene-build scope;
restore the class method even if construction fails.
"""

from contextlib import contextmanager
from fnmatch import fnmatchcase

from sensetwin.sim.backends import resolve_symbol


@contextmanager
def preserve_collision_meshes(patterns):
    patterns = tuple(patterns)
    if not patterns:
        yield
        return
    builder_type = resolve_symbol("ModelBuilder")[0]
    flags_type = resolve_symbol("ShapeFlags")[0]
    original = builder_type.approximate_meshes
    matched = set()

    def approximate(
        builder,
        method="convex_hull",
        shape_indices=None,
        raise_on_failure=False,
        keep_visual_shapes=False,
        **kwargs,
    ):
        if shape_indices is None:
            shape_indices = [
                i
                for i, flags in enumerate(builder.shape_flags)
                if int(flags) & int(flags_type.COLLIDE_SHAPES)
            ]
        retained = []
        for index in shape_indices:
            label = builder.shape_label[index]
            hits = [pattern for pattern in patterns if fnmatchcase(label, pattern)]
            if hits:
                matched.update(hits)
            else:
                retained.append(index)
        if not retained:
            return set()
        return original(
            builder, method, retained, raise_on_failure, keep_visual_shapes, **kwargs
        )

    builder_type.approximate_meshes = approximate
    try:
        yield
        missing = set(patterns) - matched
        if missing:
            raise ValueError(
                f"preserved collision meshes were not found: {sorted(missing)}"
            )
    finally:
        builder_type.approximate_meshes = original
