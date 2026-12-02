"""Scoped contact refresh for fine threads (docs/01-dependencies §14)."""

from contextlib import contextmanager

from sensetwin.sim.backends import resolve_symbol


@contextmanager
def refresh_contacts_per_substep():
    """Refresh Newton's external contacts at each MuJoCo integration step.

    The caller owns one environment and keeps the scope until it closes, so both
    graph capture and eager execution use the same stepping rule. The previous
    class descriptor is restored even when construction or stepping fails.
    """
    manager = resolve_symbol("NewtonManager")[0]
    original = manager.__dict__["_run_solver_substeps"]

    def run(cls, contacts):
        if not cls._use_single_state or not cls._needs_collision_pipeline:
            raise RuntimeError(
                "contact substeps require a single-state solver with external contacts"
            )
        for substep in range(cls._num_substeps):
            # The surrounding physics step already generated the first manifold.
            if substep:
                cls._collision_pipeline.collide(cls._state_0, cls._contacts)
            cls._step_solver(
                cls._state_0, cls._state_0, cls._control, contacts, cls._solver_dt
            )
            cls._state_0.clear_forces()

    manager._run_solver_substeps = classmethod(run)
    try:
        yield
    finally:
        manager._run_solver_substeps = original
