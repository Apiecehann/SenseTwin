"""Scoped contact refresh at each solver substep, for a fine thread.

Newton computes external contacts once per physics step and integrates the step in ``_num_substeps`` MuJoCo
substeps. A thread that engages a socket over a few millimetres needs the manifold between it and the socket to
follow the motion *inside* one step, or the first substep's contact drives every substep and the thread either
clips through or jams; the bulb task narrows that with an explicit per-substep refresh.

The wrapper patches ``NewtonManager._run_solver_substeps`` for as long as the caller owns one environment, so graph
capture and eager execution share the same stepping rule, and restores the previous class attribute even when
construction or stepping fails. It refuses a solver configuration the rule does not hold for: a two-state solver or
one without an external collision pipeline.

The state and control come from the v3 accessors (``get_state_0`` / ``get_control``), which are the only names the
current IsaacLab exposes; the arrays themselves are the ones the surrounding step uses.
"""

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
        state = cls.get_state_0()
        control = cls.get_control()
        for substep in range(cls._num_substeps):
            # The surrounding physics step already generated the first manifold.
            if substep:
                cls._collision_pipeline.collide(state, cls._contacts)
            cls._apply_staged_body_forces(state)
            for callback in cls._state_force_callbacks:
                callback(state)
            cls._step_solver(state, state, control, contacts, cls._solver_dt)
            state.clear_forces()

    manager._run_solver_substeps = classmethod(run)
    try:
        yield
    finally:
        manager._run_solver_substeps = original
