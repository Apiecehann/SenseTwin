"""Eager manager dispatch after the normal actuator and force callbacks."""

from isaaclab_newton.physics.mjwarp_manager import NewtonMJWarpManager


class NewtonIntervalManager(NewtonMJWarpManager):
    interval_frame = None

    @classmethod
    def _step_solver(cls, state_0, state_1, control, contacts, substep_dt):
        if cls.interval_frame is None:
            return super()._step_solver(
                state_0, state_1, control, contacts, substep_dt,
            )
        cls.interval_frame.solve(cls, substep_dt)
