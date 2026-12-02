"""Substep evidence separating free collision from robot-driven pushing (§20)."""

import numpy as np
import warp as wp

from sensetwin.sim.backends.newton_audio_tap import TapContactMeter, sum_pair


@wp.kernel
def approach(q: wp.array(dtype=wp.transform), qd: wp.array(dtype=wp.spatial_vector),
             striker: int, receiver: int, velocity: wp.array(dtype=float)):
    a, b = qd[striker], qd[receiver]
    direction = wp.normalize(wp.transform_get_translation(q[receiver]) - wp.transform_get_translation(q[striker]))
    velocity[0] = wp.dot(wp.vec3(a[0]-b[0], a[1]-b[1], a[2]-b[2]), direction)
    velocity[1] = wp.length(wp.vec3(b[0], b[1], b[2]))


@wp.kernel
def accumulate(pair: wp.array(dtype=float), robot_a: wp.array(dtype=float),
               robot_b: wp.array(dtype=float), velocity: wp.array(dtype=float),
               history: wp.array(dtype=float), dt: float, stats: wp.array(dtype=float)):
    force = pair[0]
    robot = wp.max(robot_a[0], robot_b[0])
    stats[0] += force * dt
    stats[1] = wp.max(stats[1], force)
    stats[4] += force * dt
    if robot_a[0] > 0.05:
        history[0] = 1.0
    if force > 0.05:
        stats[2] += dt
        # Evaluate the first contact only: releasing after sustained pushing
        # must never reclassify that same contact as a free-body impact.
        if history[2] == 0.0:
            history[2] = 1.0
            stats[3] = velocity[0]
            stats[6] = history[1]
            stats[7] = robot
            stats[8] = velocity[1]
            if history[0] > 0.0 and history[1] >= 0.008 and robot < 0.05:
                if velocity[0] > 0.1 and velocity[1] < 0.02:
                    stats[5] = 1.0
    if robot < 0.05:
        history[1] += dt
    else:
        history[1] = 0.0


class CollisionContactMeter(TapContactMeter):
    """Reuse the tapping solver hook, with separate pair/robot load masks."""

    def bind(self, model):
        super().bind(model)
        self.robot = wp.array(np.asarray(["/Robot/" in p for p in model.shape_label], dtype=np.int32), device=self.device)
        if not self.robot.numpy().any():
            raise ValueError("collision meter needs robot shapes")
        self.robot_a = wp.zeros(1, device=self.device)
        self.robot_b = wp.zeros(1, device=self.device)
        self.velocity = wp.zeros(2, device=self.device)
        self.history = wp.zeros(3, device=self.device)
        self.stats = wp.zeros(9, device=self.device)
        wp.load_module(module=__name__, device=self.device)

    def before(self, state):
        wp.launch(approach, dim=1, inputs=[state.body_q, state.body_qd, self.striker,
                  self.board, self.velocity], device=self.device)

    def after(self, contacts, dt):
        if contacts is None or contacts.force is None:
            raise RuntimeError("collision meter needs solved external contact forces")
        for first, second, load in ((self.first, self.second, self.load),
                                   (self.first, self.robot, self.robot_a),
                                   (self.second, self.robot, self.robot_b)):
            load.zero_()
            wp.launch(sum_pair, dim=contacts.rigid_contact_max, inputs=[contacts.rigid_contact_count,
                      first, second, contacts.rigid_contact_shape0, contacts.rigid_contact_shape1,
                      contacts.rigid_contact_normal, contacts.force, load], device=self.device)
        wp.launch(accumulate, dim=1, inputs=[self.load, self.robot_a, self.robot_b,
                  self.velocity, self.history, dt, self.stats], device=self.device)

    def reset(self):
        super().reset()
        self.robot_a.zero_()
        self.robot_b.zero_()
        self.velocity.zero_()
        self.history.zero_()
