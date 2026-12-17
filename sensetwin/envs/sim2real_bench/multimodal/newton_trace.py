"""Pre-action camera alignment and the archived contact experiment."""

from dataclasses import asdict, is_dataclass
import json
import os

import numpy as np


def camera_settings():
    from .studio import FELT_SHA

    render = dict(
        studio="lab_felt_v5_usd",
        lab_surface_sha256=FELT_SHA,
        spp=int(os.getenv("SENSETWIN_OVRTX_CAMERA_SPP", "0")),
        exposure_ev=float(os.getenv("SENSETWIN_STUDIO_EXPOSURE_EV", "0")),
    )
    if os.getenv("SENSETWIN_D04_GRIP_PILOT"):
        render["controller_pilot"] = os.environ["SENSETWIN_D04_GRIP_PILOT"]
    return render


class NewtonTrace:
    """Camera-only callback for the locked D-series expert's capture hook.

    The hook and common D06 studio are enabled together by the upstream
    SENSETWIN_COLLECT_CONTACTS flag. Do not touch the physics callbacks.
    """

    def __init__(self, env):
        self.rgb_time = []
        self.rgb_pose = []

    def before(self, step, names, sensed):
        if step != len(self.rgb_time):
            raise ValueError("Camera step mismatch")
        self.rgb_time.append(np.stack([sensed["camera:" + k]["timing"][0] for k in names]))
        self.rgb_pose.append(np.stack([sensed["camera:" + k]["pose"][0] for k in names]))

    def save(self, folder):
        render = camera_settings()
        np.savez_compressed(
            folder / "camera_stream.npz",
            rgb_timing=self.rgb_time,
            rgb_pose=self.rgb_pose,
            render=json.dumps(render),
            hz=30,
        )


class ContactTrace:
    """Capture the solver's last substep at each decision, never the next action's contacts."""

    def __init__(self, env):
        self.env = env
        self.manager = env.sim.physics_manager
        self.labels = list(self.manager.get_model().shape_label)
        self.contacts = []
        self.jaw = []
        self.rgb_time = []
        self.rgb_pose = []
        self.phase = []
        self.meta = getattr(env.task, "audio_meta", None)
        self.stack = getattr(env.task, "task_id", "") == "3d_01_stack_blocks_three"
        if self.stack:
            # D01 has an initial advance before frame 0. Observe rather than
            # replacing the native collision audit used by the controller.
            if env.cfg.decimation != 8 or not np.isclose(env.cfg.sim.dt, 1 / 240):
                raise ValueError("Unexpected D01 physics rate")
            ctx = env.context(0)
            self.initial_callback = ctx.on_contact_substep
            self.stack_contacts, self.stack_poses, self.stack_velocities = [], [], []
            model = self.manager.get_model()
            self.body_ids = model.shape_body.numpy().copy()
            self.mass = model.body_mass.numpy().copy()
            self.shape_local = model.shape_transform.numpy().copy()
            self.sizes = model.shape_scale.numpy().copy() if hasattr(model, "shape_scale") else None
            ctx.on_contact_substep = self._observe_stack

    def _observe_stack(self, ctx, time):
        if self.initial_callback is not None:
            self.initial_callback(ctx, time)
        state = self.manager.get_state_0()
        self._contacts(len(self.stack_poses), self.stack_contacts)
        self.stack_poses.append(state.body_q.numpy().copy())
        self.stack_velocities.append(state.body_qd.numpy().copy())

    def _contacts(self, step, target):
        import warp as wp

        c = self.manager.get_contacts()
        if c.force is None:
            raise RuntimeError("Newton solved contacts are unavailable")
        n = int(c.rigid_contact_count.numpy()[0])
        if n > c.rigid_contact_max:
            raise RuntimeError("Truncated contact stream")
        if n:

            def read(x):
                return wp.to_torch(x)[:n].detach().cpu().numpy()

            a, b = read(c.rigid_contact_shape0), read(c.rigid_contact_shape1)
            normal = read(c.rigid_contact_normal)
            force = read(c.force)[:, :3]
            load = np.abs((force * normal).sum(axis=-1))
            good = (a >= 0) & (b >= 0)
            rows = np.column_stack(
                (
                    np.full(n, step),
                    a,
                    b,
                    read(c.rigid_contact_point0),
                    read(c.rigid_contact_point1),
                    normal,
                    force,
                    load,
                )
            )
            target.append(rows[good].astype(np.float32))

    def before(self, step, names, sensed):
        if len(self.jaw) != step:
            raise ValueError("Contact/camera step mismatch")
        self._contacts(step, self.contacts)
        if self.stack and len(self.stack_poses) != 8 * (step + 1):
            raise ValueError("Lost D01 substep alignment")
        self.jaw.append(self.env.jaw_forces_6d()[0].copy())
        self.rgb_time.append(np.stack([sensed["camera:" + k]["timing"][0] for k in names]))
        self.rgb_pose.append(np.stack([sensed["camera:" + k]["pose"][0] for k in names]))
        self.phase.append(str(getattr(self.env.context(0), "phase", "")))

    def save(self, folder):
        if self.stack:
            self.env.context(0).on_contact_substep = self.initial_callback
            if len(self.stack_poses) != (len(self.jaw) + 1) * 8:
                raise ValueError("D01 did not record every solved substep")
            np.savez_compressed(
                folder / "stack.npz",
                pose=self.stack_poses,
                velocity=self.stack_velocities,
                contacts=np.concatenate(self.stack_contacts),
                body=self.body_ids,
                mass=self.mass,
                local=self.shape_local,
                labels=self.labels,
                hz=240,
                decision_ticks=np.arange(len(self.jaw)) * 8 + 7,
                **({} if self.sizes is None else {"sizes": self.sizes}),
            )

        meta = asdict(self.meta) if is_dataclass(self.meta) else {}
        render = camera_settings()
        rows = np.concatenate(self.contacts) if self.contacts else np.empty((0, 16), np.float32)
        if not np.isfinite(rows).all():
            raise ValueError("Non-finite Newton contacts")
        np.savez_compressed(
            folder / "contact_stream.npz",
            contacts=rows,
            labels=self.labels,
            jaw_force_n=self.jaw,
            rgb_timing=self.rgb_time,
            rgb_pose=self.rgb_pose,
            phase=self.phase,
            audio_meta=json.dumps(meta, default=str),
            render=json.dumps(render),
            hz=30,
            columns="step shape0 shape1 point0_body_m[3] point1_body_m[3] normal[3] force_N[3] normal_load_N",
        )
