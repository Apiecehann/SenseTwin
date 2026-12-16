"""Read-only Newton contact stream keyed to the pre-action camera decisions."""

from dataclasses import asdict, is_dataclass
import json
import os

import numpy as np


class NewtonTrace:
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

    def before(self, step, names, sensed):
        import warp as wp

        if len(self.jaw) != step:
            raise ValueError("Contact/camera step mismatch")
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
            self.contacts.append(rows[good].astype(np.float32))
        self.jaw.append(self.env.jaw_forces_6d()[0].copy())
        self.rgb_time.append(np.stack([sensed["camera:" + k]["timing"][0] for k in names]))
        self.rgb_pose.append(np.stack([sensed["camera:" + k]["pose"][0] for k in names]))
        self.phase.append(str(getattr(self.env.context(0), "phase", "")))

    def save(self, folder):
        from .studio import FELT_SHA

        meta = asdict(self.meta) if is_dataclass(self.meta) else {}
        render = dict(
            studio="lab_felt_v5_usd",
            lab_surface_sha256=FELT_SHA,
            spp=int(os.getenv("SENSETWIN_OVRTX_CAMERA_SPP", "0")),
            exposure_ev=float(os.getenv("SENSETWIN_STUDIO_EXPOSURE_EV", "0")),
        )
        if os.getenv("SENSETWIN_D04_GRIP_PILOT"):
            render["controller_pilot"] = os.environ["SENSETWIN_D04_GRIP_PILOT"]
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
