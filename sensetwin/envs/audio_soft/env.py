"""Dynamic Franka plus one VBD specimen, recorded at the shared clock."""

import numpy as np
import torch
import warp as wp
from sensetwin.sensors.tactile.backends.newton_audio_soft import SoftBinding, MAX_PARTICLES
from sensetwin.envs.audio_physical.env import AudioPhysicalEnv
from sensetwin.envs.audio_soft.task import SoftTask
from sensetwin.envs.audio_soft.mdp import FIELDS, PARTICLE_OFFSET


class SoftEnv(AudioPhysicalEnv):
    task_class = SoftTask

    def __init__(self, cfg, **kwargs):
        if cfg.scene.num_envs != 1:
            raise ValueError("audio soft tasks currently require num_envs=1")
        self.soft = SoftBinding(cfg.interaction)
        super().__init__(cfg, **kwargs)
        from sensetwin.sensors.tactile.backends.newton_audio_soft import audio_manager

        if (
            self.sim.physics_manager._step_two_way.__func__
            is not audio_manager()._step_two_way.__func__
        ):
            raise RuntimeError(
                f"Audio material requires its reacting clip solver manager: got {self.sim.physics_manager!r}, configured {cfg.sim.physics.class_type!r}"
            )
        self.soft_visual = None
        if cfg.sensors.views:
            from sensetwin.content.audio_particle_visual import ParticleMeshVisual
            from sensetwin.sensors.vision.camera_frames import (
                camera_sensors,
                draw_frames,
            )
            from sensetwin.sensors.vision.stage_reload import (
                refresh_stage_views,
                stage_renderer,
            )

            renderer = stage_renderer(self, cfg.sensors.views)
            if renderer is not None:
                self.soft_visual = ParticleMeshVisual(
                    renderer,
                    self.soft.rest,
                    self.soft.triangles,
                    style=cfg.interaction
                    if cfg.scenery == "factory-audio"
                    else None,
                )
                # A mesh authored into a scene that is already loaded reaches no
                # frame until that scene is exported again.
                refresh_stage_views(self)
            sensors = camera_sensors(self, cfg.sensors.views)
            draw_frames(self, sensors, {v: ("rgb",) for v in sensors})
            if self.soft_visual is not None:
                self.soft_visual.bind()

    def _allocate_task_state(self):
        super()._allocate_task_state()
        self.soft_metrics = torch.zeros((1, len(FIELDS)), device=self.device)
        self.rest_particles = torch.as_tensor(self.soft.rest, device=self.device)
        tip = self.rest_particles[:, 1] < self.rest_particles[:, 1].min() + 0.002
        self.initial_latch_tip = self.rest_particles[tip, 2].mean().clone()
        self.latch_reference_tip = self.initial_latch_tip.clone()
        self.latch_loaded = False
        self.previous_tool = torch.zeros(3, device=self.device)
        self.previous_patch = torch.zeros(2, device=self.device)

    def _park_poses(self):
        return torch.tensor(
            (
                self.cfg.scene.specimen.init_state.pos,
                self.cfg.scene.support.init_state.pos,
            ),
            device=self.device,
        )

    def _resample_task(self, env_ids):
        super()._resample_task(env_ids)
        # Attached clips have a deterministic rest pose; jittering only the clip
        # would preload the material and make reset itself a physical event.
        self._write_object_poses(
            self._park_poses()[None], torch.as_tensor(env_ids, device=self.device)
        )
        self.soft.reset()
        self.latch_reference_tip.copy_(self.initial_latch_tip)
        self.latch_loaded = False
        self.soft_metrics.zero_()
        self.soft_metrics[:, 11] = self.soft.count
        self.previous_tool.copy_(
            self.scene["specimen"].data.root_link_pose_w.torch[0, :3]
        )
        self.previous_patch.copy_(
            self.previous_tool[:2] - self.rest_particles[:, :2].mean(0)
        )

    def restore_recorded_observations(self, recording, row):
        from sensetwin.learning.recording.schema import observation_path

        values = np.asarray(
            recording.channel(observation_path("privileged.scene_state"))[row, 0]
        )
        count = int(values[39])
        if count != self.soft.count:
            raise ValueError("recorded deformable topology differs from built specimen")
        state = self.soft.state()
        wp.to_torch(state.particle_q).copy_(
            torch.as_tensor(
                values[PARTICLE_OFFSET : PARTICLE_OFFSET + 3 * count].reshape(-1, 3),
                device=self.device,
            )
        )
        start = PARTICLE_OFFSET + 3 * MAX_PARTICLES
        wp.to_torch(state.particle_qd).copy_(
            torch.as_tensor(
                values[start : start + 3 * count].reshape(-1, 3), device=self.device
            )
        )
        self.soft_metrics.copy_(
            torch.as_tensor(values[28:PARTICLE_OFFSET][None], device=self.device)
        )
        self.update_particle_visual()

    def update_particle_visual(self):
        if getattr(self, "soft_visual", None) is not None:
            self.soft_visual.update(self.soft.state().particle_q.numpy())

    def close(self):
        if getattr(self, "soft_visual", None) is not None:
            self.soft_visual.close()
        super().close()
