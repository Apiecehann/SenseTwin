"""Robot-driven vessel state, bead resets and recorded liquid particles."""

import numpy as np
import torch
import warp as wp
from sensetwin.envs.audio_physical.env import AudioPhysicalEnv
from sensetwin.envs.audio_contents.task import ContentsTask
from sensetwin.envs.audio_contents.liquid import LiquidContents, MAX_CONTENT_PARTICLES, particle_mesh
from sensetwin.envs.audio_contents.mdp import FIELDS, PARTICLE_OFFSET
from sensetwin.envs.audio_contents.acceptance import ReversalCounter


class ContentsEnv(AudioPhysicalEnv):
    task_class = ContentsTask
    hydroelastic_bodies = ("panda_leftfinger", "panda_rightfinger", "AudioSpecimen")
    contact_dimension_bodies = hydroelastic_bodies

    def __init__(self, cfg, **kwargs):
        if cfg.scene.num_envs != 1:
            raise ValueError("contents tasks currently require num_envs=1")
        self.granular = cfg.interaction in ("shake", "granular_pour")
        if self.granular:
            self.object_names = (
                "specimen",
                "support",
                *(f"bead_{i:02d}" for i in range(27)),
            )
        self.liquid = None
        self.content_visual = None
        super().__init__(cfg, **kwargs)
        if not self.granular and cfg.sensors.views:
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
                vertices, triangles = particle_mesh(
                    self.content_positions.cpu().numpy()
                )
                self.content_visual = ParticleMeshVisual(
                    renderer,
                    vertices,
                    triangles,
                    color=(0.08, 0.42, 0.8),
                    style="liquid" if cfg.scenery == "factory-audio" else None,
                )
                # A mesh authored into a scene that is already loaded reaches no
                # frame until that scene is exported again.
                refresh_stage_views(self)
            sensors = camera_sensors(self, cfg.sensors.views)
            draw_frames(self, sensors, {v: ("rgb",) for v in sensors})
            if self.content_visual is not None:
                self.content_visual.bind()

    def _allocate_task_state(self):
        super()._allocate_task_state()
        self.content_metrics = torch.zeros((1, len(FIELDS)), device=self.device)
        self.previous_vessel = torch.zeros(3, device=self.device)
        self.content_stopped_ticks = torch.zeros(
            (), dtype=torch.long, device=self.device
        )
        self.stir_ticks = 0
        self.content_ticks = 0
        if not self.granular:
            pose = np.array(
                (*self.cfg.scene.specimen.init_state.pos, 0, 0, 0, 1), dtype=np.float32
            )
            self.liquid = LiquidContents(self.cfg.interaction, pose, self.device)
        self.read_contents()

    def _park_poses(self):
        return torch.tensor(
            [
                getattr(self.cfg.scene, name).init_state.pos
                for name in self.object_names
            ],
            device=self.device,
        )

    def _resample_task(self, env_ids):
        super()._resample_task(env_ids)
        self._write_object_poses(
            self._park_poses()[None], torch.as_tensor(env_ids, device=self.device)
        )
        pose = self.scene["specimen"].data.root_link_pose_w.torch[0]
        if self.liquid:
            self.liquid.reset(pose.cpu().numpy())
        self.content_ticks, self.stir_ticks = 0, 0
        self.content_metrics.zero_()
        self.content_stopped_ticks.zero_()
        self.previous_vessel.copy_(pose[:3])
        self.reversals = ReversalCounter(pose[0])
        self.read_contents()
        self.content_metrics[:, 9] = len(self.content_positions)
        self.initial_content_center = (
            (self.content_positions - pose[:3]).mean(0).clone()
        )

    def read_contents(self):
        if self.granular:
            self.content_positions = torch.stack(
                [
                    self.scene[f"bead_{i:02d}"].data.root_link_pose_w.torch[0, :3]
                    for i in range(27)
                ]
            )
            self.content_velocities = torch.stack(
                [
                    self.scene[f"bead_{i:02d}"].data.root_com_vel_w.torch[0, :3]
                    for i in range(27)
                ]
            )
        else:
            self.content_positions = wp.to_torch(self.liquid.state.particle_q)
            self.content_velocities = wp.to_torch(self.liquid.state.particle_qd)

    def advance_contents(self):
        self.content_ticks += 1
        if self.liquid:
            data = self.scene["specimen"].data
            self.liquid.advance(
                data.root_link_pose_w.torch[0].cpu().numpy(),
                data.root_com_vel_w.torch[0].cpu().numpy(),
            )
        self.read_contents()

    def update_contents_visual(self):
        if self.content_visual:
            vertices, _ = particle_mesh(self.content_positions.cpu().numpy())
            self.content_visual.update(vertices)

    def close(self):
        if getattr(self, "content_visual", None) is not None:
            self.content_visual.close()
        super().close()

    def restore_recorded_observations(self, recording, row):
        from sensetwin.learning.recording.schema import observation_path

        values = np.asarray(
            recording.channel(observation_path("privileged.scene_state"))[row, 0]
        )
        count = int(values[37])
        if count != len(self.content_positions):
            raise ValueError("recorded content topology differs")
        self.content_positions.copy_(
            torch.as_tensor(
                values[PARTICLE_OFFSET : PARTICLE_OFFSET + 3 * count].reshape(-1, 3),
                device=self.device,
            )
        )
        offset = PARTICLE_OFFSET + 3 * MAX_CONTENT_PARTICLES
        self.content_velocities.copy_(
            torch.as_tensor(
                values[offset : offset + 3 * count].reshape(-1, 3), device=self.device
            )
        )
        self.content_metrics.copy_(
            torch.as_tensor(values[28:PARTICLE_OFFSET][None], device=self.device)
        )
        self.update_contents_visual()
