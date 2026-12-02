"""Particle-inclusive task contract."""

from sensetwin.envs.interfaces import Task
from sensetwin.envs.workbench_common import workbench_spec, Conditions
from sensetwin.envs.audio_soft.mdp import STATE_DIM, FIELDS, PARTICLE_OFFSET
from sensetwin.envs.audio_soft.acceptance import soft_conditions
from sensetwin.sensors.tactile.backends.newton_audio_soft import MAX_PARTICLES


class SoftTask(Task):
    def __init__(self, cfg):
        self.cfg = cfg
        self.spec = workbench_spec(
            cfg,
            state_dim=STATE_DIM,
            state_terms=("scene_state",),
            success_kind=f"audio_{cfg.interaction}",
            objects=("specimen", "support"),
            extra={
                "interaction": cfg.interaction,
                "audio_generation": False,
                "deformable_model": "Newton VBD with reacting spring clips",
                "support_size_m": list(cfg.scene.support.spawn.size),
                "specimen_size_m": list(cfg.scene.specimen.spawn.size),
                "specimen_position_m": list(cfg.scene.specimen.init_state.pos),
                "particle_capacity": MAX_PARTICLES,
                "particle_position_slice": [
                    PARTICLE_OFFSET,
                    PARTICLE_OFFSET + 3 * MAX_PARTICLES,
                ],
                "particle_velocity_slice": [
                    PARTICLE_OFFSET + 3 * MAX_PARTICLES,
                    STATE_DIM,
                ],
                "metric_fields": {name: 28 + i for i, name in enumerate(FIELDS)},
            },
        )

    def success_check(self, state):
        return Conditions(soft_conditions(self.cfg.interaction, state.task_values))
