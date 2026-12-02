"""Contents contract and explicit initial fluid-coupling limitation."""

from sensetwin.envs.interfaces import Task
from sensetwin.envs.workbench_common import workbench_spec, Conditions
from sensetwin.envs.audio_contents.mdp import STATE_DIM, FIELDS, PARTICLE_OFFSET
from sensetwin.envs.audio_contents.acceptance import contents_conditions
from sensetwin.envs.audio_contents.liquid import MAX_CONTENT_PARTICLES


class ContentsTask(Task):
    def __init__(self, cfg):
        self.cfg = cfg
        granular = cfg.interaction in ("shake", "granular_pour")
        objects = (
            ("specimen", "support", *(f"bead_{i:02d}" for i in range(27)))
            if granular
            else ("specimen", "support")
        )
        self.spec = workbench_spec(
            cfg,
            state_dim=STATE_DIM,
            state_terms=("scene_state",),
            success_kind=f"audio_{cfg.interaction}",
            objects=objects,
            extra={
                "interaction": cfg.interaction,
                "audio_generation": False,
                "contents_model": (
                    "dynamic rigid beads"
                    if granular
                    else "implicit MPM, one-way measured rigid boundaries"
                ),
                "particle_capacity": MAX_CONTENT_PARTICLES,
                "particle_position_slice": [
                    PARTICLE_OFFSET,
                    PARTICLE_OFFSET + 3 * MAX_CONTENT_PARTICLES,
                ],
                "particle_velocity_slice": [
                    PARTICLE_OFFSET + 3 * MAX_CONTENT_PARTICLES,
                    STATE_DIM,
                ],
                "metric_fields": {name: 28 + i for i, name in enumerate(FIELDS)},
            },
        )

    def success_check(self, state):
        return Conditions(contents_conditions(self.cfg.interaction, state.task_values))
