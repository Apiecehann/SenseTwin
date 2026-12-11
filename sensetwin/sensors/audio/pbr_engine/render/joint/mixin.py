"""Joint rendering: lubricated contacts, seals and mechanism families."""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Any

from ...core.observation import CausalSceneObservation
from ...core.flow import StageFinished
from .render import _stage_joint_setup, _stage_joint_beams, _stage_joint_modes
from .mechanisms import _stage_joint_families, _stage_joint_finalize
from .parts import JointPartsMixin
from ..kernels.modes import listener_anchor


@dataclass
class JointRenderState:
    """Joint submode, beam and mechanism fields for one joint render."""

    obs: Any


class JointMixin(JointPartsMixin):
    def _render_joint_lugre_and_seal(
        self, obs: CausalSceneObservation
    ) -> tuple[np.ndarray, dict[str, Any]]:
        listener_anchor(obs, "specimen", "support", "receiver", "item")
        state = JointRenderState(obs=obs)
        try:
            _stage_joint_setup(self, state)
            _stage_joint_beams(self, state)
            _stage_joint_modes(self, state)
            _stage_joint_families(self, state)
            _stage_joint_finalize(self, state)
        except StageFinished as done:
            return done.result
