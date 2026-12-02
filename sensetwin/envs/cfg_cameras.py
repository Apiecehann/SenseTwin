"""The observation group an observed camera's frames enter the MDP as.

:data:`CAMERA_GROUP` names the group and :class:`CameraObsCfg` is the group itself — one term, flat and view-major —
which :meth:`tasks.cfg_sensors.SensorsCfg.observation` builds from the cameras a run asked to observe. It is a file of
its own because it is the MDP's shape rather than a statement about a sensor.
"""

from __future__ import annotations

from sensetwin.sim.backends import ObservationGroupCfg as ObsGroup, ObservationTermCfg as ObsTerm, configclass
from sensetwin.envs.mdp.cameras import camera_frames
from sensetwin.envs.spec import CAMERA_GROUP as _CAMERA_GROUP

CAMERA_GROUP: str = _CAMERA_GROUP
"""Name of the observation group a camera's frames enter the MDP as [-]; see :data:`tasks.spec.CAMERA_GROUP`.

Re-exported rather than redefined: the name belongs to the spec's vocabulary and this module is where a config states
which group it wants built.
"""


@configclass
class CameraObsCfg(ObsGroup):
    """An observation group holding the observed views' frames, one term, flat and view-major.

    One term rather than one per view, and that is the warp-first manager's shape rather than a preference: a term's
    output is a ``(num_envs, out_dim)`` float32 row (``tasks.mdp.cameras`` says why that matters), so a group that
    concatenates its terms into exactly that is the one layout the fast path allocates — and it is also what a model
    wants, since its image tensor has a camera axis of its own. The order of that axis is
    :attr:`SensorsCfg.observe`'s order, which is the order the frames are written in.
    """

    frames = ObsTerm(func=camera_frames)
    """The one term: every observed view's newest frame, scaled into ``[0, 1]`` (see :mod:`tasks.mdp.cameras`).

    Its ``params`` — the view names and the frame's shape — are written by
    :meth:`SensorsCfg.observation`, which is the only thing that builds this group: a hand-written one would state a
    width the sensors need not have.
    """
