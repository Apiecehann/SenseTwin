"""Select a fixed modal basis size before measured contact assembly."""

from copy import copy
from dataclasses import replace

from .renderer import PBRPhysicalRenderer


class LimitedContactRenderer(PBRPhysicalRenderer):
    """Solve pressure and energy on the same reduced component basis."""

    def __init__(self, library, path, *, mode_limit):
        if type(mode_limit) is not int or mode_limit < 1:
            raise ValueError("mode_limit must be a positive integer")
        super().__init__(library, path)
        self._mode_limit = mode_limit

    def render_stream_window(self, obs):
        # Preserve the session's dynamic core bounds on the private copy.
        scene = copy(obs)
        scene.group_objects = self._members(obs.group_objects)
        scene.group_object_frames = tuple(
            replace(frame, objects=self._members(frame.objects))
            for frame in obs.group_object_frames)
        return super().render_stream_window(scene)

    def _members(self, members):
        return tuple(self._member(member) for member in members)

    def _member(self, member):
        elements = tuple(
            replace(item, max_modes=min(item.max_modes, self._mode_limit))
            for item in member.spec.elements)
        return replace(member, spec=replace(member.spec, elements=elements))
