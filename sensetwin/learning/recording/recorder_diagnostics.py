"""Writing an analysis' own channels at a step.

``DiagnosticsMixin`` holds :meth:`~recording.recorder.RunRecorder.log_diagnostics`: the one call whose values come from
outside the environment's row, written at the step the recorder's own counter is at. It is separate because it is the
one place a channel is addressed by an analysis' path rather than by a step snapshot.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from sensetwin.learning.recording.schema import ROLE_DIAGNOSTIC, RecordingError


class DiagnosticsMixin:
    def log_diagnostics(self, values: Mapping[str, Any]) -> int:
        """Writes an analysis' own channels, at the step most recently logged.

        Every declared diagnostic is written, at the same step as the row, so an analysis' force curve or plan lines up
        with the states, the actions and the frames around it by construction rather than by two counters agreeing.
        Declared channels are logged by the recorder's own step counter; this is the one call whose *values* come from
        outside the environment's row.

        Args:
            values: Diagnostic entity path to its values. A diagnostic of every environment is
                ``(environments, width)`` or anything holding that many numbers; one of the recorded environment only
                is ``width`` numbers. A declared diagnostic that is missing is refused, and so is a path that was never
                declared.

        Returns:
            The step the values were written at [-].

        Raises:
            RecordingError: If no row has been logged, a declared diagnostic is missing, an undeclared path is given,
                or a value does not hold the number of numbers its channel declares.
        """
        self._check_open()
        if self._index == 0:
            raise RecordingError("no row has been logged, so there is no step for a diagnostic to belong to")
        declared = {channel.path: channel for channel in self.schema.channels if channel.role == ROLE_DIAGNOSTIC}
        if not declared:
            raise RecordingError(
                f"this recording declares no diagnostic channel; it was opened with {[c.path for c in self.schema.channels]}"
            )
        missing = sorted(set(declared) - set(values))
        if missing:
            raise RecordingError(
                f"diagnostic channel(s) {missing} were declared and not written; a channel short of a step cannot be "
                f"aligned with the states beside it"
            )
        unknown = sorted(set(values) - set(declared))
        if unknown:
            raise RecordingError(
                f"{unknown} were written and not declared; a recording says what it holds before it holds it, so an "
                f"analysis adds a channel through the schema"
            )
        step = self._index - 1
        self._set_time(step)
        for path, channel in declared.items():
            numbers = np.asarray(values[path], dtype=np.float64).reshape(-1)
            expected = channel.width * (self.schema.num_envs if channel.per_environment else 1)
            if numbers.size != expected:
                raise RecordingError(
                    f"diagnostic {path} holds {numbers.size} value(s) where its channel declares {channel.width} for "
                    f"{'each of ' + str(self.schema.num_envs) + ' environment(s)' if channel.per_environment else 'the recorded environment'}"
                    f", which is {expected}"
                )
            self._stream.log(path, self._rr.Scalars(numbers))
        return step
