"""Chunked float64 telemetry for one audio environment's episode."""

from __future__ import annotations

import numpy as np

_CHUNK_ROWS = 256
_CONTACT_NAMES = ("times", "force_n", "speed_m_s", "activity", "fill_fraction")


class ContactTrace:
    """Append contact samples and impulses without per-step array growth."""

    __slots__ = (
        "_poses",
        "_contact_chunks",
        "_contact_count",
        "_impulse_chunks",
        "_impulse_count",
    )

    def __init__(self) -> None:
        self._poses = []
        self._contact_chunks = []
        self._contact_count = 0
        self._impulse_chunks: list[np.ndarray] = []
        self._impulse_count = 0

    def __getitem__(self, key):
        if key == "mic_pose":
            return self._poses
        if not self._contact_count:
            return []
        return self.driver_arrays()[key].tolist()

    def export(self):
        values = self.driver_arrays()
        trace = {key: column.tolist() for key, column in values.items()}
        trace["mic_pose"] = self._poses
        return trace

    def append(
        self,
        time_s: float,
        force_n: float,
        speed_m_s: float,
        activity: float,
        fill_fraction: float,
        impulse_energy_j: float | None = None,
        pose=None,
    ) -> None:
        """Append one ordered contact sample and its optional impulse."""
        contact = _writable_chunk(
            self._contact_chunks, self._contact_count, len(_CONTACT_NAMES)
        )
        contact[self._contact_count % _CHUNK_ROWS] = (
            time_s, force_n, speed_m_s, activity, fill_fraction,
        )
        self._contact_count += 1
        if pose is not None:
            self._poses.append(pose.tolist())
        if impulse_energy_j is not None:
            impulse = _writable_chunk(
                self._impulse_chunks, self._impulse_count, 2
            )
            impulse[self._impulse_count % _CHUNK_ROWS] = (
                time_s, impulse_energy_j,
            )
            self._impulse_count += 1

    def driver_arrays(self) -> dict[str, np.ndarray]:
        """Export ordered float64 columns with the driver's empty defaults."""
        contact = _stack_chunks(
            self._contact_chunks, self._contact_count, len(_CONTACT_NAMES)
        )
        if self._contact_count == 0:
            contact = np.zeros((1, contact.shape[1]), dtype=np.float64)
        impulse = _stack_chunks(self._impulse_chunks, self._impulse_count, 2)
        values = {
            name: contact[:, column]
            for column, name in enumerate(_CONTACT_NAMES)
        }
        values["impulse_times"] = impulse[:, 0]
        values["impulse_energy_j"] = impulse[:, 1]
        return values


def _writable_chunk(
    chunks: list[np.ndarray], count: int, width: int
) -> np.ndarray:
    if count % _CHUNK_ROWS == 0:
        chunks.append(np.empty((_CHUNK_ROWS, width), dtype=np.float64))
    return chunks[-1]


def _stack_chunks(
    chunks: list[np.ndarray], count: int, width: int
) -> np.ndarray:
    if not chunks:
        return np.empty((0, width), dtype=np.float64)
    parts = []
    remaining = count
    for chunk in chunks:
        take = min(remaining, len(chunk))
        parts.append(chunk[:take])
        remaining -= take
    return np.concatenate(parts, axis=0)
