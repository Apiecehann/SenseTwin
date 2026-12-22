"""Extract entry snapshots with the frozen reference interpreter and ABI."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tests.envs.graph_reference_grid import SR, block, inputs, ns


def capture(batch, state, points, reference, first, last):
    for i in range(first, last, 4800):
        stop = min(last, i + 4800)
        values, _ = block(batch, state, points[i:stop+1], 16)
        np.testing.assert_array_equal(values, reference[i:stop])
    bridge = state.bridge
    axis = bridge.node @ bridge.q - bridge.tip
    parts = (*ns._coordinates(bridge), bridge.loads[-1].state.radiated_j)
    return dict(
        index=int(last), normal=(axis / np.linalg.norm(axis)).tolist(),
        terminal=np.concatenate(parts, axis=None).tolist(),
    )


def main():
    grid = Path("fg-check-2814/grid/16")
    dll = grid / "build/Release/pbr_principled.dll"
    signal = np.load(grid / "signal.npy")
    d = np.flatnonzero(signal[:, 2:5].any(axis=1))
    starts = d[np.diff(d, prepend=-2) > 1]
    state, points, _ = inputs()
    snapshots = []
    with patch.multiple(ns, SR=16*SR, DT=1/(16*SR)):
        batch = ns._library(str(dll.resolve()))
        first = 0
        for last in starts:
            data = capture(batch, state, points, signal, first, last)
            snapshots.append(data)
            first = last
    print(json.dumps(snapshots, allow_nan=False))


if __name__ == "__main__":
    main()
