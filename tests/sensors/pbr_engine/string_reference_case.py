"""SI data for pinned, lossless strings initially at prestressed rest.

Strain = u_x + (y_x**2 + z_x**2)/2. Stored density relative to rest
is T*strain + EA*strain**2/2 + EI*(y_xx**2+z_xx**2)/2 plus kinetic.
Ends (-nut,0,0), (0,bridge,0) have zero bending moment. Pressure proxy
equals bridge velocity times 1 Pa s/m. Pair shares one bridge. Only
string one sees the unilateral spring acting on the footprint average.
"""

import numpy as np

L = 0.65
MU = 0.005
T = 80.
EA = 20000.
EI = 1e-4
M = 0.015
K = M * (2 * np.pi * 180)**2
PICK_K = 2000.
NORMAL = np.array([0.8, 0.6])
RATE = 48000
SAMPLES = 577
CASES = ("pluck", "tune", "pair")


def drives(case, t):
    """Return pick position and positive axial take-up in metres."""
    if case not in CASES:
        raise ValueError(case)
    phase = np.pi * np.minimum(t / 0.004, 1)
    pick = -0.0002 + 0.005 * np.sin(phase)**2
    nut = 0.0008 * np.sin(phase / 2)**2 * (case == "tune")
    return pick, nut


def footprint(x):
    offset = (x / L - 0.4) / 0.1
    return (1 + np.cos(np.pi * np.clip(offset, -1, 1))) / (0.2 * L)
