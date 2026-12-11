"""Sample rate, air properties, gravity and the RT60 amplitude ratio."""
from __future__ import annotations

import math

SR = 48000
C_AIR = 343.0
RHO_AIR = 1.204
AIR_IMPEDANCE = RHO_AIR * C_AIR
PI = math.pi
AUDIO_BAND_HZ = 20_000.0
RECEIVER_DISTANCE_M = 1.0
STANDARD_GRAVITY = 9.81
RT60_AMPLITUDE_RATIO = 1000.0
LOG_RT60_AMPLITUDE_RATIO = math.log(RT60_AMPLITUDE_RATIO)
