## 16. Online pouring and generated sound

`tasks/pour_audio/` owns a small Newton implicit-MPM environment for validating
the liquid-state-to-audio path before robot manipulation. A prescribed cup angle
(radians about world Y) moves a kinematic, open-top container around its lip.
Water-like MPM particles move under gravity and collide with the source cup and
a stationary receiver. No particle position is prescribed after initialization.
This entry point uses Newton directly; it is not an IsaacLab task ID or a trained
robot policy. `tools/pour_audio.py` exercises it from the platform environment.

`step(angle_rad)` returns named particle positions/velocities in m and m/s,
cup pose, received volume in mL, and a float32 mono `audio` block. Its timestamp
is the block's start sample divided by the configured sample rate. A measured
arrival becomes an excitation at the next block boundary: future state cannot
affect earlier samples. Each reset rebuilds the scene and the acoustic state.

The receiver has a shallow initial water layer. A source particle entering its
estimated free surface downward excites the sub-grid bubble bank in
`hardware/sensors/audio_pouring.py` (`docs/04-hardware §17`). The surface height
is estimated from received volume and container area. Particle mass, position,
velocity, gravity and container geometry come from simulation; the entrainment
rule and unresolved bubble radii are acoustic approximations, not a resolved
two-phase air/water simulation. Particles may excite once on first arrival.
The gain follows incident kinetic energy with a fixed, uncalibrated multiplier.
There is no prerecorded sound and no waveform peak normalization in observations.

The current coarse discretization is a causality test, not a validated water
volume/free-surface model. Particle count is conserved, but particle clustering
and occupied-volume drift can occur. Reported mL are incident particle mass
divided by density; they are not a measurement of the visible fluid surface.

The tool records raw audio, actions, particles and arrivals, a listening WAV,
plots, timings and finite-state/causality checks. Upright, pour and tilt-back
controls use the same seed and initial fluid. Compare measured particle transfer
and audio onset; a stop command need not immediately silence water still falling.
The pinned FluidSound trajectory solver remains a separate offline reference in
`tools/audio_validate.py`; its coupling model is not implemented by the online bank.
Nonempty runs also export `approximate_bubbles.txt` for that solver: positions
stay at birth and lifetime is capped at 0.12 s. Those approximated events let the
offline backend consume online simulation output without claiming bubble tracking.
