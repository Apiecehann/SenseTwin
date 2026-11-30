## 20. Released block collision

`OSL-AudioCollide-Warp-v0` refines catalogue entry 03. Its registered Python
configuration owns the factory, workpiece lights, OVRTX camera and contact
sensors. The `audio_collide` controller accelerates the striker through robot
contact, then withdraws before the two free bodies meet (Module 06 §8).
It never assigns object velocities or changes object poses after reset.
The scene camera matches the placement camera (§19), keeping entries 01–03
in the same diagonal front view for visual comparison.

The striker is a 60 x 60 x 40 mm chamfered aluminium block; the receiver is a
50 x 50 x 40 mm chamfered wooden block. Both have 1 mm chamfers and identical
visible/collision geometry. Volume integration determines mass and inertia
from nominal densities of 2700 and 650 kg/m3 respectively. These densities
and contact friction are simulation assumptions, not calibrated materials.
Existing Metal027 and Wood001 maps supply appearance (Module 03 §9).

A solver-substep meter reuses the isolated solved-contact buffer from tapping
(§18). It measures only the block/block pair, separately from robot contacts.
A valid first impact requires earlier robot/striker contact, at least 8 ms
without robot load on either block, closing speed over 0.1 m/s, receiver speed
below 0.02 m/s, and measured pair load over 0.05 N. A continuously pushed pair
cannot satisfy this event. Interval impulse, peak force and loaded time survive
until the next control sample; cumulative impulse and impact evidence persist.
This integration currently supports one environment.

Completion requires that event, receiver displacement over 70 mm, both bodies
below 10 mm/s and 0.1 rad/s, upright score over 0.996, bottom heights within
2 mm of the table, tool clearance over 100 mm from both blocks, and robot load
below 0.05 N. Conditions must hold for 0.5 s. Nonfinite states or bodies outside
the tabletop fail. Online and offline checks use the same recorded evidence.
`tests/tasks/test_audio_collide.py` checks geometry and failure cases;
`tests/deps/test_audio_collide_meter.py` checks contact timing and negative
controls. A robot trial verifies the push, free impact and final settling.

The named privileged fields include both 13-value rigid states, jaw loads,
substep contact aggregates and completion evidence. Metadata states units and
slices. The archive remains a 30 Hz state/action recording with substep
aggregates, not a contact-point waveform. No audio or elastic vibration is
generated.
