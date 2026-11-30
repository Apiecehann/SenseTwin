## 15. Physical interaction tasks

Physical tasks reuse the manipulation scene, eight robot action channels,
privileged state, sensors, recording and native-resolution presentation.
Scripted references may read object state; they are not learned policies.

## 15.1 Friction pushing

`OSL-PushBlock-Warp-v0` moves a 60 x 60 x 40 mm, 0.15 kg block
along the table by contact with a closed hand. The goal is a painted, non-colliding
region. Its centre is 0.20 m from the starting centre.
Success requires centre error <= 8 mm, yaw error <= 8 degrees, upright alignment,
table support, speed < 0.02 m/s, angular speed < 0.1 rad/s and released contact,
held for 0.5 s. Grasping/lifting above 60 mm invalidates the episode.
Friction and block mass are physical config parameters; scene colour is independent.
The free-slide regression checks the horizontal Coulomb stopping distance under
two baseline-mass friction values and a separate heavier-block case;
the loaded body mass is checked directly.
The reference uses feedback from measured block position and withdraws before
acceptance. It never writes an object pose except at reset.

## 15.2 Passive spring button

`OSL-SpringButton-Warp-v0` uses a fixed housing and a 1-DOF vertical plunger.
The spring rest position is constant: q=0 m, stiffness 180 N/m, damping 2 N s/m.
Only hand contact depresses the plunger; its target never changes.
A full cycle requires >= 12 mm depression held for 0.4 s, followed by withdrawal
and return within 2 mm, velocity < 0.01 m/s, held for 0.5 s.
The allowed travel is 20 mm; overshoot beyond 22 mm invalidates the episode.
Recorded state contains actual displacement, velocity, spring force and milestone,
not commanded arm height. Housing fixation is an explicit bench fixture.

## 15.3 Round peg insertion

The peg is 80 mm long and 10 mm in radius; the hollow socket's inner radius is
12.5 mm. Its floor is 10 mm above the table and its rim 50 mm above the table.
The socket uses a retained concave collision mesh, not a convex hull filling the hole.
Acceptance requires centre height 50 +/- 3 mm, radial error < 1.5 mm, axis error
< 3 degrees, a conservative cylinder-wall clearance check, released grip and
settled linear/angular velocities for 0.75 s. The finger-origin tool point must
withdraw at least 130 mm above the peg centre before acceptance. The full reference starts with
tabletop pickup; a pregrasp fixture, when used for diagnosis, is labelled separately.

## 15.4 Standalone thread cycle

The original IKEA nut/shaft and stud meshes are reused unchanged, on a supported dynamic
single-stud bench. No weld exists in this environment. The robot picks up the leg,
advances at least 7 rad and 1.5 mm after entry with axial advance within 0.5 mm
of the 2 mm/revolution lead, releases it for 1 s with open jaws and
per-jaw and palm contact below 0.2 N, regrips,
reverses to an accumulated turn below entry + 0.3 rad, and withdraws above
80 mm relative height.
This is an advance/retention/removal cycle, not a claim of calibrated tightening
torque or preload. Rotation is measured between the two bodies; recorded axial
motion is checked against the original 2 mm/revolution geometric lead.
The signed lead error measured at engagement is latched in the state so later
removal does not erase the evidence for the advance milestone.
The released-thread stability regression initializes a measured engaged pair
without a hand or weld load and compares the normal and halved solver substep.

## 15.5 Passive drawer cycle

The fixed cabinet carries a 0.35 kg drawer on a passive 120 mm prismatic guide,
with 4 N s/m damping and zero stiffness. The robot grasps a physical handle.
Opening >= 100 mm for 0.5 s is latched separately from closing within 3 mm.
Final acceptance additionally requires open jaws, released contact and joint
speed < 10 mm/s for 0.75 s. Overtravel beyond 123 mm invalidates the episode.
The guide is an explicit ideal prismatic constraint, not a model of rolling bearings.

## 15.6 Recorded state layout

All physical references record the policy robot state separately from privileged
mechanism truth. In the `privileged.scene_state` channel, a rigid-body state means
position (3), xyzw quaternion (4), linear velocity (3) and angular velocity (3).
Positions are relative to the environment origin; units are m, s and rad.

| Task | Ordered state fields |
| --- | --- |
| Push (18) | Block rigid state; goal position (3); largest finger load; invalid flag |
| Button (9) | Base position (3); joint displacement; speed; spring/damper force; largest finger load; pressed flag; invalid flag |
| Peg (18) | Peg rigid state; socket-relative displacement (3); projected wall extent; largest finger load |
| Thread (34) | Leg rigid state; tabletop rigid state; accumulated turn; entry height; entry turn; engaged height; entered, engaged and retained flags; signed engagement lead error |
| Drawer (8) | Base position (3); joint displacement; speed; largest finger load; opened flag; invalid flag |

Force values are N. The separate `diagnostics/force/jaw` channel preserves both
named fingers; its values include their complete contact resultants.
`diagnostics/force/hand` records the configured palm contact bodies separately.
The observation clock and reset validity follow the existing recording schema.
