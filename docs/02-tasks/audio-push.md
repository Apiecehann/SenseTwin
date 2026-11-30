## 21. Released goal-directed pushing

`OSL-AudioPush-Warp-v0` refines catalogue entry 04 using the pushing family
(§15.1). A closed Franka hand pushes a 60 x 60 x 40 mm wooden block toward a
painted goal, then withdraws. The existing `push_scripted` controller uses
measured block position and robot joint actions (Module 06 §8).

The block has 1 mm chamfers and matched visible/collision geometry. Volume
integration at a nominal density of 650 kg/m3 sets its mass and inertia.
Wood001 maps supply appearance (Module 03 §9); density and friction 0.35 are
simulation assumptions, not calibrated acoustic properties. The goal is a
non-colliding outline. The factory lights and camera match refined placement
(§19), including its diagonal front view and 1280 x 720 image size.

Success requires centre error <= 8 mm, yaw error <= 8 degrees, upright score
over 0.996, bottom height within 2 mm of the table, speed below 10 mm/s and
angular speed below 0.1 rad/s. It also requires over 150 mm of measured planar
travel while supported and pushed, tool clearance over 180 mm, robot/block
normal load below 0.05 N and table/block normal load above 0.1 N. These
load limits use the peak over each control interval. These conditions must
hold for 0.5 s. Lifting the centre above 30 mm, nonfinite state
or leaving the tabletop invalidates the episode. Goal arrival alone cannot pass.

Named privileged fields record the rigid state, goal, loaded travel, loads,
clearance and acceptance evidence. An isolated solver hook (§18) sums solved
normal forces at each physics substep and retains the robot/block and
table/block peaks until the 30 Hz control sample. Loaded travel uses adjacent
supported samples whose intervals both contain robot and table contact; those
contacts need not be simultaneous. This is a control-resolution travel measure,
not an exact path integral restricted to simultaneous substep contacts.
The integration supports one environment. No sound or
elastic vibration is generated. Online and offline checks share the predicate.
`tests/tasks/test_audio_push.py` checks premature completion, missing evidence,
geometry, and the non-colliding goal; `tests/deps/test_audio_push_meter.py`
checks brief contacts and interval/reset clearing. Robot trials check contact-driven travel,
withdrawal, settling and reset of accumulated evidence.
