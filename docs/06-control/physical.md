## 8. Physical interaction references

The registered physical references use PoseServo and the robot action channels.
They consume privileged positions and measured milestones, with bounded motion phases.
They never write object poses or mechanism joint targets during a rollout.

The pushing reference reaches a measured upright pose behind the block before
descending; it advances only after measured descent clearance, using object
position feedback, then withdraws for released acceptance (docs/02-tasks §15).

The button reference stops advancing at measured 14 mm depression, waits for
the task's held milestone, then retracts. The spring target remains zero.
The peg reference reuses pickup and transport, aligns over the rim, advances at
9 mm/s, and releases after measured seating. All three references are position
servos, not calibrated force or impedance controllers.

The standalone thread reference shares the table's grasp and twist controller,
with opposite turn direction and upward axial bias for removal. Its environment
never enables seating constraints. A released retention milestone separates
insertion from reversal, so a continuously held shaft cannot pass the cycle.

The drawer reference approaches and grasps the handle, pulls at 30 mm/s until
the measured opening milestone, pushes back, releases and retracts. It changes
only robot actions; the cabinet's slider has no commanded position drive.

The audio interaction reference reuses the pick-place controller through lift
and transport, then drives the held specimen with PoseServo. Tap approaches and
withdraws repeatedly; place releases above the support; slide and scrape traverse
the support and lift clear. All phase goals are robot targets. Task acceptance
uses measured state, independently of the controller's phase clock (§17 of
docs/02-tasks).
Slide adjusts the vertical target from measured normal load. The
adjustment permits unloading above the nominal support plane, within the task's
contact tolerance, so raised surface geometry cannot pin the target below its
crest. This is bounded position feedback, not calibrated force control.
Scrape instead targets a small configured indentation below the ridge crests;
intermittent sampled ridge loads must not lift the tool clear of those crests.
Both use observed held-pose feedback to accommodate contact compliance. Their
vertical goals refer to the measured specimen, not a fixed hand/specimen offset
that can change when the compliant finger pads compress.

The `audio_collide` reference uses a short accelerating push and retreats
before impact. Its completion comes from measured free collision and settling
(docs/02-tasks §20), independently of the controller's phase schedule.

The audio motion reference releases spheres without commanding their orientation;
their spin is a measured outcome. Loaded rotation continues until measured
rotation passes the task threshold. Soft references apply robot joint actions to
a gripped tool or reacting material clip. Contents references tilt or translate
a real held vessel; their fluid coupling limitation is stated in tasks §17.7.
Liquid pouring and filling approach obliquely from the side, closing on the
cup wall. A task's `side_grasp_pitch_deg` tilts the approach downward (zero
retains a horizontal approach), keeping the wrist above the table. The palm
stays behind the pouring lip: the vessel tilts away from the hand toward the
receiver centre. Sloshing retains its top grasp.
Granular shaking uses faster strokes than liquid sloshing so the beads move
relative to the vessel. Both references return to the central pose and stop;
actual reversals, internal motion and retained contents determine acceptance.
Granular pouring continues to a downward-facing mouth and holds that pose while
grains clear the rim. It does not reverse a still-loaded vessel on a fixed clock;
the environment ends the trial only after measured transfer and vessel stopping.
Ramp release lowers to measured support contact, holds before opening, and
allows the jaws to open before withdrawing. This avoids launching the sphere
while the fingers are still closed.

The knife reference waits for measured hand arrival and alignment at the end of
approach/descent, and for a two-sided grip before lifting. Timing alone cannot
advance a missed grasp into a cutting stroke.
Each cutting stroke also waits for blade arrival and orientation above its plane.
It captures that plane before descending, so moving fruit cannot steer an
embedded blade laterally during the press.
