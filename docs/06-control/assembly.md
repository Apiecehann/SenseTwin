## 7. Assembly pose control

`PoseServo` translates a tool pose and jaw half-width into arm and gripper
actions. It uses the selected robot's Jacobian and joint limits, with gravity
compensation through the position actuators. It never writes object state.
`bulb_scripted` picks up the bulb, performs clockwise turns with downward
pressure, and opens the jaws to unwind and regrip. It releases and retreats once
the measured bulb depth and accumulated rotation reach the task thresholds.
The task separately judges alignment, release and settling (Module 02 §14).

The top approach clears the declared grasp height by at least 50 mm, including
tall table legs. Lid pushing first lifts above the open lid, then moves behind it with
a vertical-down hand posture. Recordings retain all articulation joints (Module 11 §9).

During a threaded turn the controller reads the held object's orientation and
corrects its tilt through the arm, while tracking the clockwise yaw target.
For the bulb, each closed-hand turn captures one grasp transform and holds it
through the turn, preventing accumulated hand drift from changing the target.
Open-hand unwinding remains separate; no object state or wrench is written.

Thread controllers open for a regrip before the wrist reaches its joint limit.
They hold the measured tool pose while the jaws open. Bulb opening ramps at 0.5 mm per control step and waits for the open endpoint before retreat. Bulb regrips lift the open
hand clear before unwinding, then recenter and align with the current bulb axis at the measured hover height before descending and closing.
At initial table-leg placement, the closed hand first reaches the measured entry
height and settles. It holds that world height during lateral alignment, so a
shaft offset from the stud does not strike its tip or follow accumulated vertical
sag. Later regrips retain their current thread depth.
Before each table-leg turn, the closed hand aligns the shaft with its stud while
holding its current yaw. Rotation begins only after measured alignment and angular
settling persist; a regrip's elapsed time does not establish thread alignment.
For table legs, open-hand motion and regripping follow the shaft's actual axis
so a tilted shaft does not meet jaws aimed at an obsolete vertical centreline. Robotiq egg grasps enter the slow close before their measured clearance vanishes and reach the close endpoint before lift. It clears the carton with open jaws and the release orientation before approaching the lid; measured clearance gates the traverse. Its lid push turns the hand 90 degrees so both pads meet the face, with a 12 mm normal offset; Panda retains its 38 mm offset.
A slicing stroke aligns with the complete live cut-plane normal, including tilt; its
lowest edge stays above the board. A cut captures the knife pose for a vertical retreat;
the next plane waits for 75 mm of measured clearance. Cuts alternate ends inward, preserving the broad middle support.
Regripping slows from 0.5 to 0.05 mm per control step before reaching the
measured object surface, matching the established grasp controller's press rate.
Slicing corrects the measured knife pose through the current grasp transform,
rather than assuming that the handle never moves inside the closed jaws.

For IKEA regrips, the original 260-tick maximum remains a timeout. Once the slow
jaw ramp reaches its closed command and both measured jaw loads exceed 2 N for
10 consecutive control ticks, the controller begins the next alignment phase.
Free-space closing uses 1 mm per control tick, followed by the original
0.05 mm per-tick contact ramp. Servo joint limits, physics settings and task
success gates remain unchanged. This removes measured idle holding
after grip establishment; it does not claim to meet the 180 s assembly target.


Robotiq table turns command a 1 rad/s yaw ramp at 30 Hz; Panda retains its
0.7875 rad/s seating trajectory. Both remain bounded by
the pose servo's joint increment, position limits and measured wrist-limit gate.
The initial entry-clearance and alignment gates remain in force.

Bulb thread/socket pairs use point contacts on the retained concave meshes,
matching the rigid-thread treatment used by IKEA. Other bulb surfaces retain
the hydroelastic grasp model; thread stiffness, damping, friction and solver
limits remain explicit task configuration.
The repeated return fixture in `tests/integration/test_workbench_bulb_return.py`
checks displacement, tilt, closing and measured jaw load.

The table reference unwinds the unloaded wrist over 80 control ticks (2.67 s),
and may end this phase early only after measured orientation error falls below
0.025 rad and angular speed below 0.1 rad/s. The original 160-tick phase budget
remains the upper bound. Regrip closes free space at 1 mm/tick, then keeps the original
0.05 mm/tick contact ramp; its force/settling gate is unchanged.
Forward threading speed, mesh friction, seating depth and weld activation gates
are unchanged. Playback time never serves as a runtime improvement measurement.
