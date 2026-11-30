# 52.10 Charger socket frame and contact recovery

Charger layouts specify the support origin in metres and its rotation about world Z in degrees.
The scorer and insertion expert express plug orientation and the two pin envelopes in the measured socket frame.
A zero rotation recovers the fixed-layout geometry. The seated centre is 59.5 mm above the support origin.

The recovery expert first unloads the socket while holding the plug, then corrects translation and yaw in free space.
The collector keeps the original video and applied actions. A per-action mask identifies expert targets,
including the first recovery command. Actions that induce an artificial collision and actions produced
by the policy before expert takeover are excluded from behavioural cloning.

The funnel expert samples its entry translation and yaw in the socket frame. Its
upward unloading reference and downward insertion reference are issued on separate
ticks. The descent closes the horizontal and yaw offsets with a power of 1.8 and
checks pin clearance before crossing the panel. The collector records the issued
object-height reference beside the measured plug height, force and gripper command.
