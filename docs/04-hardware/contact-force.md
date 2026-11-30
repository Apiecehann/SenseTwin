# 04 Hardware — policy force observations

## Policy-visible three-axis contact resultant

`sensors.force_observe: true` adds the `force` observation group. Its six
values are the world-frame X/Y/Z contact force on each of the two jaw bodies,
in the robot profile's declared finger-body order, measured in newtons at the control read.
They are Newton's `SensorContact.total_force`, copied by the pinned IsaacLab
sensor; the Newton 1.6 accumulation includes its tangential component.
The quantity is a per-body contact resultant, not a wrist F/T measurement.
It provides no moment or measurement-point claim. No unsupported torque is
filled with zero. There is no implicit bias, noise or filtering.
The group is recorded as named numeric observations and can be selected with
`--observation policy force`; training's existing normalizer records its
training-set statistics and restores them for inference. The default is off.

The separate `force.valid` bit is zero between a reset and the first new
physics step. During this interval vectors are zeroed explicitly as invalid,
so previous-episode contact buffers cannot appear as new measurements.

Force observation channels resolve the robot profile's two finger-body names against
the contact sensor's reported names. Extra bodies matched by an upstream path expression
are excluded; missing or duplicated required names raise an error. Channel order follows
the declared body order, never the sensor's incidental array order.

The controller's jaw magnitudes use the same two named bodies as the signed
observation. Linkage bodies matched by a sensor expression cannot veto a physical
two-pad grip; missing or duplicate required names are refused.

The two-channel magnitude observation also gathers these indices, including in
captured kernels, so extra matches cannot write beyond its declared two columns.
