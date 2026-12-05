# Math

Math owns small numerical primitives shared by sensors and robots.

Source ownership is `sensetwin/math/`. It depends on its numerical framework and nothing above it, so sensors, robots and tasks share the same primitives without dragging a layer with them. Rotation helpers preserve batch shape, dtype, device, and autograd behaviour.

Incoming values are batched tensors from sensor diagnostics and robot kinematics. Outgoing values are tensors with the same batch and device. `robots.kinematics` re-exports the former quaternion helper so existing imports remain valid.
