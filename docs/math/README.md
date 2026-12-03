# Math

Math owns small numerical primitives shared by sensors and robots.

Source ownership is `sensetwin/math/`. The package may depend on numerical frameworks such as Torch, but it must not import higher SenseTwin modules. Rotation helpers preserve batch shape, dtype, device, and autograd behaviour.

Incoming values are batched tensors from sensor diagnostics and robot kinematics. Outgoing values are tensors with the same batch and device. `robots.kinematics` re-exports the former quaternion helper so existing imports remain valid.
