# 04 Hardware — visible-depth point clouds

## 15. Depth, rays and point coordinates

The pinned Newton 1.6 Warp renderer binds its `depth_image` output directly to
the camera's `depth` field. This is **ray-hit distance in metres**, not optical
axis Z. Negative or zero misses, non-finite values and pixels outside the
declared lens domain are invalid. The optional positive finite range bound
rejects farther samples explicitly.

`hardware/sensors/pointcloud.py` uses the same calibrated ray grid as the
renderer. Perspective, distorted and fisheye lenses therefore use their own
projection; an orthographic ray retains its nonzero origin. Sampling is the
complete row-major pixel grid, with no random resampling or hidden mesh access.
`depth_kind="z"` is an explicit alternate input convention, never inferred.

Camera points use OpenGL axes: +X right, +Y up, -Z forward. World points use
the camera-to-world pose at acquisition, translation in metres followed by an
XY Z W quaternion. The returned boolean mask is authoritative; invalid points
are NaN so they cannot masquerade as a surface at the origin. Model
preprocessing must replace invalid values and retain their mask.

The geometry checks in `tests/hardware/test_pointcloud.py` use independently
specified plane and box intersections, invalid values, a translated/rotated
camera and a fisheye projection. They test arithmetic; rendered geometry is
a separate integration check. No full object mesh is a sensor observation.

Newton's [versioned sensor contract](https://newton-physics.github.io/newton/1.6.0/api/_generated/newton.sensors.SensorTiledCamera.html)
distinguishes ray distance from forward depth.

### 15.1 Acquisition and validity

`camera_sample.py` snapshots the rendered arrays and camera pose together.
Its times use simulation seconds: acquisition, first availability, decision.
Reusing a low-frequency frame retains the first two times and its original pose.
Reset invalidates the affected worlds' snapshots. Returned arrays are owned
copies, so a later render cannot alter an already captured recording row.

The depth model input is [ray distance in metres, valid]; point-cloud input is
[X, Y, Z in metres, valid]. Invalid geometry is zeroed only at this explicit
model boundary, with validity retained. RGB remains uint8 outside the MDP.

Metric observation/export is validated for Newton Warp ray-distance depth only.
Other backends are explicitly refused until their depth convention is calibrated.
