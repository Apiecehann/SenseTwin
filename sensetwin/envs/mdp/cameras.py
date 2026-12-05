"""Camera frames as an observation: the sensors' own newest frame, in the MDP's buffer.

Module 04's camera half arriving in Module 02's observation surface. A camera is not a state vector — it is an image —
but the warp-first observation manager has one shape for a term: a pre-allocated ``(num_envs, out_dim)`` **float32**
row that a term writes into. So this term is the join between the two, and it is a *flat* one: the declared views'
frames, view-major, each pixel's three channels in the image's own order, scaled into ``[0, 1]``.

**Why this is a copy at all, and why the stage it runs in is not captured.** The renderer already has the frame; what
it does not have is the frame in the MDP's dtype, and the training path wants a number rather than a codec's bytes. The
conversion is one warp kernel per view — but the *read* that precedes it is what makes a camera render: Isaac Lab's
sensors are lazy, and ``sensor.data`` calls ``_update_outdated_buffers`` before returning anything. That read cannot
happen inside a captured stage: measured, it reached ``Camera._env_mask_has_any``, whose device-to-host read of the
outdated mask CUDA refuses during a capture (``operation would make the legacy stream depend on a capturing blocking
stream``), and the whole step failed. So this term is declared **not capturable** —
``@warp_capturable(False)`` — which is exactly what that mechanism is for ("terms that call non-capturable external
APIs"): the observation manager then runs its stages eagerly, the render happens where the sensor's own schedule says it
should, and the row a policy reads is the frame for *this* step rather than the one the last capture saw. A run without
an observed camera keeps every stage captured.

**The frame is read where it lives.** ``data.output["rgb"]`` is a strided zero-copy *view* of the RGBA buffer
(:func:`sensetwin.sensors.camera.frame_buffer` is the one place that knows where it is), and this term takes that
buffer's ``.warp`` — the same array object the renderer writes — so the kernel reads the sensor's own buffer with no
copy in between and no pointer that a later allocation could move. The buffer's layout is upstream's and its strides
travel with the array, so the kernel indexes pixels and not bytes.

**What it costs.** One float32 row per environment: ``views x height x width x 3 x 4`` bytes, which is **1.56 MB per
environment per view** — the observation is four times the size of the frame it holds, and that is the manager's dtype
rather than a choice made here. Measured on the shipped pair at two environments, over forty control steps: declaring
the cameras and reading them (what a recording does) costs **+3.04 ms per step** against not reading them at all, and
*observing* them on top of that costs **+0.13 ms per step** — the render is the expensive half, and the row, the kernel
and the uncaptured stage together are about a tenth of a millisecond. A run that does not observe a camera pays nothing
(:attr:`tasks.cfg.SensorsCfg.observe` is empty by default, and then this module is not in the loop at all).
"""

from __future__ import annotations

import warp as wp

from sensetwin.sim.backends import warp_capturable
from sensetwin.sensors.vision.camera import camera_entity_name, frame_buffer, pre_render_ovrtx_cameras

__all__ = ["FRAME_SCALE", "camera_frames"]

FRAME_SCALE: float = 1.0 / 255.0
"""What one renderer byte is worth in the observation [-].

The renderer's frames are 8-bit colour; the observation is a float row, and ``[0, 1]`` is the range a model's image
input is defined on (and the range the demonstration side converts a recorded ``uint8`` frame to). Dividing here rather
than in the model keeps the *two* paths that feed a model — a live environment and a dataset — producing the same
numbers from the same bytes, which is the property that makes an evaluation comparable to a training run.
"""


@wp.kernel
def _frame_kernel(
    rgb: wp.array(dtype=wp.uint8, ndim=4),
    slot: int,
    height: int,
    width: int,
    scale: float,
    out: wp.array(dtype=wp.float32, ndim=2),
):
    """Writes one view's frame into its slot of the flat row, scaled into ``[0, 1]``.

    One thread per (environment, row, column, channel): the image's own order, so the row's last axis is the pixel's
    channels and the pixels run in reading order. The destination index is computed rather than passed as a 4-D view of
    ``out`` because the manager hands the term a **strided slice** of the group's buffer when the group is one term
    wide, and a computed index is correct through any strides the buffer has.
    """
    env, row, column, channel = wp.tid()
    pixel = (row * width + column) * 3 + channel
    out[env, slot * height * width * 3 + pixel] = wp.float32(rgb[env, row, column, channel]) * scale


@warp_capturable(False)
def camera_frames(
    env,
    out,
    *,
    views: tuple[str, ...],
    height: int,
    width: int,
    out_dim: int,
    scale: float = FRAME_SCALE,
) -> None:
    """Writes the declared views' newest frames into one flat row of ``out``.

    The term the task's ``camera`` observation group is built from (:class:`tasks.cfg.CameraObsCfg`, which resolves the
    views and the shape from the camera config). It is called by the observation manager once per control step, *after*
    the physics and therefore after the sensors have rendered: the frame it reads is the one the renderer produced on
    the last physics step of the control step the observation belongs to.

    **Not decorated with** ``@generic_io_descriptor_warp``, deliberately. That decorator states a *static* ``out_dim``,
    and this term's width is a property of the cameras the task declared — three channels of every observed view's
    frame, at the resolution those mounts are sampled at. The manager's third route for a dimension, an ``out_dim`` in
    the term's ``params``, is what this uses; the parameter is also the width this function *checks* itself against, so
    a camera config that disagrees with the sensor it built says so at the first step rather than writing a
    half-filled row. What it *is* decorated with is ``@warp_capturable(False)``, and the module docstring is why: the
    read renders.

    Args:
        env: The environment, whose scene holds one camera sensor per view (:func:`sensetwin.sensors.camera.camera_entity_name`).
        out: The ``(num_envs, out_dim)`` float32 buffer the manager allocated for this term.
        views: View names to write, in axis order. Must be the views the task declared to be observed.
        height: Frame height of every observed view [px].
        width: Frame width of every observed view [px].
        out_dim: Total width of the row, i.e. ``len(views) * height * width * 3`` [-].
        scale: What one renderer byte is worth [-]; see :data:`FRAME_SCALE`.

    Raises:
        ValueError: If ``out_dim`` is not the width the declared views and resolution come to, or a view's buffer is
            not the shape the config states — both of which would write a row whose parts mean something other than
            what the observation surface says.
        RuntimeError: If a declared view's sensor has no colour output.
    """
    expected = len(views) * int(height) * int(width) * 3
    if int(out_dim) != expected:
        raise ValueError(
            f"the camera observation is {out_dim} channel(s) wide and the {len(views)} view(s) {list(views)} at "
            f"{width}x{height} come to {expected}; the group's width is derived from the camera config, so the two "
            f"disagreeing means one of them was written by hand"
        )
    if len(views) >= 2:
        pre_render_ovrtx_cameras(env, views)
    for slot, view in enumerate(views):
        sensor = env.scene[camera_entity_name(view)]
        buffer = frame_buffer(sensor).warp
        if tuple(buffer.shape) != (int(env.num_envs), int(height), int(width), 3):
            raise ValueError(
                f"camera {view!r} produced a frame of shape {tuple(buffer.shape)} and the observation surface says "
                f"{int(env.num_envs)}x{height}x{width}x3; the shape the group was built for is the mount's own"
            )
        wp.launch(
            kernel=_frame_kernel,
            dim=(int(env.num_envs), int(height), int(width), 3),
            inputs=[buffer, int(slot), int(height), int(width), float(scale), out],
            device=env.device,
        )
