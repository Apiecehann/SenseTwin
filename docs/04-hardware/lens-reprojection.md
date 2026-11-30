# 04 Hardware — the lens a prim-reading backend draws by reprojection

## 12. A stated lens on a prim-reading backend, delivered by resampling

§11 is about the one thing neither RTX path can be *told*: a lens. Neither can be given a ray grid the way the Warp tracer
is, so the only thing either can be given is **pixels** — and a pixel, through a known lens, is a ray (§4). So ``ovrtx``
does not draw the mount's lens. It draws the pinhole its prim *can* state, and the frame is **resampled into the mount's
lens** where it is read. The operation is the one ``visualization.reproject`` already performs on a recorded frame; what
is new is that it is on the render path, so the MDP, a recording and a video all read one picture.

**The covering pinhole, and why the render is wider than the deliverable.** A resample can only move a picture between
two fields of view; it cannot invent the angles the source never sampled (``visualization.reproject``: "nothing is
stretched to cover it"). So the prim does not carry the mount's optics — for a fisheye those numbers are pixels per
radian and are not a pinhole at all — but the **widest-field pinhole that still contains the whole of the mount's
frame**. It is built from the frame's steepest *slopes* and not from its corner angle: a centred pinhole of focal length
``f`` sees a direction exactly when ``|x/z| <= (width/2)/f`` and ``|y/z| <= (height/2)/f``, so the shortest ``f``
satisfying both over the frame's corners is the answer, and it touches the frame on whichever axis binds first. Measured
at this tier's 480x270 grid: a 120-degree equidistant fisheye's slopes are **2.232966** and **1.254004**, its covering
pinhole bounds them at **2.251816** and **1.266647**, and not one of its 129,600 pixels is uncovered
(``tests/hardware/test_lens_covering.py``). **The covering pinhole of a centred ideal pinhole is that pinhole**, to the last bit —
320.000 px for the wrist mount — which is why an ``ovrtx`` run that names no lens is unaffected by this route.

**What it costs, and the width at which a pinhole stops being one.** A pinhole spends its pixels by ``tan`` and a wide
lens spends them by the angle, so the covering pinhole is ``sec^2`` of its half angle finer at its rim than at its
centre — **14.93** at the cap — and every one of those pixels is spent on the mount's rim. The delivered frame's centre
is therefore drawn from a region :func:`~hardware.sensors.lens.cover_magnification` times smaller in area than it fills:
**1.000** for a lens the prim states, **1.586** for a pinhole whose principal point is 60 px off the grid's middle,
**4.624** at 120 degrees across, **8.110** at the widest the cap admits. ``MAX_COVER_HALF_ANGLE_DEG`` is where that stops
being a picture, and past it the lens is refused **by name with both angles**. At this grid the cap admits an
**equidistant fisheye 130.7 degrees across** (its corner reaches 74.98 deg) and refuses 135 degrees (77.45), so the
tier's own ``--fov 180`` example is a refusal: a 180-degree fisheye reaches **103.26** deg at its corners and would need
a 206.52-degree pinhole.

**Which lenses need the route, and which do not.** A centred, ideal pinhole needs nothing — the prim states it exactly
and the frame is handed over untouched. Everything else does: another projection, a calibration's radial or angular
distortion (``k1 = -0.28`` costs a covering pinhole of **241.31** px where the lens' own is 320), or a principal point
off the grid's middle (**254.12** px). The test is :func:`~hardware.sensors.lens.needs_resample`, asked of the *lens*
rather than of the run, so a task that re-lenses one view of two resamples one camera and not the other.

**Where the resample happens, and why there.** At the read: :func:`hardware.sensors.camera.install_resample` leaves the
plan on the sensor where the scene is built, and :func:`~hardware.sensors.camera.frame_buffer` applies it beside the mask
it already applies to a frame the lens has no ray for — "the region is masked where a frame lives rather than where it is
copied", for the same reason. It is a device-side gather into a **scratch buffer of this tier's own**, which is the frame
that is delivered: the renderer's own frame is read and never written, so a frame read twice is the same picture twice,
and the frame the MDP reads through :func:`~hardware.sensors.camera.frame_rgb` *is* the frame a video writes through
:func:`~hardware.sensors.camera.frames_from_sensor`. The map is the recorded-frame path's own
(:func:`hardware.sensors.lens.pixel_map`, which ``visualization.reproject`` is now a wrapper around), computed once per
camera and held as two index planes: one implementation of each projection, and a resample that cannot disagree with a
re-projection of the same pair.

**The route measured on a frame.** ``tests/integration/test_renderer_backends.py`` reads **one** camera prim twice, out of
one render: once as the frame the prim drew — the covering pinhole of a 120-degree equidistant fisheye, which is a centred
ideal pinhole and is therefore handed over untouched (:func:`~hardware.sensors.camera.prim_frame`) — and once as the frame
the mount's lens is handed, which is that same render gathered through the fisheye. So the drawn frame is the source by
construction and reprojecting it into the fisheye has to give the delivered one. Measured on this box, one seed-7 step,
one environment:

| | mean | 95th | worst | pixels differing by >8 |
|---|---|---|---|---|
| delivered fisheye against the re-projection of the same render | **0.081** | 1.0 | 1 | **0** |
| delivered fisheye against the frame the prim drew | 3.013 | 19.0 | 135-137 | **7,772-7,776** |

Both rows are one render's pixels, and that is what makes the second a statement about the lens: this backend does not
draw the same scene twice — one scene built repeatedly in a single process comes back with some frames a few counts of
255 apart on a few hundred pixels, and the movement grows under load — so a source frame from a second build would carry
that movement into a comparison the gather then **magnifies** by the ratio of the two lenses, and a few hundred moved
source pixels become thousands. What is left of the claim itself is the single ``uint8`` step the device gather rounds
to.

**What this route does not do.** It is a **route and not a renderer**, and it is a field of the backend's own spec
(``RendererSpec.lens``, ``hardware.sensors.renderers``): ``ovrtx`` resamples, and ``isaac_rtx`` still refuses a stated
lens outright, because the app-backed backend fills a **depth plane** beside its colour and resampling a depth plane is a
measurement that has not been taken (§11, §10.3). An :data:`~hardware.sensors.lens.MODE_ORTHOGRAPHIC` lens is refused on
either side of the resample: its rays are parallel, so a pixel is not a direction and a direction is not a distance.
