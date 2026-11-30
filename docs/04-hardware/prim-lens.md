# 04 Hardware — the lens a prim-reading backend cannot be told about

## 11. The lens a prim cannot be told about, measured

A mount's lens reaches ``newton_warp`` as a **ray grid**: the tracer is handed one origin and one direction per pixel, so
any of the lens' eight projections renders natively (§4). A backend that reads the camera prim can only be told a lens
as a *statement on that prim* — a projection schema, or the attributes such a schema writes — and that is what this
section is about, because it is the route that does not work here. What the tier does instead is stated in §12:
``ovrtx`` draws a covering pinhole and resamples the frame, and ``isaac_rtx`` refuses a stated lens where the task config
is built. So the measurement below is what that refusal on the app-backed backend rests on: not that a prim cannot carry
a lens, but that **this machine's RTX paths cannot be given one**.

RTX's own way to be told is the ``OmniLensDistortion`` schema family — ``OmniLensDistortionOpenCvFisheyeAPI`` for the
equidistant fisheye (the OpenCV/Kannala-Brandt model :mod:`hardware.sensors.lens` already implements, its ``k1..k4`` on
the angle) and ``OmniLensDistortionOpenCvPinholeAPI`` for the pinhole with Brown-Conrady. Measured on the standalone
6.1.0 release ``ISAACSIM_PATH`` names here, through ``isaac_rtx``'s own pipeline on the play scene:

* **The schema is not in the application's experience.** ``Usd.Prim.ApplyAPI("OmniLensDistortionOpenCvFisheyeAPI")``
  raises ``Cannot find a valid schema``, and ``Usd.SchemaRegistry.GetSchemaKind`` answers ``Invalid`` for it and for the
  pinhole, LUT and Kannala-Brandt schemata alike.
* **Enabling the extension that ships it ends the run.** It *is* in the release's ``extscache``
  (``omni.usd.schema.omni_lens_distortion-1.0.0``), and enabling it loads ``omni.warp.core-1.16.0`` over this
  environment's ``warp``: the scene build then dies in CUDA-graph capture with
  ``ImportError: cannot import name 'APIC_RELOC_DATA_PTR' from 'warp._src.apic.types'``.
* **Writing the attributes without the schema does not draw a lens.** Each spelling was measured by a scene camera and
  three emissive markers 0, 60 and 90 degrees off its axis — a 200-degree equidistant lens puts those at 0, **144.00**
  and **216.00** px. The sub-namespaced ``omni:lensdistortion:opencvFisheye:*`` set makes the frame **lose its
  geometry**: the depth plane reads **0.0005 m** at every pixel and both off-axis markers leave the picture. The flat
  ``omni:lensdistortion:model`` token alone leaves the picture the **pinhole's** — no off-axis marker appears, and the
  depth plane's own range (0.8420-2.6142 m) is the pinhole's. The legacy ``cameraProjectionType`` token, which Isaac
  Lab's own ``FisheyeCameraCfg`` writes and which this release marks deprecated, *does* change the projection (the
  60-degree marker appears, at **161** px), but RTX logs ``Projection type 'fisheyePolynomial' is deprecated`` and two
  ``[Error] Constant fisheyePolynomial?`` lines, and its depth plane comes back inside a **2.6 cm** slab
  (0.4650-0.4910 m) rather than as distances.

So an ``isaac_rtx`` view is drawn through the prim's own pinhole — the mount's ``focal_length`` over its
``horizontal_aperture`` at its resolution, which ``camera_cfg`` authors onto ``CameraCfg.spawn`` — and a re-lensed mount
beside it is refused by name with that route (``docs/02-tasks`` §4). What the tracer keeps is the whole of the tier's
lens work: eight projections with their inverses, a calibration's radial or angular distortion, and the mask for the
pixels a lens has no ray for. ``ovrtx`` reads the same prim, and *it* no longer refuses: a lens it cannot be told is one
it draws through a covering pinhole and the frame is resampled into (§12). The app-backed backend cannot take that route
yet for a reason of its own — it fills a **depth plane** beside its colour, and resampling depth is a different
measurement (§10.3) — so the two RTX backends part company exactly here and ``RendererSpec.lens`` is what says so.
