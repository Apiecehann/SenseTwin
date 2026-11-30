# 04 Hardware — where a camera is

## 13. Where a camera is bolted, and where the shipped ones are

A **mount is a frame, a transform and a lens** (§4), and a **run states all three for every camera it carries**: per
entry, ``bind`` and ``frame``, then ``eye``, ``lookat`` and ``up``, as fields of the camera kind's entry in the task
config's sensor block (`docs/02-tasks` §13). It is stated where the lens is — a task sheet or the ``--camera-*`` flags —
and not in a role file, which states *roles* and has nowhere to put a position (`docs/02-tasks` §6a). **Every camera
states its whole mount and none is inherited**: the two this project ships are measurements, to the millimetre, and the
numbers below are where they live — as data in the shipped task sheet, not as constants in the tier.

- **``bind`` is the frame the camera is bolted to, and it is the whole of what "attached" means.** It is a prim path
  *within one environment* — ``Robot/panda_hand`` is the hand body, ``Table`` is the table — or ``world`` for a camera
  fixed in the world. The camera prim is spawned under it (`hardware.sensors.camera.camera_prim_path`), so the sim
  composes the two transforms and this framework keeps no pose of its own; a bind the scene does not carry is refused
  while the config is being built, naming the frames it does have (`tasks.kit.bind_entity`). A camera on a body
  therefore *follows* that body, which is the mechanism the wrist mount has always used and which a study can now point
  anywhere: the base, another arm, the table, an object.
- **``frame`` says whose axes the placement is in, and it is the difference between bolted and levelled.** ``relative``
  (the default) states ``eye``/``lookat``/``up`` in the bound frame's own axes, so the camera rolls with the body it is
  bolted to; ``absolute`` states them in the **world's**, so the camera rides that frame's position and keeps its own
  orientation — a levelled mount, which is what a camera on a moving arm wants when the horizon is the point. Beside
  ``bind: world`` the two are the same statement, because the world's axes are the world's.
- **A levelled camera is written where the frame is read.** Its local transform is not a constant — the bound frame's
  rotation enters it — so it cannot be an authored prim offset.
  `hardware.sensors.camera.install_level` leaves the mount and a reader of the frame's live position on the sensor, and
  `level_camera(sensor)` writes the camera's world pose immediately before `frame_buffer`/`frames_from_sensor` touch
  the sensor's data, which is the moment a frame takes its pose. The frame's position is read off the **physics**
  (`tasks.kit.frame_position`) rather than the stage, and the write goes through the camera's own world-space setter —
  the Newton backend keeps a camera as a *site local to its parent body* (`newton_site_frame_view`), so that call is
  what turns a world pose into the offset for every environment at once. Measured on a built scene, the pose a levelled
  wrist camera reports is the hand's own body position plus its world-axis ``eye``, within the tier's 1.0 mm pose
  tolerance (`tests/integration/test_camera_placement_scene.py`). A run that states no levelled camera pays one
  attribute lookup per frame and writes nothing.
- **A placement is stated in the frame it names, which is why there is one field and not two.** A camera bolted to a body
  states its numbers in that body's frame (or the world's, if levelled); one fixed in the world states them in the world,
  because that *is* the identity frame. A run that wants a camera in the world says ``bind: world`` — the *scene* camera
  does, and that is why its numbers are world coordinates.
- **``lookat`` is a point, not a direction**, and the difference is what makes it usable: a run states *what the
  camera is aimed at* — a workspace point, the object, the table centre — and the resolver computes
  ``forward = lookat - eye``. A stated direction would be the same statement in trigonometry, and it would have to be
  re-derived on every run that moved the eye and kept the aim.
- **``up`` is the image's up hint**, in the same frame, orthogonalised against the view direction exactly as the
  mount's own is. Every camera states it, because every field of a mount is the sheet's: the shipped ``wrist`` entry
  states the hand's own ``+x`` rather than a world up hint, which would be degenerate on an approach axis that stays
  within 5.3 deg of straight down (§13.1).
- **A placement is not a lens, and the two are separate statements**: a run may re-frame a camera without moving it
  (``fov_deg``), move one without re-framing it (``eye``), or do both. Both are per view, both live in the same entry,
  and both are part of the spec's camera half (`docs/11-recording` §2) because both change the picture.
- **A degenerate aim is refused, not guessed at.** A ``lookat`` equal to the ``eye`` is a camera with no direction; an
  ``up`` parallel to the view direction is a camera with no roll
  (:func:`~hardware.sensors.camera.camera_orientation`). Both raise with the two vectors named, because both would
  otherwise produce a frame from a direction nothing stated.
- **A near plane is a field of the mount, not a tier constant.** A camera's ``clipping_range`` is where its lens starts
  seeing, which is a fact about the body it sits inside rather than about the camera: the shipped ``wrist`` entry states
  ``(0.0574, 1000.0)`` m because that lens is inside the palm and 57.4 mm is where the shell's far side is (§13.1), while
  an entry that states none is given ``hardware.sensors.camera.CAMERA_CLIPPING_RANGE`` (5 mm), the tier's own. The far
  plane is the tier's for both. It is stated rather than inherited because a mount that has moved is a mount whose
  clearance nobody can derive: a camera that kept a measurement's near plane after being moved would be a camera looking
  at the inside of its own body.
- **A whole mount is refused when it is incomplete.** Every field of it is the run's to state, and what an entry leaves
  out is refused by name rather than defaulted: a camera that inherited a resolution or a frame from nowhere would be a
  camera two runs could disagree about without either of them stating it, and the disagreement would be in the pixels.
  The fields are the camera kind's own (`docs/02-tasks` §13), the *names* are the task sheet's, and what each name is
  *for* is the role file's (`docs/02-tasks` §6a).
- **The resolver builds a camera in one call** (:func:`hardware.sensors.camera.camera_mounts` →
  ``_mount_from_entry`` → ``_bound``/``_placed``), and the order cannot matter: a lens does not depend on a frame or a
  placement, a bind does not depend on the placement stated in it, and a placement does not depend on what carries it.
  The lens has a run-wide statement to override and a placement does not, deliberately: *one* point in a frame would be
  two different places for two cameras on two frames, so there is nothing run-wide to state.

### 13.1 The two mounts the shipped sheet states

Both are stated as a frame and three vectors in `examples/configs/move-cup.yml`, and that sheet is what a run gets: the
tier carries no camera of its own, so these are data a file states rather than constants a class declares. The
measurements that put them there — the frame shares, the approach-axis deviation, the palm's far side — are §4, and the
tier's own tests pin the numbers where the sheet states them.

| mount | bind | eye | aim | up |
|---|---|---|---|---|
| ``wrist`` | ``Robot/panda_hand`` | ``(0, 0, 0.0084)`` | along the hand's ``+z`` — 50 mm behind the finger midpoint at ``(0, 0, 0.0584)`` | the hand's ``+x`` |
| ``scene`` | ``world`` | ``(1.62, -1.34, 1.02)`` | ``(0.56, 0.0, 0.05)``, the workspace centre at the table top | world ``+z`` |

The scene mount is **1.9647 m** from the point it aims at, **1.7086 m** of that horizontally, and the view direction is
**29.585 deg** below the horizon — which is why a world up hint is usable there and not on the wrist, whose approach
axis stays within **5.3 deg** of straight down through the cycle. A wrist camera with a world up hint is a camera whose
image orientation comes from the renderer's degenerate-up fallback; that is what the hand's own ``+x`` is for.

A stated placement is stated **absolutely**, not as a delta from the mount the sheet states: ``eye`` replaces
``mount.position`` rather than being added to it, because two runs that each moved a camera by 10 mm from the shipped
mount would be two cameras whose difference is that mount — a number a config author has no reason to hold in their head.
A run that wants the shipped placement copies it, and a run that wants a camera somewhere else entirely says ``bind`` for
it: a sheet states one camera's whole mount, so an entry is a *place* rather than an override of one.
