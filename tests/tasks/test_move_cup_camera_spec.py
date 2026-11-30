"""The camera half of the shipped task's spec: the views a run carries and what each entry states.

A camera is an *entry* in a task's ``sensors:`` block, and the spec has to say which views a run carries, that an
observed view is an observation group with a capability of its own, and which lens, backend and frame each recorded
camera was drawn through. Each of those makes a different dataset under ``spec_hash`` and none of them a different
world under ``geometry_hash``, except the entry's own existence. The task's identity, physics, observation surface and
the two hashes stay in `test_move_cup_spec.py`; the sheet both files read is `_move_cup_spec_scene.py`.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from _move_cup_spec_scene import SHEET, _entries


def test_the_camera_views_are_the_names_the_config_carries():
    """Wrist-only, scene-only and both are one list of sensor entries, and a recording draws exactly it.

    This is the *data-generation* setting: the same task and the same controller, three collections that differ in what
    the cameras see. The names are the entries' own — the tier carries no camera and no view registry, so there is
    nothing to look a name up in — and the order is the panel order, which is why the first entry is the leftmost panel.
    A camera the sheet does not state is one the config states whole; an entry that leaves a field of its mount out is
    refused by name, and two entries that name one camera are two cameras rather than one resolved twice.
    """
    from hardware.sensors.kinds import SensorCfg
    from tasks.cfg import SensorsCfg
    from tasks.move_cup.cfg import MoveCupCfg, MoveCupPlayCfg

    wrist, scene = _entries()

    # The tier carries no camera, so a bare task config declares none: the sheet is where the two are stated.
    assert MoveCupCfg().sensors.views == ()
    assert MoveCupPlayCfg().sensors.views == ()

    settings = {
        "wrist-only": (wrist,),
        "scene-only": (scene,),
        "both": (wrist, scene),
        "state-only": (),
    }
    for name, entries in settings.items():
        cfg = MoveCupPlayCfg(sensors=SensorsCfg(entries=entries))
        assert cfg.sensors.views == tuple(entry.name for entry in entries), f"{name} did not survive the config"
        assert tuple(mount.name for mount in cfg.sensors.resolved_mounts()) == tuple(
            entry.name for entry in entries
        ), f"{name} resolved to the wrong mounts"

    # The order is the caller's, so the panel on the left is the first entry.
    reordered = MoveCupCfg(sensors=SensorsCfg(entries=(scene, wrist)))
    assert tuple(mount.name for mount in reordered.sensors.resolved_mounts()) == ("scene", "wrist")

    # A camera the sheet does not state is a camera the config states whole: a name on its own is a camera with no optic
    # and no place, which is refused by name rather than defaulted.
    with pytest.raises(ValueError, match="states no"):
        MoveCupCfg(sensors=SensorsCfg(entries=(SensorCfg(name="head", kind="camera"),)))
    # ... and a camera stated twice is refused before anything is resolved from it.
    with pytest.raises(ValueError, match="stated twice"):
        MoveCupCfg(sensors=SensorsCfg(entries=(wrist, wrist)))


def test_a_task_may_carry_a_camera_of_its_own_beside_the_sheets_own():
    """The names are the config's: a camera the sheet does not state is one this config states the whole mount of.

    The point of the *list* is exactly this — a mapping's keys are the class's, while a list is a shape an entry is
    added to — and what the spec has to say about such a camera is the same three things it says about the sheet's own:
    the name is in `camera_views`, the whole mount in `camera_mounts`, and a collection drawn through it is a different
    dataset.
    """
    from hardware.sensors.kinds import SensorCfg
    from tasks.cfg import SensorsCfg
    from tasks.config_file import load_task_config
    from tasks.move_cup.cfg import MoveCupCfg
    from tasks.move_cup.task import MoveCupTask

    wrist, _ = _entries()
    tabletop = SensorCfg(
        name="tabletop",
        kind="camera",
        bind="Table",
        eye=(0.30, -0.40, 1.10),
        lookat=(0.50, 0.0, 0.05),
        up=(1.0, 0.0, 0.0),
        projection="perspective",
        fov_deg=60.0,
        width=320,
        height=180,
    )
    cfg = MoveCupCfg(sensors=SensorsCfg(entries=(tabletop, wrist)))
    assert cfg.sensors.views == ("tabletop", "wrist"), "the config's own panel order, its camera first"

    shipped_wrist = load_task_config(SHEET).sensors.resolved_mounts()[0]
    mounts = cfg.sensors.resolved_mounts()
    assert [mount.name for mount in mounts] == ["tabletop", "wrist"]
    assert mounts[0].bind == "Table" and mounts[1] == shipped_wrist, "one stated camera and one sheet mount"
    assert (mounts[0].width, mounts[0].height) == (320, 180)

    spec = MoveCupTask(cfg).spec
    assert spec.metadata["camera_views"] == ["tabletop", "wrist"]
    recorded = spec.metadata["camera_mounts"]["tabletop"]
    assert recorded["bind"] == "Table" and recorded["fov_deg"] == pytest.approx(60.0)
    assert recorded["width"] == 320 and recorded["height"] == 180
    assert spec.metadata["camera_mounts"]["wrist"]["bind"] == "Robot/panda_hand", (
        "the sheet's entry states its own frame, and the manifest carries it"
    )
    assert spec.spec_hash() != MoveCupTask(MoveCupCfg(sensors=SensorsCfg(entries=(wrist,)))).spec.spec_hash(), (
        "a third camera is another dataset"
    )
    assert spec.geometry_hash() == MoveCupTask(MoveCupCfg()).spec.geometry_hash(), (
        "and the same task: the camera half is what a drawing pass decides, not the world"
    )


def test_the_observed_views_become_an_observation_group_and_a_capability():
    """Observing a camera is a change to the *observation surface*, so the spec has to say three things about it.

    That it exists at all (a run that hands a model images is a different observation set, which is this study's
    independent variable); that it is **not state** — an image group's width is pixels, and a boot that cannot see
    colour has to refuse the task rather than fill it with zeros; and its axis order, because a model's camera axis is a
    position and swapping two views is a permutation no shape check can see. The role is the entry's own field: the
    shipped sheet states none, so its cameras are recorded and observed by nobody until a role says otherwise.
    """
    from tasks.cfg import SensorsCfg
    from tasks.move_cup.cfg import MoveCupCfg
    from tasks.move_cup.task import MoveCupTask
    from tasks.spec import CAMERA_GROUP, ObservationKind

    wrist, scene = _entries()
    quiet = MoveCupTask(MoveCupCfg(sensors=SensorsCfg(entries=(wrist, scene)))).spec
    assert [group.name for group in quiet.observations.groups] == ["policy", "privileged"]
    assert "camera.rgb" not in quiet.required_capabilities(), "a camera nobody observes needs no capability"

    # The axis is the order the observing entries are in, and not the sheet's: the scene's frames come first here.
    observed = MoveCupTask(
        MoveCupCfg(sensors=SensorsCfg(entries=(replace(scene, role="observe"), replace(wrist, role="observe"))))
    ).spec
    group = observed.observations.group(CAMERA_GROUP)
    assert group.kind is ObservationKind.RGB and group.dtype == "float32"
    assert group.terms == ("scene", "wrist"), "the group's axis is the order the observing entries are in"
    assert group.dim == 2 * 480 * 270 * 3, "three channels of each observed view's frame"
    assert group.requires == ("camera.rgb",)
    assert "camera.rgb" in observed.required_capabilities()
    assert observed.spec_hash() != quiet.spec_hash(), "the observation surface is the study's variable"

    # A subset is a subset: one view observed is one frame in the group, and its own hash.
    wrist_only = MoveCupTask(
        MoveCupCfg(sensors=SensorsCfg(entries=(replace(wrist, role="observe"), scene)))
    ).spec
    assert wrist_only.observations.group(CAMERA_GROUP).dim == 480 * 270 * 3
    assert wrist_only.spec_hash() not in {quiet.spec_hash(), observed.spec_hash()}


def test_observed_cameras_have_to_share_one_resolution():
    """One way to ask for a group the environment cannot fill, refused while the config is built.

    The group is one tensor and a model's image input stacks its cameras, so two observed cameras at two resolutions are
    two image sizes — a group nothing could read. **An observed camera the run does not carry is no longer a way to ask
    anything**: a role is a field of the entry that declares the camera, so an observing entry is one the run carries by
    construction, and two entries naming one camera are refused as two cameras before a group is ever derived.
    """
    from tasks.cfg import SensorsCfg
    from tasks.move_cup.cfg import MoveCupCfg

    wrist, scene = _entries()
    with pytest.raises(ValueError, match="different resolutions"):
        MoveCupCfg(
            sensors=SensorsCfg(
                entries=(
                    replace(wrist, role="observe"),
                    replace(scene, role="observe", width=240, height=135),
                )
            )
        )
    # ... and the same two views at *one* resolution are exactly what a per-entry width is for.
    same = MoveCupCfg(
        sensors=SensorsCfg(
            entries=(replace(wrist, role="observe"), replace(scene, role="observe", width=480, height=270))
        )
    )
    assert same.observations.camera.frames.params["out_dim"] == 2 * 480 * 270 * 3


def test_the_camera_views_are_recorded_in_the_spec_and_therefore_in_its_hash():
    """A dataset keyed off `spec_hash` must be able to tell a wrist-only collection from a wrist-and-scene one.

    The two runs are identical in every physics and MDP field and different in what they collected, which is exactly the
    case a hash that ignored the views would merge. So the views are in the manifest, and they move the hash. Nothing
    about a *recorded* camera reaches the observation surface: the camera group is the one the entries whose role is
    `observe` declare, and a sheet that states no role observes none.
    """
    from tasks.cfg import SensorsCfg
    from tasks.move_cup.cfg import MoveCupCfg
    from tasks.move_cup.task import MoveCupTask

    wrist, scene = _entries()
    both_cfg = MoveCupCfg(sensors=SensorsCfg(entries=(wrist, scene)))
    both = MoveCupTask(both_cfg).spec
    assert MoveCupTask(both_cfg).record_spec()["metadata"]["camera_views"] == ["wrist", "scene"]
    assert MoveCupTask(both_cfg).spec.spec_hash() == both.spec_hash()

    wrist_only = MoveCupTask(MoveCupCfg(sensors=SensorsCfg(entries=(wrist,)))).spec
    assert wrist_only.metadata["camera_views"] == ["wrist"]
    assert wrist_only.spec_hash() != both.spec_hash(), "two collections of different data share a spec hash"

    # And nothing about the views reaches the observation surface while nothing observes them: a *declared* camera is
    # data generation, and the group that would hold its frames is the one the entries' own roles declare.
    assert [group.name for group in wrist_only.observations.groups] == ["policy", "privileged"]
    assert all(str(group.kind) == "state" for group in wrist_only.observations.groups)
    assert set(wrist_only.required_capabilities()) == {"newton.mjwarp", "env.warp.manager"}


def test_the_lens_a_run_draws_through_is_recorded_in_the_spec_too():
    """The same argument as the views, one step further out: a fisheye collection is not a pinhole one.

    Same task, same views, same physics — different pixels. A hash that ignored the lens would let a dataset trained on
    a 200-degree fisheye be described as a pinhole collection, and the recording states the whole lens anyway; this is
    the half that a *hash* sees. The lens is stated entry by entry, because that is what a camera's lens is: one run can
    carry a 200-degree wrist fisheye beside an untouched scene camera, and the two entries are independent — while the
    block's run-wide `projection`/`fov_deg` reach exactly the entries that leave those fields unstated, which is what
    makes the two scopes one statement rather than two.
    """
    from tasks.cfg import SensorsCfg
    from tasks.move_cup.cfg import MoveCupCfg
    from tasks.move_cup.task import MoveCupTask

    wrist, scene = _entries()

    def config(**stated) -> MoveCupCfg:
        """Returns a task config carrying the sheet's pair, with the named entries replaced field by field."""
        entries = tuple(replace(entry, **stated.get(entry.name, {})) for entry in (wrist, scene))
        return MoveCupCfg(sensors=SensorsCfg(entries=entries))

    pinhole = MoveCupTask(config()).spec
    assert pinhole.metadata["camera_mounts"]["wrist"]["projection"] == "perspective", (
        "the entry states its own lens, and the manifest carries the lens the frames were drawn through"
    )
    assert pinhole.metadata["camera_mounts"]["scene"]["fov_deg"] == pytest.approx(58.109208)

    # The run-wide statement reaches an entry that leaves the field unstated, and the two routes resolve to one lens:
    # `stated_mount` folds the block's statement in, so the same lens is the same manifest and the same hash.
    undecided = tuple(replace(entry, projection=None, fov_deg=None) for entry in (wrist, scene))
    run_wide = MoveCupTask(
        MoveCupCfg(sensors=SensorsCfg(entries=undecided, projection="fisheye_equidistant", fov_deg=200.0))
    ).spec
    per_entry = MoveCupTask(
        MoveCupCfg(
            sensors=SensorsCfg(
                entries=tuple(
                    replace(entry, projection="fisheye_equidistant", fov_deg=200.0) for entry in (wrist, scene)
                )
            )
        )
    ).spec
    assert run_wide.metadata["camera_mounts"]["wrist"]["projection"] == "fisheye_equidistant"
    assert run_wide.metadata["camera_mounts"]["scene"]["fov_deg"] == pytest.approx(200.0)
    assert run_wide.spec_hash() == per_entry.spec_hash(), (
        "a lens stated run-wide and the same lens stated per entry are one statement, not two"
    )
    assert run_wide.spec_hash() != pinhole.spec_hash(), "a fisheye collection and a pinhole one share a spec hash"

    # A re-frame moves it as well: the same projection at a different angle is a different dataset.
    reframed = MoveCupTask(config(wrist={"fov_deg": 120.0}, scene={"fov_deg": 120.0})).spec
    assert reframed.spec_hash() not in {pinhole.spec_hash(), run_wide.spec_hash()}

    # One camera's lens, and only that camera's.
    wrist_only_wide = MoveCupTask(config(wrist={"projection": "fisheye_equidistant", "fov_deg": 200.0})).spec
    assert wrist_only_wide.metadata["camera_mounts"]["scene"]["projection"] == "perspective"
    assert wrist_only_wide.spec_hash() not in {pinhole.spec_hash(), run_wide.spec_hash()}

    # A calibration is a lens statement like any other, and a resolution is a different grid for the same frame.
    calibrated = MoveCupTask(config(wrist={"radial": (-0.28, 0.07, 0.0)})).spec
    assert calibrated.metadata["camera_mounts"]["wrist"]["radial"] == [-0.28, 0.07, 0.0]
    assert calibrated.spec_hash() not in {pinhole.spec_hash(), wrist_only_wide.spec_hash()}
    resized = MoveCupTask(config(scene={"width": 240, "height": 135})).spec
    assert resized.spec_hash() not in {pinhole.spec_hash(), calibrated.spec_hash()}


def test_the_backend_a_camera_renders_with_is_recorded_in_the_spec():
    """A backend is the first thing a camera's statement says, and the two routes to it are one statement.

    The same mounts drawn by two renderers are two pictures — one with a depth plane beside its colour and one without,
    shaded from different things (`docs/04-hardware` §10) — so a dataset keyed off this manifest has to be able to tell
    them apart, which is the argument the lens fields are in it for. ``SensorsCfg.renderer`` is **folded under** an entry
    that names none, the way the run-wide lens is, so the same backend stated run-wide and stated on every entry is one
    dataset rather than two. The RTX half builds that backend, so a machine that never installed its path skips this.
    """
    from hardware.sensors.renderers import RENDERER_NEWTON_WARP, RENDERER_OVRTX
    from tasks.cfg import SensorsCfg
    from tasks.move_cup.cfg import MoveCupCfg
    from tasks.move_cup.task import MoveCupTask

    wrist, scene = _entries()
    shipped = MoveCupTask(MoveCupCfg(sensors=SensorsCfg(entries=(wrist, scene)))).spec
    assert shipped.metadata["camera_mounts"]["wrist"]["renderer"] == RENDERER_NEWTON_WARP, (
        "the tier's own default is the effective statement of an entry that names no backend"
    )

    pytest.importorskip("isaaclab_ov")
    run_wide = MoveCupTask(
        MoveCupCfg(sensors=SensorsCfg(entries=(wrist, scene), renderer=RENDERER_OVRTX))
    ).spec
    per_entry = MoveCupTask(
        MoveCupCfg(
            sensors=SensorsCfg(
                entries=(
                    replace(wrist, renderer=RENDERER_OVRTX),
                    replace(scene, renderer=RENDERER_OVRTX),
                )
            )
        )
    ).spec
    assert run_wide.metadata["camera_mounts"]["scene"]["renderer"] == RENDERER_OVRTX
    assert run_wide.spec_hash() == per_entry.spec_hash(), (
        "a backend stated run-wide and the same backend stated per entry are one statement, not two"
    )
    assert run_wide.spec_hash() != shipped.spec_hash(), "the tracer's collection and the RTX one are two datasets"

    mixed = MoveCupTask(
        MoveCupCfg(sensors=SensorsCfg(entries=(wrist, replace(scene, renderer=RENDERER_OVRTX))))
    ).spec
    assert mixed.metadata["camera_mounts"]["scene"]["renderer"] == RENDERER_OVRTX
    assert mixed.metadata["camera_mounts"]["wrist"]["renderer"] == RENDERER_NEWTON_WARP, (
        "one camera's backend is that camera's own statement"
    )
    assert mixed.spec_hash() not in {shipped.spec_hash(), run_wide.spec_hash()}, (
        "a pair of backends is a third dataset, distinct from either camera's backend on both"
    )


def test_where_the_camera_stands_is_recorded_in_the_spec_and_is_not_geometry():
    """A moved camera is a different dataset and the same *task*, which is what the two hashes have to say.

    The placement is the last of the camera half's statements and the argument for it is the lens' own: same task, same
    views, same physics, different pixels. It is excluded from ``geometry_hash`` for the same reason the lens is — that
    hash is what a drawing pass has to reproduce, and the drawing decides where its cameras stand — so a study can vary
    the camera's position across a single collection, which is the axis this whole entry exists for. **An entry states
    its placement absolute**, so moving one view is one ``eye`` (and the ``lookat`` measured from it) and nothing else.
    """
    from tasks.cfg import SensorsCfg
    from tasks.move_cup.cfg import MoveCupCfg
    from tasks.move_cup.task import MoveCupTask

    wrist, scene = _entries()

    def placed(name: str, **placement) -> MoveCupCfg:
        """Returns a task config whose named entry states the placement given, and its sibling unchanged."""
        entries = tuple(replace(entry, **placement) if entry.name == name else entry for entry in (wrist, scene))
        return MoveCupCfg(sensors=SensorsCfg(entries=entries))

    shipped = MoveCupTask(MoveCupCfg(sensors=SensorsCfg(entries=(wrist, scene)))).spec
    moved = MoveCupTask(placed("scene", eye=(1.20, -1.10, 0.95), lookat=(0.56, 0.0, 0.05))).spec

    assert shipped.metadata["camera_mounts"]["scene"]["eye"] == [1.62, -1.34, 1.02], (
        "the sheet's own placement, which the entry states whole"
    )
    assert moved.metadata["camera_mounts"]["scene"]["eye"] == [1.20, -1.10, 0.95]
    assert moved.metadata["camera_mounts"]["scene"]["lookat"] == [0.56, 0.0, 0.05]
    assert moved.metadata["camera_mounts"]["wrist"]["eye"] == [0.0, 0.0, 0.0084], "and the other view is untouched"
    assert moved.metadata["camera_mounts"]["wrist"]["lookat"] == [0.0, 0.0, 0.1084]

    assert moved.spec_hash() != shipped.spec_hash(), "a collection drawn from another place is another dataset"
    assert moved.geometry_hash() == shipped.geometry_hash(), "and it is the same task, which is what a replay checks"

    # A placement is not a resolution: a run that moved a camera and one that re-rolled it move the hash the same way.
    assert MoveCupTask(placed("scene", up=(1.0, 0.0, 0.0))).spec.spec_hash() not in {
        shipped.spec_hash(),
        moved.spec_hash(),
    }


def test_what_carries_a_camera_is_recorded_in_the_spec_and_is_not_geometry():
    """The frame a camera is bolted to is a statement about the camera, exactly as where it stands in that frame is.

    Two runs can state the same ``eye``/``lookat``/``up`` and be two different cameras: one rides the hand, one is
    fixed in the world, and the numbers only mean something once the frame is known. So a manifest that recorded the
    numbers and not the frame would call them the same dataset — which is the failure a hash exists to make impossible.
    """
    from tasks.cfg import SensorsCfg
    from tasks.move_cup.cfg import MoveCupCfg
    from tasks.move_cup.task import MoveCupTask

    wrist, scene = _entries()

    def bound(**statement) -> MoveCupCfg:
        """Returns a task config whose wrist entry is carried by whatever the statement names."""
        return MoveCupCfg(sensors=SensorsCfg(entries=(replace(wrist, **statement), scene)))

    shipped = MoveCupTask(MoveCupCfg(sensors=SensorsCfg(entries=(wrist, scene)))).spec
    # Two runs whose wrist camera is stated the same way in every field but the frame: the same numbers, one riding the
    # hand and one bolted to the table. The only difference between the two configs is `bind`.
    on_the_hand = MoveCupTask(bound(bind="Robot/panda_hand")).spec
    on_the_table = MoveCupTask(bound(bind="Table")).spec

    assert shipped.metadata["camera_mounts"]["wrist"]["bind"] == "Robot/panda_hand", (
        "the entry states the frame it is bolted to, and the manifest carries it"
    )
    assert on_the_hand.metadata["camera_mounts"]["wrist"]["bind"] == "Robot/panda_hand"
    assert on_the_table.metadata["camera_mounts"]["wrist"]["bind"] == "Table"
    assert on_the_table.spec_hash() != on_the_hand.spec_hash(), "the same numbers on another frame are another camera"
    assert on_the_table.geometry_hash() == on_the_hand.geometry_hash(), (
        "and it is still the same task: the world simulation is what a replay checks"
    )
