"""Independent friction tracks and continuous pair motion."""
from dataclasses import (
    replace,
)
import pytest
from sensetwin.sensors.audio.automatic_contact_acoustics import (
    continuous_friction_sources,
)
from sensetwin.sensors.audio.automatic_contact_acoustics_mapping import (
    map_summary_batch,
)
from sensetwin.sensors.audio.newton_contact import (
    GroupFrame,
)
from tests.sensors.audio.automatic_contact_fixtures import (
    DT, pose, policy, registry, sticky_scene,
)
from tests.sensors.audio.test_automatic_contact_apply import (
    member,
)
from tests.sensors.audio.test_automatic_contact_acoustics import (
    summary, capture, derive, four_members, four_poses,
)


def test_other_pair_impact_does_not_split_active_friction_segment():
    reg, scene = four_members()
    first = capture(0, summary())
    second = capture(
        1, summary(impulse=0.002, speed=0.0),
        summary(shapes=(2, 3), first=5, last=9, absent=5))
    four_poses(second)
    baseline = derive((first, capture(1, summary(impulse=0.002, speed=0.0))),
                      reg=reg, scene=scene)
    result = derive((first, second), reg=reg, scene=scene)
    sources = continuous_friction_sources(result.friction_sources)
    rows_a = tuple(row for row in result.friction_sources
                   if row.port_a == "A.face.p")
    assert rows_a == tuple(row for row in baseline.friction_sources
                           if row.port_a == "A.face.p")
    pair_a = tuple(source for source in sources if source.port_a == "A.face.p")
    assert len(pair_a) == 1
    assert pair_a[0].end_s == pytest.approx(2 * DT)
    assert any(source.port_a == "C.face.p" for source in sources)
def test_other_pair_macro_release_does_not_split_active_friction_segment():
    reg, scene = four_members()
    both = summary()
    other = summary(shapes=(2, 3))
    alone = tuple(capture(index, both) for index in range(4))
    captures = tuple(four_poses(capture(index, both, other))
                     if index < 2 else four_poses(alone[index])
                     for index in range(4))
    settings = policy(macro_separation_s=0.015)
    baseline = derive(alone, reg=reg, scene=scene, settings=settings)
    result = derive(captures, reg=reg, scene=scene, settings=settings)
    sources = continuous_friction_sources(result.friction_sources)
    rows_a = tuple(row for row in result.friction_sources
                   if row.port_a == "A.face.p")
    assert rows_a == tuple(row for row in baseline.friction_sources
                           if row.port_a == "A.face.p")
    pair_a = tuple(source for source in sources if source.port_a == "A.face.p")
    assert len(pair_a) == 1
    assert pair_a[0].end_s == pytest.approx(4 * DT)
    pair_c = tuple(source for source in sources if source.port_a == "C.face.p")
    assert pair_c[0].end_s == pytest.approx(0.035)
    assert pair_c[0].power_w[-1] == 0.0
def test_moving_member_pose_tracks_reach_core_and_absence_holds_last_pose():
    root = 2 ** -0.5
    first = capture(0, summary())
    first.event_body_poses = (
        pose(10, (1.0, 2.0, 3.0), (0.0, 0.0, root, root)),
        pose(11), pose(-1))
    last = capture(2, summary(impulse=0.002, speed=0.0))
    last.event_body_poses = (
        pose(10, (3.0, 4.0, 5.0), (0.0, 0.0, root, root)),
        pose(11), pose(-1))
    result = derive((first, capture(1), last),
                    settings=policy(group_frame=GroupFrame((10.0, 0.0, 0.0))))
    sources = continuous_friction_sources(result.friction_sources)
    assert len(sources) == 2
    first, last = sources
    assert first.member_pose_frame == "group"
    assert first.member_a_poses_xyzw[:, :3].ravel() == pytest.approx(
        [-9.0, 2.0, 3.0, -9.0, 2.0, 3.0])
    assert first.member_a_poses_xyzw[:, 3:].ravel() == pytest.approx(
        [0.0, 0.0, root, root] * 2)
    assert first.member_b_poses_xyzw[:, :3].ravel() == pytest.approx(
        [-10.0, 0.0, 0.0] * 2)
    assert last.member_a_poses_xyzw[0, :3] == pytest.approx((-7.0, 4.0, 5.0))
def test_sticky_port_change_does_not_restrike_but_recontact_remaps():
    moved = summary(speed=1.0, midpoint=(1.0, 0.0, 0.0))
    result = derive((capture(0, summary()), capture(1, moved), capture(2),
                     capture(3), capture(4, moved)), scene=sticky_scene())
    assert len(result.strikes) == 2
    assert [item.time_s for item in result.strikes] == pytest.approx(
        [0.0, 4 * DT])
    assert [item.contact.port_a for item in result.strikes] == [
        "A.face.p", "A.face.q"]
    rows = result.friction_sources
    assert {row.port_a for row in rows if row.start_s < 4 * DT} == {
        "A.face.p", "A.face.q"}
    assert len({row.segment_id for row in rows}) == 3
    assert len({row.source_id for row in rows}) == 1
@pytest.mark.parametrize("static", (False, True))
def test_impulse_only_impact_allows_one_static_member(static):
    scene = (replace(member("A"), is_static=static), member("B"))
    mapped = map_summary_batch(capture(0, summary()), scene, registry(),
                               policy()).rows[0]
    assert mapped.mass_a == pytest.approx(0.2)
    assert mapped.mass_b == pytest.approx(0.2)
    assert mapped.static_a is static
    result = derive((capture(0, summary(impulse=0.0, speed=0.0)),
                     capture(1, summary(impulse=0.02, speed=0.004))),
                    scene=scene)
    assert len(result.strikes) == 1
def test_prefix_truncation_preserves_all_prior_strikes_and_friction_rows():
    captures = (capture(0, summary()), capture(1, summary()), capture(2),
                capture(3, summary(impulse=0.001, speed=0.0)))
    full = derive(captures)
    prefix = derive(captures[:2])
    assert prefix.strikes == full.strikes[:len(prefix.strikes)]
    assert prefix.friction_sources == full.friction_sources[:len(
        prefix.friction_sources)]
