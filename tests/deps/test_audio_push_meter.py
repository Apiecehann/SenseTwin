"""Brief contacts survive control-rate sampling (tasks section 21)."""

from types import SimpleNamespace as N
import numpy as np
import pytest
import warp as wp
from deps.newton_audio_push import PushContactMeter


def meter():
    result = PushContactMeter.__new__(PushContactMeter)
    result.bind(N(device="cpu", body_label=["/env_0/PushBlock"],
        shape_label=["/env_0/PushBlock/mesh", "/env_0/Robot/finger", "/env_0/Table/mesh"]))
    return result


def contacts(robot, table):
    return N(rigid_contact_max=2, rigid_contact_count=wp.array([2],dtype=int,device="cpu"),
        rigid_contact_shape0=wp.array([0,0],dtype=int,device="cpu"),
        rigid_contact_shape1=wp.array([1,2],dtype=int,device="cpu"),
        rigid_contact_normal=wp.array([(0,0,1),(0,0,1)],dtype=wp.vec3,device="cpu"),
        force=wp.array([(0,0,robot,0,0,0),(0,0,table,0,0,0)],dtype=wp.spatial_vector,device="cpu"))


def test_brief_nonsimultaneous_contacts_are_retained_then_cleared():
    m = meter()
    m.after(contacts(2.0,0.0),0.001)
    m.after(contacts(0.0,0.9),0.001)
    m.after(contacts(0.0,0.0),0.001)
    np.testing.assert_allclose(m.read().numpy(),[2.0,0.9])
    np.testing.assert_array_equal(m.read().numpy(),[0,0])


def test_reset_cannot_carry_push_contact_into_the_next_trial():
    m = meter()
    m.after(contacts(3.0,1.0),0.001)
    m.reset()
    m.after(contacts(0.0,0.9),0.001)
    np.testing.assert_allclose(m.read().numpy(),[0,0.9])


def test_unsolved_forces_are_not_silently_reported_as_zero():
    with pytest.raises(RuntimeError,match="solved"):
        meter().after(N(force=None),0.001)
