"""Posed vector maps use one common physical contact frame."""
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from sensetwin.sensors.audio.pbr_engine.core.contact_record import ContactRecord
from sensetwin.sensors.audio.pbr_engine.physics.graph import tangential_contact
from sensetwin.sensors.audio.pbr_engine.physics.graph import traction
from sensetwin.sensors.audio.pbr_engine.physics.graph.model import VectorPortMap
from sensetwin.sensors.audio.pbr_engine.physics.graph.spec import JunctionSpec
from sensetwin.sensors.audio.pbr_engine.physics.group.traction_routing import (
    route_traction_record,
)


def _posed_maps():
    frame = traction.channel_frame((0., 0., 1.), (1., 0., 0.))
    rotation = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    first = VectorPortMap(frame.copy(), frame)
    second = VectorPortMap(frame @ rotation.T, rotation @ frame)
    return frame, first, second


def test_relative_tangent_projects_both_posed_maps_into_first_frame():
    frame, first, second = _posed_maps()
    components = {
        "a": SimpleNamespace(vector_port_maps={"p": first}),
        "b": SimpleNamespace(vector_port_maps={"p": second}),
    }
    junction = JunctionSpec(
        "c", "contact", ("a.p", "b.p"), stiffness_n_m=1.0,
        damping_ns_m=1.0)
    relative = tangential_contact._relative_map(
        junction, components, {"a": 0, "b": 3}, 6)
    np.testing.assert_allclose(relative, [[0., 1.], [0., 0.], [1., 0.],
                                          [1., 0.], [0., 0.], [0., -1.]],
                               atol=1.0e-15)


def test_record_routing_does_not_cancel_second_member_pose():
    frame, _first, second = _posed_maps()
    compiled = {
        "GA": SimpleNamespace(
            port_vectors={"A.e.p": np.eye(3)},
            port_vector_frames={"A.e.p": frame}),
        "GB": SimpleNamespace(
            port_vectors={"B.e.p": np.eye(3)},
            port_vector_frames={"B.e.p": second.frame}),
    }
    record = ContactRecord(
        0.0, "A.e.p", "B.e.p", (0.0, 0.0, 1.0), impulse_ns=0.01,
        duration_s=0.01, peak_force_n=1.0)
    routed = route_traction_record(record, {"A": "GA", "B": "GB"}, compiled)
    np.testing.assert_allclose(routed[1].rows[0], frame, atol=1.0e-15)
    np.testing.assert_allclose(routed[1].modal_drive((1., 2., 3.)),
                               (2., 3., 1.), atol=1.0e-15)
