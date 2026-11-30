"""Actual Newton contact generation for the platform's acoustic demo mesh."""
from pathlib import Path

from deps import ModelBuilder, Mesh, Contacts, SensorContact, SolverMuJoCo
import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp


def drop(source, clearance, *, device="cuda:0", on_step=None):
    """Run a drop; the optional observer receives (end_time_s, new_contact_or_None).

    The observer runs synchronously on every physics step. It can publish causal
    audio blocks before the next physics step, without reading a future trace.
    """
    vertices, faces = [], []
    for line in (Path(source) / 'demo/model.obj').read_text().splitlines():
        if line.startswith('v '):
            vertices.append(list(map(float, line.split()[1:4])))
        elif line.startswith('f '):
            indices = [int(v.split('/')[0])-1 for v in line.split()[1:]]
            faces.extend([indices[0], indices[i], indices[i+1]] for i in range(1, len(indices)-1))
    vertices = np.asarray(vertices, dtype=np.float32)
    builder = ModelBuilder()
    builder.default_shape_cfg.density = 1000.
    builder.add_ground_plane()
    body = builder.add_body(xform=wp.transform((0., 0., clearance-float(vertices[:,2].min())), wp.quat_identity()), label='audio_object')
    builder.add_shape_mesh(body, mesh=Mesh(vertices, np.asarray(faces, dtype=np.int32).ravel(), maxhullvert=128))
    model = builder.finalize(device=device)
    solver = SolverMuJoCo(model, njmax=2000)
    sensor = SensorContact(model, sensing_bodies=['audio_object'])
    contacts = Contacts(solver.get_max_contact_count(), 0, device=model.device,
                              requested_attributes=model.get_requested_contact_attributes())
    state, output, control = model.state(), model.state(), model.control()
    event, trace = None, []
    dt = .001
    for step in range(1000):
        before_velocity = state.body_qd.numpy()[body, :3]
        solver.step(state, output, control, None, dt)
        solver.update_contacts(contacts, output)
        sensor.update(output, contacts)
        state, output = output, state
        force = sensor.total_force.numpy()[0]
        pose = state.body_q.numpy()[body]
        time_s = (step+1)*dt
        trace.append([time_s, float(pose[2]), float(before_velocity[2]), float(np.linalg.norm(force))])
        new_contact = None
        if event is None and np.linalg.norm(force) > .01:
            rotation = Rotation.from_quat(pose[3:]).as_matrix()
            world = vertices @ rotation.T + pose[:3]
            index = int(np.argmin(world[:, 2]))
            contact_point = world[index].copy()
            contact_point[2] = 0.
            event = dict(time_s=time_s, contact_world_m=contact_point.tolist(),
                         vertex_object_m=vertices[index].tolist(), nearest_vertex_distance_m=abs(float(world[index, 2])),
                         onset_step_impulse_ns=float(np.linalg.norm(force))*dt,
                         normal_force_n=float(np.linalg.norm(force)),
                         normal_object=(rotation.T @ np.array([0., 0., 1.])).tolist(),
                         mass_kg=float(model.body_mass.numpy()[body]), clearance_m=clearance,
                         ideal_freefall_time_s=float(np.sqrt(2*clearance/9.81)),
                         contact_position_source='lowest mesh vertex projected onto ground; geometric estimate',
                         physics_dt_s=dt)
            new_contact = event
        if on_step is not None:
            on_step(time_s, new_contact)
    if event is None:
        raise RuntimeError('Newton did not generate a measured contact')
    return event, np.asarray(trace)
