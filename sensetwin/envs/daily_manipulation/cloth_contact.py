"""Match the cloth's predicted rigid reaction to VBD's pair material (§52.2)."""
import warp as wp
from sensetwin.sim.backends._upstream import resolve_symbol

evaluate_body_particle_contact=resolve_symbol('evaluate_body_particle_contact')[0]


@wp.kernel
def cloth_attachments(body:int,anchors:wp.array[wp.vec3],active:wp.array[int],
    stiffness:wp.array[float],damping:wp.array[float],q:wp.array[wp.vec3],qd:wp.array[wp.vec3],
    body_q:wp.array[wp.transform],body_qd:wp.array[wp.spatial_vector],com:wp.array[wp.vec3],
    particle_force:wp.array[wp.vec3],body_force:wp.array[wp.spatial_vector]):
    i=wp.tid()
    if active[i]==0:return
    target=wp.transform_point(body_q[body],anchors[i])
    centre=wp.transform_point(body_q[body],com[body]);twist=body_qd[body]
    angular=wp.vec3(twist[3],twist[4],twist[5])
    # Evaluate the rigid velocity at the material point. This objective damper
    # vanishes for a rigid co-rotation and applies a balanced force/moment pair.
    arm=q[i]-centre
    velocity=wp.vec3(twist[0],twist[1],twist[2])+wp.cross(angular,arm)
    force=stiffness[i]*(target-q[i])+damping[i]*(velocity-qd[i])
    wp.atomic_add(particle_force,i,force)
    reaction=-force;torque=wp.cross(arm,reaction)
    wp.atomic_add(body_force,body,wp.spatial_vector(reaction[0],reaction[1],reaction[2],torque[0],torque[1],torque[2]))


@wp.kernel
def mixed_body_reaction(
    count:wp.array[int],particle:wp.array[int],shape:wp.array[int],
    contact_pos:wp.array[wp.vec3],contact_vel:wp.array[wp.vec3],normal:wp.array[wp.vec3],
    q:wp.array[wp.vec3],qd:wp.array[wp.vec3],radius:wp.array[float],
    body_q:wp.array[wp.transform],body_prev:wp.array[wp.transform],body_qd:wp.array[wp.spatial_vector],
    com:wp.array[wp.vec3],shape_body:wp.array[int],shape_ke:wp.array[float],shape_kd:wp.array[float],
    shape_mu:wp.array[float],margin:wp.array[float],soft_ke:float,soft_kd:float,soft_mu:float,
    friction_epsilon:float,dt:float,body_force:wp.array[wp.spatial_vector],
):
    i=wp.tid()
    if i>=count[0]:return
    p=particle[i];s=shape[i];body=shape_body[s]
    if body<0:return
    # VBD's particle contact preprocess uses these arithmetic means. The
    # contact law itself mixes shape/particle friction geometrically.
    ke=.5*(soft_ke+shape_ke[s]);kd=.5*(soft_kd+shape_kd[s])
    force,_=evaluate_body_particle_contact(p,q[p],q[p]-qd[p]*dt,i,ke,kd,soft_mu,
        friction_epsilon,radius,shape_mu,shape_body,body_q,body_prev,body_qd,com,
        shape,contact_pos,contact_vel,normal,margin,dt)
    arm=wp.transform_point(body_q[body],contact_pos[i])-wp.transform_point(body_q[body],com[body])
    reaction=-force;torque=wp.cross(arm,reaction)
    wp.atomic_add(body_force,body,wp.spatial_vector(reaction[0],reaction[1],reaction[2],torque[0],torque[1],torque[2]))


def launch(manager,state,previous,dt):
    contacts=manager._contacts
    if contacts is None or not contacts.soft_contact_particle.shape[0]:return
    model=manager._model
    wp.launch(mixed_body_reaction,contacts.soft_contact_particle.shape[0],inputs=[
        contacts.soft_contact_count,contacts.soft_contact_particle,contacts.soft_contact_shape,
        contacts.soft_contact_body_pos,contacts.soft_contact_body_vel,contacts.soft_contact_normal,
        state.particle_q,state.particle_qd,model.particle_radius,state.body_q,previous.body_q,state.body_qd,
        model.body_com,model.shape_body,model.shape_material_ke,model.shape_material_kd,model.shape_material_mu,
        model.shape_margin,float(model.soft_contact_ke),float(model.soft_contact_kd),float(model.soft_contact_mu),
        float(manager._soft_solver.friction_epsilon),float(dt),state.body_f])
