"""Free VBD cloth with a proximity-gated, reacting no-slip grasp (tasks §52)."""
import numpy as np
import warp as wp
from dataclasses import replace
from sensetwin.sim.upstream import resolve_symbol
from sensetwin.sim.backends.newton_builder import current_builder
from sensetwin.sensors.tactile.backends.newton_audio_legacy import audio_manager, configure
from sensetwin.sensors.tactile.backends.newton_audio_soft import SoftBinding
from sensetwin.content.audio_geometry.sheet import grid_mesh, clip_coefficients

NX, NY = 33, 33
COUNT = NX * NY


def square_mesh(x,y,z,triangulation='uniform'):
    """Retain material indices while optionally resolving both diagonal creases."""
    points,triangles=grid_mesh(x,y,z)
    if triangulation=='uniform':return points,triangles
    if triangulation!='alternating':raise ValueError('Unknown cloth triangulation')
    nx,ny=np.asarray(x).shape
    triangles=[]
    for i in range(nx-1):
        for j in range(ny-1):
            k=i*ny+j
            triangles.extend(((k,k+ny,k+1),(k+1,k+ny,k+ny+1)) if (i+j)%2 else
                             ((k,k+ny,k+ny+1),(k,k+ny+1,k+1)))
    return points,np.asarray(triangles,np.int32)


def cloth_mesh_material(cfg):
    """Newton surface coefficients; damping and elasticity scale independently."""
    positive = (cfg.mass_multiplier, cfg.cloth_stiffness_multiplier,
                cfg.cloth_stretch_stiffness, cfg.cloth_area_stiffness, cfg.cloth_bend_stiffness)
    damping = (cfg.cloth_damping_multiplier, cfg.cloth_stretch_damping, cfg.cloth_bend_damping)
    if not np.isfinite(positive+damping).all() or any(v <= 0 for v in positive) or any(v < 0 for v in damping):
        raise ValueError('Cloth mass/stiffness must be positive; damping must be nonnegative and finite')
    return dict(density=.60*cfg.mass_multiplier,particle_radius=.002,
                tri_ke=cfg.cloth_stretch_stiffness*cfg.cloth_stiffness_multiplier,
                tri_ka=cfg.cloth_area_stiffness*cfg.cloth_stiffness_multiplier,
                tri_kd=cfg.cloth_stretch_damping*cfg.cloth_damping_multiplier,
                edge_ke=cfg.cloth_bend_stiffness*cfg.cloth_stiffness_multiplier,
                edge_kd=cfg.cloth_bend_damping*cfg.cloth_damping_multiplier)


def finger_tip(tool_position,hand_rotation,offset):
    """Tip from the finger-link midpoint, along the measured hand-local +Z."""
    return np.asarray(tool_position)+np.asarray(hand_rotation)[:,2]*offset


def cloth_contact_material(cfg):
    damping=cfg.cloth_contact_damping*cfg.cloth_damping_multiplier
    friction=.65*cfg.friction_multiplier
    if not np.isfinite([damping,friction]).all() or damping<0. or friction<=0.:
        raise ValueError('Cloth contact damping must be nonnegative and friction positive; both finite')
    return dict(soft_contact_ke=2500.,soft_contact_kd=damping,soft_contact_mu=friction)


def grasp_ready(requested_q, finger_q, finger_velocity):
    """Require both jaws to finish the requested narrow closure (metres)."""
    positions=np.asarray(finger_q,float)
    velocity=np.asarray(finger_velocity,float)
    return bool(np.isfinite(requested_q) and np.isfinite(positions).all() and np.isfinite(velocity).all()
                and 0.<requested_q<.009 and (positions>0.).all() and (positions<.009).all()
                and np.max(abs(positions-requested_q))<.0005 and np.max(abs(velocity))<.001)


def grasp_coefficients(masses,dt):
    """Keep the explicit spring's dimensionless frequency below 1.4 per step."""
    masses=np.asarray(masses,float)
    if not len(masses) or not np.isfinite(masses).all() or (masses<=0.).any() or not np.isfinite(dt) or dt<=0.:
        raise ValueError('A cloth grasp requires positive dynamic masses and timestep')
    total=float(masses.sum());weights=masses/total
    stiffness=min(900.,1.4**2*total/dt**2)
    damping=2*.2*np.sqrt(stiffness*total)
    return stiffness*weights,damping*weights


def reciprocal_edge_filter(solver):
    """Complete reciprocal edge exclusions before VBD captures its kernels.

    VBD accumulates each edge's side of a contact separately. A one-direction
    topology exclusion therefore leaves an unbalanced internal contact force.
    Preserve existing exclusions and add only their missing reverse entries.
    """
    detector=solver.trimesh_collision_detector
    values=detector.edge_filtering_list.numpy()
    offsets=detector.edge_filtering_list_offsets.numpy()
    rows=[set(map(int,values[offsets[i]:offsets[i+1]])) for i in range(len(offsets)-1)]
    additions=[(j,i) for i,row in enumerate(rows) for j in row if i not in rows[j]]
    if not additions:return 0
    for i,j in additions:rows[i].add(j)
    sizes=np.array([len(row) for row in rows],np.int32)
    indices=np.array([j for row in rows for j in sorted(row)],np.int32)
    offsets=np.r_[0,np.cumsum(sizes)].astype(np.int32)
    detector.edge_filtering_list=wp.array(indices,dtype=int,device=solver.model.device)
    detector.edge_filtering_list_offsets=wp.array(offsets,dtype=int,device=solver.model.device)
    return len(additions)


_CLOTH_MANAGER=None


def cloth_manager():
    """Install the cloth contact adapter after solver construction, before capture."""
    global _CLOTH_MANAGER
    if _CLOTH_MANAGER is None:
        class NewtonClothManager(audio_manager()):
            @classmethod
            def _build_solver(cls,model,solver_cfg):
                super()._build_solver(model,solver_cfg)
                cls.cloth_contact_filter_additions=reciprocal_edge_filter(cls._soft_solver)

            @classmethod
            def _apply_reactions(cls,state,previous,dt):
                from sensetwin.envs.daily_manipulation.cloth_contact import launch
                launch(cls,state,previous,dt)

            @classmethod
            def _apply_attachments(cls,binding,state):
                from sensetwin.envs.daily_manipulation.cloth_contact import cloth_attachments
                wp.launch(cloth_attachments,binding.count,inputs=[binding.clip_body,binding.anchors,
                    binding.active,binding.stiffness,binding.grip_damping,state.particle_q,state.particle_qd,
                    state.body_q,state.body_qd,cls.get_model().body_com,binding.force,state.body_f])
        _CLOTH_MANAGER=NewtonClothManager
        globals()['NewtonClothManager']=NewtonClothManager
    return _CLOTH_MANAGER


class ClothBinding(SoftBinding):
    def __init__(self, cfg):
        self.cfg = cfg
        super().__init__('quarter_fold', manager=audio_manager())

    def _build(self, _=None):
        self.handles[0].deregister()
        builder = current_builder()
        if builder.particle_count:
            raise ValueError('quarter fold requires a separate cloth population')
        previous = builder._current_world
        builder._current_world = 0
        try:
            size=self.cfg.cloth_grid_size
            x, y = np.meshgrid(np.linspace(-.185,.185,size),np.linspace(-.185,.185,size),indexing='ij')
            yaw = np.radians(self.cfg.initial_yaw)
            c,s = np.cos(yaw),np.sin(yaw)
            xy = self.cfg.initial_xy or (.50,0.)
            x,y = xy[0]+c*x-s*y,xy[1]+s*x+c*y
            points, triangles = square_mesh(x,y,np.full_like(x,.024),self.cfg.cloth_triangulation)
            builder.add_cloth_mesh(pos=wp.vec3(0.),rot=wp.quat_identity(),scale=1.,vel=wp.vec3(0.),
                vertices=[wp.vec3(*p) for p in points],indices=triangles.flatten().tolist(),
                **cloth_mesh_material(self.cfg))
            self.rest = np.asarray(builder.particle_q,np.float32).copy()
            self.count = len(self.rest)
            self.triangles = np.asarray(builder.tri_indices,np.int32).reshape(-1,3)
            self.clip_body = next(i for i,label in enumerate(builder.body_label) if str(label).endswith('panda_hand'))
            # Every vertex remains dynamic. Capture changes force constraints only.
            self.records = [(i,self.clip_body,np.zeros(3),150.,0.) for i in range(self.count)]
            builder.color(include_bending=True)
        finally:
            builder._current_world = previous

    def reset(self):
        super().reset()
        self.active.zero_()
        self.captured = False
        self.capture_count = 0
        self.capture_width=0.
        self.release_latched=False

    def _ready(self, _=None):
        super()._ready(_)
        model=resolve_symbol('NewtonManager')[0].get_model()
        self.particle_masses=model.particle_mass.numpy().copy()
        self.grip_damping=wp.zeros(self.count,dtype=float,device=model.device)
        # This coefficient also drives cloth self-contact. Keep its compliant
        # law; table clearance is set by the measured physical finger length.
        for name,value in cloth_contact_material(self.cfg).items():setattr(model,name,value)

    def grip_error(self):
        from scipy.spatial.transform import Rotation
        mask=self.active.numpy().astype(bool)
        if not mask.any():return 0.
        body=self.state().body_q.numpy()[self.clip_body]
        target=self.anchors.numpy()[mask]@Rotation.from_quat(body[3:]).as_matrix().T+body[:3]
        return float(np.linalg.norm(target-self.state().particle_q.numpy()[mask],axis=1).max())

    def update_grasp(self, hand_pose, grip_point, width, *, allow_capture=True):
        if width > .018:
            self.active.zero_()
            self.captured = False
            self.release_latched=False
            return
        if self.captured and width>self.capture_width+.001:
            self.active.zero_();self.captured=False;self.release_latched=True
            return
        if getattr(self,'release_latched',False):return
        if self.captured or width > .009 or not allow_capture:
            return
        from scipy.spatial.transform import Rotation
        points = self.state().particle_q.numpy()
        rotation = Rotation.from_quat(hand_pose[3:]).as_matrix()
        delta = (points-np.asarray(grip_point))@rotation
        # Attach only the material between the measured inner jaw faces.
        # A wider world-axis patch can pin particles inside a closing finger.
        # Local +Z points beyond the fingertips. Material a centimetre below
        # them is a lower layer on the table, not part of the pinched corner.
        near = ((np.abs(delta[:,0])<.012) & (np.abs(delta[:,1])<max(.003,width-.001))
                & (delta[:,2]>-.025) & (delta[:,2]<.003))
        selected=int(np.count_nonzero(near))
        if selected < 2:
            return
        anchors = (points-hand_pose[:3]) @ rotation
        self.anchors.assign(anchors.astype(np.float32))
        # Equal stiffness per vertex destabilizes the much lighter corner node.
        # Share the total compliance by mass and bound the explicit oscillator.
        dt=self.cfg.sim.dt/self.cfg.sim.physics.num_substeps
        k,c=grasp_coefficients(self.particle_masses[near],dt)
        stiffness=np.zeros(len(points),np.float32);damping=np.zeros_like(stiffness)
        stiffness[near]=k;damping[near]=c
        self.stiffness.assign(stiffness);self.grip_damping.assign(damping)
        self.active.assign(near.astype(np.int32))
        self.captured = True
        self.capture_width=float(width)
        self.capture_count += 1


def cloth_physics(physics):
    value = configure(physics,iterations=32,self_contact_radius=.004)
    value.solver_cfg.soft_solver_cfg.particle_self_contact_margin = .008
    value.solver_cfg.soft_solver_cfg.particle_vertex_contact_buffer_size = 128
    value.solver_cfg.soft_solver_cfg.particle_edge_contact_buffer_size = 256
    cloth_manager()
    return replace(value,class_type=None,
        solver_cfg=replace(value.solver_cfg,class_type='sensetwin.envs.daily_manipulation.cloth_physics:NewtonClothManager'))
