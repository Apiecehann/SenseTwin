"""Two observed diagonal folds of a single-layer square (§52)."""
import math
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from sensetwin.envs.controllers.daily_trajectory import DailyServo as PoseServo
from sensetwin.envs.daily_manipulation.cloth_physics import finger_tip
from sensetwin.envs.controllers.daily_cloth_grasp import two_ply_pickup, ply_labels
from sensetwin.content.daily_towel_geometry import overlay_error


def stalled_first_fold(samples):
    """Reject a persistent wrong shape, including residual contact jitter."""
    if len(samples)<90:return False
    values=np.asarray(samples[-90:],float)
    wrong=bool(values[:,0].min()>.025 or values[:,1].min()>.025)
    return wrong and bool((np.ptp(values,axis=0)<.005).all())


def stalled_final_fold(samples):
    """Stop a released, persistently wrong equilibrium without rejecting settling."""
    if len(samples)<180:return False
    values=np.asarray(samples[-180:],float)
    wrong=bool(values[:,0].min()>.025 or values[:,1].min()>.025 or values[:,2].min()>.060)
    return wrong and bool(values[:,3].max()<.003 and (np.ptp(values[:,:3],axis=0)<.002).all())


def withdrawal_waypoints(release,rotation,rise=.15):
    """Extract tilted fingers axially before lifting clear of the folded cloth."""
    release=np.asarray(release,float)
    waypoint=release-.07*np.asarray(rotation,float)[:,2]
    finish=waypoint.copy();finish[2]=release[2]+rise
    return waypoint,finish


def fingers_clear(point,release,rotation):
    """Measure axial extraction instead of requiring an exact intermediate pose."""
    local=(np.asarray(point,float)-release)@rotation
    # The fingers are 54 mm long; retain 11 mm of measured clearance.
    return bool(-local[2]>=.065 and np.linalg.norm(local[:2])<.010)


def fold_hand_rotation(direction,tilt,reverse=False):
    """Pitch around the closing axis, keeping both open fingertips level."""
    travel=np.asarray(direction,float).copy();travel[2]=0.
    length=np.linalg.norm(travel)
    if length<1e-6:raise ValueError('Fold direction has zero horizontal length')
    travel/=length
    down=np.array([0.,0.,-1.])
    # Both yaw branches put the symmetric jaws at the same physical locations.
    # Facing along travel leaves wrist rotation for the far-left landing.
    x=-travel if reverse else travel
    frame=np.stack((x,np.cross(down,x),down),axis=1)
    return Rotation.from_rotvec(np.cross(down,travel)*tilt).as_matrix()@frame


def stack_corner(points,corner,inward):
    """Pinch inside a rounded fold, with the fingertips beneath every ply."""
    direction=np.asarray(inward,float).copy();direction[2]=0.
    direction/=max(np.linalg.norm(direction),1e-9)
    point=np.asarray(corner,float)+.012*direction
    return stack_point(points,point)


def stack_point(points,point):
    point=np.asarray(point,float).copy()
    particles=np.asarray(points).reshape(-1,3)
    near=np.linalg.norm(particles[:,:2]-point[:2],axis=1)<.018
    if not near.any():raise ValueError('No cloth at the requested stack corner')
    point[2]=particles[near,2].min()+.002
    return point


def boundary_pick(grid):
    """Centre the jaws on two adjacent material nodes along the inward diagonal."""
    point=(grid[-1,0]+grid[-2,1])*.5
    return stack_point(grid,point)


def alignment_arc(start,end,angle,height,crease):
    """Lift towards the crease, preserving the unlifted endpoint's chord length."""
    u=(1-math.cos(angle))/2
    target=np.asarray(start,float)+(np.asarray(end,float)-start)*u
    horizontal=target[:2]-np.asarray(crease)[:2]
    radius=float(np.linalg.norm(horizontal))
    z=target[2]-crease[2]
    raised=z+height*math.sin(angle)
    squared=radius*radius+z*z-raised*raised
    if squared<0:raise ValueError('Alignment lift exceeds the available cloth span')
    if radius>1e-9:target[:2]=np.asarray(crease)[:2]+horizontal*math.sqrt(squared)/radius
    target[2]=crease[2]+raised
    return target


def diagonal_arc(start,end,angle,height,landing_offset):
    """Traverse the diagonal with an independent lift height and late clearance."""
    start=np.asarray(start,float);end=np.asarray(end,float)
    u=(1-math.cos(angle))/2
    target=start+(end-start)*u
    late=float(np.clip((u-.75)/.25,0.,1.))
    clearance=late**3*(10-15*late+6*late*late)
    # Linear interpolation of the landing allowance raises the arc's apex,
    # which can stretch the free span and drag the receiving half.
    target[2]+=height*math.sin(angle)+landing_offset*(clearance-u)
    return target


class ClothController:
    def __init__(self): self.reset()

    def reset(self,env_ids=None):
        self.servo=None;self.phase='orient';self.last_phase='orient'
        self.fold=3;self.tick=0;self.dwell=0;self.angle=0.
        self.unaligned_quiet_ticks=0
        self.release_shapes=[]
        self.alignment_pass=None

    @property
    def total_steps(self): return 7200

    @property
    def finished(self): return False

    def transition(self,phase):
        self.phase=phase;self.tick=0;self.dwell=0
        self.unaligned_quiet_ticks=0
        self.release_shapes=[]
        print(f'[cloth] pass={self.fold+1} phase={phase}',flush=True)

    def corners(self,grid):
        nx,ny=grid.shape[:2]
        indices=[((nx//2,0),(nx//2,ny-1)),((0,0),(0,ny-1)),((nx-1,0),(nx-1,ny-1)),
                 ((nx-1,0),(0,ny-1)),((nx-1,ny-1),(0,0))]
        result=[]
        for i,j in indices[self.fold]:
            result.append(grid[i,j].copy() if self.fold<3 else
                grid[max(0,i-1):min(nx,i+2),max(0,j-1):min(ny,j+2)].mean((0,1)))
        return result

    def pickup(self,grid,edge):
        if self.fold>=3:return edge.copy()
        nx=grid.shape[0]
        i=(nx//2,0,nx-1)[self.fold]
        adjacent=i-1 if i==nx-1 else i+1
        point=(grid[i,0]+grid[adjacent,0])*.5
        # Clear the 2 mm particle surface while remaining inside the existing
        # 3 mm capture tolerance, so closure does not plough the edge into a curl.
        point[2]=min(grid[i,0,2],grid[adjacent,0,2])+.0025
        return point

    def first_diagonal(self,grid):
        return grid[-1,0].copy(),grid[0,-1].copy(),boundary_pick(grid)

    def act(self,env):
        env.daily_path_valid=env.daily_tool_target_valid=False
        if self.servo is None:
            self.fold=3;self.phase='approach';self.tick=0
            self.servo=PoseServo(env,max_tool_step=.004)
            self.rotation=torch.tensor([[[1.,0,0],[0,-1.,0],[0,0,-1.]]],device=env.device)
            self.orient_position=finger_tip(self.servo.position(env)[0].detach().cpu().numpy(),
                self.servo.rotation(env)[0].detach().cpu().numpy(),env.cfg.cloth_grip_offset)
        self.tick+=1;self.last_phase=f'{self.fold+1}_{self.phase}'
        size=env.cfg.cloth_grid_size
        grid=env.soft.state().particle_q.numpy().reshape(size,size,3)
        edge,far=self.corners(grid)
        current=self.servo.rotation(env)[0].detach().cpu().numpy()
        point=finger_tip(self.servo.position(env)[0].detach().cpu().numpy(),current,env.cfg.cloth_grip_offset)
        width=env.cfg.gripper_open_q
        command_rotation=self.rotation
        if self.fold in (1,2):
            if getattr(self,'alignment_pass',None)!=self.fold:
                self.alignment_pass=self.fold
                i=0 if self.fold==1 else size-2
                self.alignment_direction=grid[i+1,0]-grid[i,0]
            factor=.5*(1-math.cos(self.angle)) if self.phase=='fold' else (1. if self.phase in ('release','retreat') else 0.)
            signed=1. if self.fold==1 else -1.
            tilted=fold_hand_rotation(self.alignment_direction,signed*math.radians(30.)*factor)
            command_rotation=torch.as_tensor(tilted,dtype=torch.float32,device=env.device)[None]
        if self.fold>=3:
            if self.fold==3:edge,far,picked=self.first_diagonal(grid)
            if self.phase=='approach' and self.tick==1:
                self.fold_direction=far-edge
                if self.fold==4:
                    frame=fold_hand_rotation(self.fold_direction,0.,reverse=True)
                    picked,self.stack_grasp_ids=two_ply_pickup(grid,frame,min(.039,env.cfg.gripper_open_q))
                    self.stack_grasp_reference=picked.copy()
                    self.stack_grasp_center=grid.reshape(-1,3)[self.stack_grasp_ids].mean(0)
                normal=self.fold_direction.copy();normal[2]=0.;normal/=np.linalg.norm(normal)
                offset=picked-edge;offset[2]=0.
                self.receive_offset=offset-2*np.dot(offset,normal)*normal
            if self.fold==3:
                edge=picked
                far=stack_point(grid,far+self.receive_offset)
            else:
                drift=grid.reshape(-1,3)[self.stack_grasp_ids].mean(0)-self.stack_grasp_center
                edge=self.stack_grasp_reference+np.clip(drift,-.005,.005)
                far=stack_point(grid,far+self.receive_offset)
            # Keep the palm outside the folded corner during pickup and landing.
            # The physical fingertip follows the arc while the hand changes tilt.
            factor=-.5*(1-math.cos(self.angle)) if self.phase=='fold' else (-1. if self.phase in ('release','retreat','settle') else 0.)
            tilt=fold_hand_rotation(self.fold_direction,math.radians(30.)*factor,reverse=self.fold==4)
            command_rotation=torch.as_tensor(tilt,dtype=torch.float32,device=env.device)[None]
        if self.phase=='orient':
            target=self.orient_position.copy()
            current=self.servo.rotation(env)[0].detach().cpu().numpy()
            delta=Rotation.from_matrix(self.rotation[0].cpu().numpy()@current.T).as_rotvec()
            angle=np.linalg.norm(delta)
            orientation=Rotation.from_rotvec(delta*min(1.,.015/max(angle,1e-9))).as_matrix()@current
            self.dwell=self.dwell+1 if angle<.015 and np.linalg.norm(point-target)<.005 else 0
            if self.dwell>12:self.transition('approach')
        elif self.phase in ('approach','descend'):
            width=min(.039,env.cfg.gripper_open_q) if self.fold==4 else .014
            target=self.pickup(grid,edge)
            target[2]+=env.cfg.cloth_approach_clearance if self.phase=='approach' else 0.
            arrived=np.linalg.norm(point-target)<.003 if self.phase=='approach' else (
                np.linalg.norm(point[:2]-target[:2])<.003 and abs(point[2]-target[2])<.002)
            arrived=arrived and np.linalg.norm(Rotation.from_matrix(command_rotation[0].cpu().numpy()@current.T).as_rotvec())<.02
            self.dwell=self.dwell+1 if arrived else 0
            if self.dwell>=12:
                if self.phase=='approach':
                    if self.fold==4:
                        # The free corner settles during the cross-table transfer.
                        # Re-observe the actual pair before descending; the old
                        # 5 mm drift cap otherwise leaves the jaws beside it.
                        picked,ids=two_ply_pickup(grid,command_rotation[0].cpu().numpy(),width)
                        moved=np.linalg.norm(picked-edge)>.002
                        self.stack_grasp_ids=ids
                        self.stack_grasp_reference=picked.copy()
                        self.stack_grasp_center=grid.reshape(-1,3)[ids].mean(0)
                        normal=self.fold_direction.copy();normal[2]=0.;normal/=np.linalg.norm(normal)
                        offset=picked-self.corners(grid)[0];offset[2]=0.
                        self.receive_offset=offset-2*np.dot(offset,normal)*normal
                        if moved:
                            self.dwell=0
                        else:self.transition('descend')
                    else:self.transition('descend')
                else:
                    self.grip_target=target.copy();self.transition('close')
        elif self.phase=='close':
            target=self.grip_target.copy()
            opening=min(.039,env.cfg.gripper_open_q) if self.fold==4 else .014
            closed=env.cfg.cloth_second_grip_q if self.fold==4 else env.cfg.gripper_closed_q
            width=max(closed,opening-self.tick*.0005)
            if self.tick>180 and not env.soft.captured:
                raise RuntimeError('Closed jaws did not capture the corner material')
            if env.soft.captured:
                if self.fold==4:
                    layers=set(map(int,ply_labels(size)[env.soft.active.numpy().astype(bool)]))
                    if not {0,1}.issubset(layers):
                        raise RuntimeError(f'Second diagonal did not grasp both plies: {sorted(layers)}')
                self.fold_width=float(env.scene['robot'].data.joint_pos.torch[0,env.finger_joint_ids].mean())
                width=self.fold_width
                self.start=point.copy();self.end=far.copy()
                # The grasp point sits above the captured cloth centroid.
                # Preserve that offset, then add the receiving layer thickness.
                self.grip_offset=self.start[2]-edge[2]
                # Open above the receiving plies, so the expanding fingers do
                # not sweep their edges aside before the upper ply can settle.
                self.layer_lift=.004*2**(self.fold-3)+.008
                # A pinched edge can curl above the fingertip. Its negative
                # offset must never command the fingertip through the board.
                self.landing_offset=max(self.grip_offset+self.layer_lift,.004)
                self.end[2]+=self.landing_offset
                self.landing_reference=self.end.copy()
                self.grasp_ids=np.flatnonzero(env.soft.active.numpy())
                self.grasp_reference=grid.reshape(-1,3)[self.grasp_ids].copy()
                self.probe_passed=False;self.probe_ticks=0
                self.radius=np.linalg.norm(self.end[:2]-self.start[:2])/2
                self.lift_height=float(env.cfg.cloth_fold_heights[self.fold-3]) if self.fold>=3 else self.radius
                # Probe after requesting 14 mm of lift, independent of arc height.
                # A fixed angle stalls the shortened arc before the 6 mm measured lift.
                self.probe_angle=math.asin(.014/self.lift_height)
                if self.fold in (1,2):
                    self.radius=max(.06,self.radius)
                    self.alignment_crease=grid[0 if self.fold==1 else size-1,size//2].copy()
                self.angle=0.;self.transition('fold')
        elif self.phase=='fold':
            width=self.fold_width
            # The receiving edge is free. Follow its observed drift slowly,
            # instead of aiming at where it was before the cloth was lifted.
            receiving=far.copy();receiving[2]+=self.landing_offset
            if self.fold>=3:
                # Following an unconstrained receiver indefinitely creates a
                # positive feedback loop that pushes the whole towel away.
                receiving=self.landing_reference+np.clip(receiving-self.landing_reference,
                                                        [-.02,-.02,-.01],[.02,.02,.01])
            if self.fold<3:receiving[:2]+=point[:2]-edge[:2]
            self.end+=np.clip(receiving-self.end,-.001,.001)
            u=(1-math.cos(self.angle))/2
            target=self.start+(self.end-self.start)*u
            target[2]+=self.radius*math.sin(self.angle)
            if self.fold>=3:
                target=diagonal_arc(self.start,self.end,self.angle,self.lift_height,self.landing_offset)
            if self.fold in (1,2):
                target=alignment_arc(self.start,self.end,self.angle,self.radius,self.alignment_crease)
            nominal=target.copy()
            phase=(int(env.cfg.seed)%997)*2*math.pi/997
            envelope=math.sin(self.angle)**2
            horizontal=self.end-self.start;horizontal[2]=0.
            horizontal/=max(np.linalg.norm(horizontal),1e-9)
            cross=np.cross(horizontal,[0.,0.,1.])
            delta=env.cfg.trajectory_amplitude*envelope*(
                math.sin(2*self.angle+phase)*cross+
                .5*math.sin(4*self.angle+phase/2)*np.array([0.,0.,1.]))/math.sqrt(1.25)
            target+=delta
            # A yaw disturbance preserves the physical vertical fingertip offset.
            yaw=env.cfg.trajectory_angle*envelope*math.sin(2*self.angle+phase)
            correction=Rotation.from_rotvec([0.,0.,yaw]).as_matrix()
            command_rotation=torch.as_tensor(correction,dtype=torch.float32,device=env.device)[None]@command_rotation
            trace=np.r_[nominal,delta,target,0.,0.,yaw,self.angle/math.pi]
            env.daily_path_trace=torch.as_tensor(trace,dtype=torch.float32,device=env.device)[None]
            env.daily_path_valid=True
            rotation_error=Rotation.from_matrix(command_rotation[0].cpu().numpy()@current.T).magnitude()
            probe_ready=True
            if not self.probe_passed and self.angle>=self.probe_angle:
                self.probe_ticks+=1
                lifted=grid.reshape(-1,3)[self.grasp_ids,2]-self.grasp_reference[:,2]
                labels=ply_labels(size)[self.grasp_ids] if self.fold==4 else np.zeros(len(self.grasp_ids),int)
                probe_ready=bool(env.soft.captured and env.soft.grip_error()<.006 and
                                 all(lifted[labels==label].mean()>.006 for label in set(labels)))
                self.probe_passed=probe_ready
                if self.probe_ticks>90 and not probe_ready:
                    raise RuntimeError('Small trial lift did not carry every grasped ply')
            if probe_ready and np.linalg.norm(point-target)<.004 and rotation_error<.025:
                # Bound Cartesian travel; a short corner correction need not
                # take as long as the full 74 cm sheet's half-circle.
                step=min(.02,.002/max(self.radius,.001))*env.cfg.trajectory_speed
                self.angle=min(math.pi,self.angle+step)
            material_aligned=self.fold>=3 or np.linalg.norm(edge[:2]-far[:2])<.006
            arrived=self.angle>=math.pi and np.linalg.norm(point-self.end)<.004 and rotation_error<.025 and material_aligned
            if self.fold in (1,2):arrived=arrived and env.soft.grip_error()<.005
            self.dwell=self.dwell+1 if arrived else 0
            if self.dwell>=20:
                self.release_target=point.copy();self.release_rotation=current.copy()
                self.fingers_extracted=False
                self.withdrawal,self.retreat_target=withdrawal_waypoints(point,current)
                self.transition('release')
        elif self.phase=='release':
            target=self.release_target.copy()
            if self.fold>=3:
                width=min(.019,self.fold_width+.0003*self.tick)
                fingers=env.scene['robot'].data.joint_pos.torch[0,env.finger_joint_ids].detach().cpu().numpy()
                velocities=env.scene['robot'].data.joint_vel.torch[0,env.finger_joint_ids].detach().cpu().numpy()
                opened=width>=.019 and (fingers>.0185).all() and abs(velocities).max()<.002
                self.dwell=self.dwell+1 if opened else 0
                if self.dwell>=12:self.transition('retreat')
                elif self.tick>180:raise RuntimeError('Cloth release jaws did not reach the measured open position')
            elif self.tick>60:self.transition('retreat')
        elif self.phase=='retreat':
            if self.fold==4:
                extracting=not self.fingers_extracted
                target=self.withdrawal.copy() if extracting else self.retreat_target.copy()
                if extracting:
                    width=.019
                    if fingers_clear(point,self.release_target,self.release_rotation):self.fingers_extracted=True
                arrived=not extracting and np.linalg.norm(point-target)<.006
            else:
                target=self.release_target.copy();target[2]+=.08 if self.fold==3 else .15
                if self.fold>=3 and point[2]<self.release_target[2]+.07:width=.019
                arrived=np.linalg.norm(point-target)<.006
            if arrived:
                self.dwell+=1
                if self.dwell>60:
                    if self.fold<4:
                        if not env.fold_seen[0]:
                            # Do not reject a still-falling fold on a fixed timer.
                            # A quiet, misaligned shape is a real failure; active
                            # settling must finish before making that decision.
                            quiet=env.cloth_values['rms_speed']<.003
                            self.unaligned_quiet_ticks=self.unaligned_quiet_ticks+1 if quiet else 0
                            error=overlay_error(grid.reshape(-1,3),*env.fold_correspondences[0])
                            self.release_shapes.append((*error,float(np.ptp(grid[:,:,2]))))
                            self.release_shapes=self.release_shapes[-90:]
                            if self.unaligned_quiet_ticks>=30 or stalled_first_fold(self.release_shapes):
                                raise RuntimeError('Released first diagonal retained a wrong shape; refusing a blind second fold')
                        else:
                            self.fold+=1;self.transition('approach')
                    else: self.transition('settle')
        else:
            target=self.retreat_target.copy()
            values=env.cloth_values
            self.release_shapes.append(tuple(float(values[name]) for name in
                ('overlay_error','shape_error','height','rms_speed')))
            self.release_shapes=self.release_shapes[-180:]
            if stalled_final_fold(self.release_shapes):
                raise RuntimeError('Released second diagonal settled in a wrong shape')
        if self.tick%150==0:
            v=env.cloth_values
            print('[cloth]',self.last_phase,'point',point.tolist(),'captures',env.soft.capture_count,
                  'overlay',v.get('overlay_error'),'stretch',v.get('max_stretch'),
                  'grip_error',env.soft.grip_error(),'angle',round(self.angle,3),
                  'jaw_width',env.scene['robot'].data.joint_pos.torch[0,env.finger_joint_ids].tolist(),
                  'target',target.tolist(),'rotation_error',Rotation.from_matrix(command_rotation[0].cpu().numpy()@current.T).magnitude(),
                  'soft_hand_force',env.soft.wrench.numpy()[env.soft.clip_body,:3].tolist(),flush=True)
        # Keep distant waypoints from becoming a large clipped joint-space correction.
        delta=target-point
        loaded_diagonal=self.fold>=3 and self.phase=='fold'
        self.servo.max_tool_step=.012 if loaded_diagonal else .004
        bound=.015 if loaded_diagonal else .006
        target=point+delta*min(1.,bound/max(np.linalg.norm(delta),1e-9))
        desired=orientation if self.phase=='orient' else command_rotation[0].detach().cpu().numpy()
        delta_rotation=Rotation.from_matrix(desired@current.T).as_rotvec()
        delta_rotation*=min(1.,.015/max(np.linalg.norm(delta_rotation),1e-9))
        rotation=torch.as_tensor(Rotation.from_rotvec(delta_rotation).as_matrix()@current,dtype=torch.float32,device=env.device)[None]
        target=np.asarray(target,np.float32)-rotation[0,:,2].detach().cpu().numpy()*env.cfg.cloth_grip_offset
        return self.servo.act(env,torch.as_tensor(target,device=env.device)[None],rotation,width)
