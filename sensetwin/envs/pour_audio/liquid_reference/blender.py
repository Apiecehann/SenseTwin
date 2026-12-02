"""Blender-process worker: independent FLIP fluid and Cycles presentation (tasks §22.1)."""
from pathlib import Path
import json
import math
import subprocess
import sys
import time
import numpy as np
from sensetwin.paths import REPO_ROOT
sys.path.insert(0, str(REPO_ROOT))
from sensetwin.envs.pour_audio.liquid_reference.motion import translating_frame, receiver_sweep
from sensetwin.envs.pour_audio.liquid_reference.boundary import RigidWallVelocity


class _BlenderUnavailable:
    """Raises only when a Blender-only operation is reached."""

    def __getattr__(self, name):
        raise RuntimeError(
            "the liquid reference worker requires Blender's bpy module"
        )

    def __call__(self, *args, **kwargs):
        raise RuntimeError(
            "the liquid reference worker requires Blender's mathutils"
        )


try:
    import bpy
    from mathutils import Matrix, Quaternion, Vector
except ImportError:
    bpy = _BlenderUnavailable()
    Matrix = Quaternion = Vector = _BlenderUnavailable()


def material(name, colour, roughness=.3, transmission=0, ior=1.45):
    result = bpy.data.materials.new(name)
    result.use_nodes = True
    shader = result.node_tree.nodes.get('Principled BSDF')
    for key, value in {'Base Color':(*colour,1), 'Roughness':roughness,
                       'Transmission Weight':transmission, 'IOR':ior}.items():
        shader.inputs[key].default_value = value
    return result


def cube(name, location, dimensions, mat=None):
    bpy.ops.mesh.primitive_cube_add(size=1, location=location)
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = dimensions
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if mat is not None:
        obj.data.materials.append(mat)
    return obj


def boundary(obj):
    modifier = obj.modifiers.new('Fluid boundary', 'FLUID')
    modifier.fluid_type = 'EFFECTOR'
    modifier.effector_settings.surface_distance = .5
    modifier.effector_settings.subframes = 4
    return obj


def vessel(name, inner_half, floor_center, mat):
    points, faces = [], [(0,1,2,3),(8,11,10,9)]
    for radius, z in ((inner_half,0), (inner_half,.077),
                       (inner_half+.006,-.006), (inner_half+.006,.077)):
        points.extend(((-radius,-radius,z),(radius,-radius,z),
                       (radius,radius,z),(-radius,radius,z)))
    for i in range(4):
        j = (i+1) % 4
        faces.extend(((j,i,i+4,j+4), (i+8,j+8,j+12,i+12), (i+4,i+12,j+12,j+4)))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = floor_center
    obj.data.materials.append(mat)
    return boundary(obj)


def keyframes(obj, poses):
    obj.rotation_mode = 'QUATERNION'
    for frame, pose in enumerate(poses,1):
        obj.location = pose[:3]
        obj.rotation_quaternion = (pose[6],*pose[3:6])
        obj.keyframe_insert('location',frame=frame)
        obj.keyframe_insert('rotation_quaternion',frame=frame)


def simulate(job, directory, poses, labels, initialize_only=False):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.context.preferences.edit.keyframe_new_interpolation_type = 'LINEAR'
    scene = bpy.context.scene
    scene.render.fps = job['fps']
    scene.frame_start, scene.frame_end = 1, job['frames']
    scene.gravity = (0,0,-9.81)
    source_index = labels.index('/World/envs/env_0/AudioSpecimen')
    source = poses[:,source_index].astype(np.float64)
    translated = job['task'] != 'stir'
    receiver_start = 0
    shift = np.zeros((len(source),3))
    if translated:
        shift, gravity = translating_frame(source,job['fps'])
        source[:,:3] -= shift
        for frame, value in enumerate(gravity,1):
            scene.gravity = value
            scene.keyframe_insert('gravity',frame=frame)
    glass = material('Liquid reference glass',(1,1,1),.02,1,1.45)
    water = material('Liquid reference water',(.96,.985,1),.035,1,1.333)
    if job['task'] == 'stir':
        moving = boundary(cube('_LiquidPaddle',(0,0,0),(.035,.035,.14)))
        moving.hide_render = True
    else:
        moving = vessel('_LiquidCup',.025,(0,0,0),glass)
        for point in moving.data.vertices:
            point.co.z -= .037
    keyframes(moving,source)
    fixed = [vessel('_LiquidReceiver',.087,(.5,.1,.007),glass),
             boundary(cube('_LiquidFloor',(.5,0,-.01),(1.4,1.4,.02)))]
    for index, (center, half, rotation) in enumerate(job['funnel_panels']):
        obj = boundary(cube(f'_LiquidOutlet{index}',center,np.asarray(half)*2))
        obj.rotation_mode = 'QUATERNION'
        obj.rotation_quaternion = (rotation[3],*rotation[:3])
        fixed.append(obj)
    if translated:
        for obj in fixed:
            origin = np.array(obj.location)
            for frame, offset in enumerate(shift,1):
                obj.location = origin-offset
                obj.keyframe_insert('location',frame=frame)
    if job['task'] == 'stir':
        width, volume = .168, 1024*.009**3
        height = volume / width**2
        location = (.5,.1,.008+height/2)
        lo, hi = np.array([.38,-.02,-.01]), np.array([.62,.22,.16])
    else:
        width, volume = .040, 252*.006**3
        height = volume / width**2
        location = source[0,:3]+[0,0,-.036+height/2]
        lo = source[:,:3].min(0)-[.065,.065,.065]
        hi = source[:,:3].max(0)+[.065,.065,.09]
        if job['task'] in ('pour','fill'):
            receiving_lo,receiving_hi,receiver_start = receiver_sweep(source,shift,gravity,job['task'])
            lo,hi = np.minimum(lo,receiving_lo),np.maximum(hi,receiving_hi)
        lo[2] = min(lo[2],-.01)
    flow = cube('_LiquidInitialVolume',location,(width,width,height))
    flow.hide_render = True
    modifier = flow.modifiers.new('Initial volume','FLUID')
    modifier.fluid_type = 'FLOW'
    modifier.flow_settings.flow_type = 'LIQUID'
    modifier.flow_settings.flow_behavior = 'GEOMETRY'
    modifier.flow_settings.surface_distance = 0
    domain = cube('_LiquidDomain',(lo+hi)/2,hi-lo,water)
    for polygon in domain.data.polygons:
        polygon.use_smooth = True
    modifier = domain.modifiers.new('FLIP','FLUID')
    modifier.fluid_type = 'DOMAIN'
    settings = modifier.domain_settings
    settings.domain_type = 'LIQUID'
    for face in ('front','back','left','right','top','bottom'):
        setattr(settings,'use_collision_border_'+face,False)
    settings.resolution_max = math.ceil(float(max(hi-lo))/(job['voxel_mm']/1000))
    settings.simulation_method = 'FLIP'
    settings.flip_ratio = .95
    settings.use_mesh = True
    settings.mesh_scale = 2
    settings.mesh_particle_radius = 1.5
    settings.mesh_smoothen_pos = settings.mesh_smoothen_neg = 2
    settings.timesteps_min, settings.timesteps_max, settings.cfl_condition = 4,16,1
    settings.cache_type = 'ALL'
    settings.cache_directory = str(directory/'fluid-cache')
    settings.cache_frame_start, settings.cache_frame_end = 1,job['frames']
    settings.cache_data_format, settings.cache_mesh_format = 'UNI','BOBJECT'
    scene.frame_set(1)
    bpy.ops.object.select_all(action='DESELECT')
    domain.select_set(True)
    bpy.context.view_layer.objects.active = domain
    bpy.ops.wm.save_as_mainfile(filepath=str(directory/'fluid.blend'))
    metadata = dict(blender_version=bpy.app.version_string, solver='FLIP',
                    domain_min_m=lo.tolist(), domain_max_m=hi.tolist(),
                    resolution=settings.resolution_max,
                    voxel_m=float(max(hi-lo))/settings.resolution_max,
                    initial_nominal_volume_m3=volume, frames=job['frames'], fps=job['fps'],
                    source_inner_half_m=.025, receiver_inner_half_m=.087,
                    receiver_domain_start_frame=receiver_start+1,
                    computational_frame='vessel_translation' if translated else 'world',
                    flip_ratio=settings.flip_ratio, particle_number=settings.particle_number,
                    particle_min=settings.particle_min, particle_max=settings.particle_max,
                    particle_band_width=settings.particle_band_width,
                    mesh_scale=settings.mesh_scale, mesh_particle_radius=settings.mesh_particle_radius,
                    min_substeps=settings.timesteps_min, max_substeps=settings.timesteps_max,
                    cfl=settings.cfl_condition, collision_surface_voxels=.5, collision_subframes=4,
                    source_recording_sha256=job['source_recording_sha256'],
                    note=job['note'], status='simulating')
    status = directory/'liquid.json'
    status.write_text(json.dumps(metadata,indent=2)+'\n')
    if initialize_only:
        return
    wall_velocity = None
    if translated:
        wall_velocity = RigidWallVelocity(poses[:,source_index],job['fps'],lo,
                                         metadata['voxel_m'],job['funnel_panels'])
        wall_velocity.attach()
    started = time.monotonic()
    bpy.ops.fluid.bake_all()
    if wall_velocity is not None:
        wall_velocity.finish()
        metadata.update(boundary_velocity='analytical_rigid',boundary_velocity_steps=wall_velocity.calls)
    metadata.update(status='simulated',simulation_seconds=time.monotonic()-started)
    status.write_text(json.dumps(metadata,indent=2)+'\n')
    bpy.ops.wm.save_as_mainfile(filepath=str(directory/'fluid.blend'))


def robot_materials():
    # USD MDL graphs do not import into Cycles; retain the named material subsets.
    colours = {'Aluminum':(.6,.62,.65),'PlasticWhite':(.8,.8,.8),'PlasticGray':(.16,.17,.18),
               'PlasticBlack':(.018,.018,.018),'RubberGray':(.08,.08,.08),'RubberWhite':(.7,.7,.7),
               'RubberLightGray':(.3,.3,.3),'RubberRed':(.45,.035,.025),'RubberGreen':(.035,.3,.07),
               'EmissiveBlue':(.01,.2,.7)}
    for mat in bpy.data.materials:
        key = mat.name.split('.')[0]
        if key not in colours or not mat.node_tree or mat.node_tree.nodes:
            continue
        output = mat.node_tree.nodes.new('ShaderNodeOutputMaterial')
        shader = mat.node_tree.nodes.new('ShaderNodeBsdfPrincipled')
        shader.inputs['Base Color'].default_value = (*colours[key],1)
        shader.inputs['Roughness'].default_value = .65 if key.startswith('Rubber') else .3
        shader.inputs['Metallic'].default_value = .8 if key=='Aluminum' else 0
        if key=='EmissiveBlue':
            shader.inputs['Emission Color'].default_value = (*colours[key],1)
            shader.inputs['Emission Strength'].default_value = 2
        mat.node_tree.links.new(shader.outputs['BSDF'],output.inputs['Surface'])


def render(job,directory,poses,labels):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.usd_import(filepath=str(directory/'scene.usdc'), import_visible_only=True,
                         merge_parent_xform=False, import_cameras=False, import_lights=True,
                         light_intensity_scale=.02, import_shapes=True)
    scene = bpy.context.scene
    robot_materials()
    # AssetBase collider-only panels may be invisible in the exported USD.
    # Draw the actual fixed boundary so water does not turn in empty space.
    if job['funnel_panels']:
        for obj in list(bpy.data.objects):
            ancestor = obj
            while ancestor is not None:
                if ancestor.name.startswith('Funnel_'):
                    obj.hide_render = True
                    break
                ancestor = ancestor.parent
        steel = material('Liquid outlet steel',(.43,.48,.52),.27)
        steel.node_tree.nodes['Principled BSDF'].inputs['Metallic'].default_value = .85
        for index,(center,half,rotation) in enumerate(job['funnel_panels']):
            obj = cube(f'_LiquidOutletVisual{index}',center,np.asarray(half)*2,steel)
            obj.rotation_mode = 'QUATERNION'
            obj.rotation_quaternion = (rotation[3],*rotation[:3])
            bevel = obj.modifiers.new('Outlet edges','BEVEL')
            bevel.width,bevel.segments = min(.0008,min(half)*.4),3
    requested = ['_LiquidDomain','_LiquidReceiver']
    if job['task'] != 'stir':
        requested.append('_LiquidCup')
    with bpy.data.libraries.load(str(directory/'fluid.blend'),link=False) as (_,target):
        target.objects = requested
    for obj in target.objects:
        if obj is None:
            raise ValueError('fluid cache scene lacks a required object')
        scene.collection.objects.link(obj)
        if obj.name != '_LiquidDomain':
            obj.modifiers.clear()
            obj.animation_data_clear()
            bevel = obj.modifiers.new('Polished glass edges','BEVEL')
            bevel.width,bevel.segments = .0003,3
    liquid_objects = list(target.objects)
    domain_origin = bpy.data.objects['_LiquidDomain'].location.copy()
    particle_surface = job.get('solver') == 'PBF'
    if particle_surface:
        metadata = json.loads((directory/'liquid.json').read_text())
        if not metadata.get('surface_reconstruction',{}).get('complete'):
            raise ValueError('PBF rendering requires a completed surface sequence')
        domain_origin = Vector((np.array(metadata['domain_min_m'])+metadata['domain_max_m'])/2)
        surface_scale = max(np.array(metadata['domain_max_m'])-metadata['domain_min_m'])
    shift = np.zeros((len(poses),3))
    if job['task'] != 'stir':
        shift,_ = translating_frame(poses[:,labels.index('/World/envs/env_0/AudioSpecimen')],job['fps'])
    domain = bpy.data.objects['_LiquidDomain']
    if particle_surface:
        domain.modifiers.clear()
    normals = bpy.data.node_groups.new('Liquid surface normals','GeometryNodeTree')
    normals.interface.new_socket(name='Geometry',in_out='INPUT',socket_type='NodeSocketGeometry')
    normals.interface.new_socket(name='Geometry',in_out='OUTPUT',socket_type='NodeSocketGeometry')
    source_node = normals.nodes.new('NodeGroupInput')
    target_node = normals.nodes.new('NodeGroupOutput')
    smooth_node = normals.nodes.new('GeometryNodeSetShadeSmooth')
    smooth_node.inputs['Shade Smooth'].default_value = True
    normals.links.new(source_node.outputs['Geometry'],smooth_node.inputs['Geometry'])
    normals.links.new(smooth_node.outputs['Geometry'],target_node.inputs['Geometry'])
    domain.modifiers.new('Smooth liquid normals','NODES').node_group = normals
    glass = bpy.data.materials['Liquid reference glass']
    glass.node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value = .035
    water = bpy.data.materials['Liquid reference water']
    water.node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value = .015
    absorption = water.node_tree.nodes.new('ShaderNodeVolumeAbsorption')
    absorption.inputs['Color'].default_value = (.62,.87,.96,1)
    absorption.inputs['Density'].default_value = 1.6
    water.node_tree.links.new(absorption.outputs['Volume'],water.node_tree.nodes['Material Output'].inputs['Volume'])
    for obj in bpy.data.objects:
        if obj.name.startswith(('VesselFinish','Rim_')):
            obj.hide_render = True
    camera = job['cameras'][0]
    bpy.ops.object.camera_add(location=camera['eye'])
    cam = bpy.context.object
    cam.rotation_euler = (Vector(camera['lookat'])-cam.location).to_track_quat('-Z','Y').to_euler()
    cam.data.sensor_fit = 'HORIZONTAL'
    cam.data.angle = math.radians(camera['fov_deg'])
    cam.data.clip_start = .001
    scene.camera = cam
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = job['samples']
    scene.cycles.use_denoising = True
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = .03
    scene.render.use_persistent_data = True
    scene.cycles.max_bounces,scene.cycles.transmission_bounces = 12,10
    scene.render.resolution_x,scene.render.resolution_y = camera['width'],camera['height']
    scene.render.resolution_percentage = 100
    preferences = bpy.context.preferences.addons['cycles'].preferences
    preferences.compute_device_type = 'OPTIX'
    preferences.get_devices()
    devices = [d for d in preferences.devices if d.type=='OPTIX']
    if not devices:
        raise RuntimeError('the liquid reference renderer requires an OptiX GPU')
    for device in preferences.devices:
        device.use = device.type=='OPTIX'
    scene.cycles.device = 'GPU'
    scene.cycles.denoiser = 'OPTIX'
    # Keep the source factory rig and its warm wood colour response. AgX and a
    # separate cool fill rig otherwise wash out the shared task background.
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.look = 'None'
    for obj in bpy.data.objects:
        if obj.type == 'LIGHT':
            obj.data.energy *= 2.2 if obj.name in ('Key','Fill','Edge','FrontStrip') else .55
    frames = directory/'frames'
    frames.mkdir(exist_ok=True)
    objects = {i:bpy.data.objects.get(label.split('/')[-1]) for i,label in enumerate(labels)}
    for row in range(job['frames']):
        scene.frame_set(row+1)
        if particle_surface:
            from sensetwin.envs.pour_audio.liquid_reference.pbf_surface import load_surface
            load_surface(domain,directory/'fluid-cache/mesh'/f'fluid_mesh_{row+1:04d}.bobj.gz',surface_scale)
        for obj in liquid_objects:
            if obj.name == '_LiquidDomain':
                obj.location = domain_origin + Vector(shift[row])
            elif obj.name == '_LiquidReceiver':
                obj.location = (.5,.1,.007)
            elif obj.name == '_LiquidCup':
                p = poses[row,labels.index('/World/envs/env_0/AudioSpecimen')]
                obj.matrix_world = Matrix.LocRotScale(Vector(p[:3]),Quaternion((p[6],*p[3:6])),Vector((1,1,1)))
        for i,obj in objects.items():
            if obj is None:
                continue
            p = poses[row,i]
            obj.matrix_world = Matrix.LocRotScale(Vector(p[:3]),Quaternion((p[6],*p[3:6])),Vector((1,1,1)))
        scene.render.filepath = str(frames/f'{row:06d}.png')
        bpy.ops.render.render(write_still=True)
    subprocess.run([job['ffmpeg'],'-hide_banner','-loglevel','error','-y','-framerate',str(job['fps']),
                    '-i',str(frames/'%06d.png'),'-an','-c:v','libx264','-crf','16','-preset','fast',
                    '-pix_fmt','yuv420p','-movflags','+faststart',str(directory/'video.mp4')],check=True)
    path = directory/'liquid.json'
    metadata = json.loads(path.read_text())
    metadata.update(status='rendered',video='video.mp4',render_samples=job['samples'],
                    lighting='source_USD_factory_lights',
                    light_intensity_scale={'workpiece':.044,'room':.011},
                    view_transform='Standard')
    path.write_text(json.dumps(metadata,indent=2)+'\n')


def main():
    job_path, action = sys.argv[sys.argv.index('--')+1:]
    directory = Path(job_path).resolve().parent
    job = json.loads(Path(job_path).read_text())
    if tuple(bpy.app.version) < tuple(job['blender_min_version']):
        raise RuntimeError(f'unsupported Blender version: {bpy.app.version_string}')
    data = np.load(directory/'rigid.npz')
    poses,labels = data['poses'],data['labels'].tolist()
    if poses.shape[0] != job['frames'] or not np.isfinite(poses).all():
        raise ValueError('rigid pose timeline does not match the fluid job')
    if job.get('solver') == 'PBF':
        if action in ('all','simulate'):
            raise ValueError('Run PBF simulation through tools/refine_liquid.py in the Warp environment')
        if action == 'surface':
            from sensetwin.envs.pour_audio.liquid_reference.pbf_surface import reconstruct
            reconstruct(job,directory,poses,labels)
        if action == 'render':
            render(job,directory,poses,labels)
        return
    if action in ('all','simulate'):
        simulate(job,directory,poses,labels)
    if action == 'surface' or (action == 'all' and job.get('surface') == 'volume-constrained'):
        from sensetwin.envs.pour_audio.liquid_reference.surface import reconstruct_surface
        reconstruct_surface(job,directory,poses,labels,scene_loaded=action=='all')
    if action in ('all','render'):
        render(job,directory,poses,labels)


if __name__ == '__main__':
    main()
