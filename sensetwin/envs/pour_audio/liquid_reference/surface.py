"""Volume-constrained display meshes, not solver conservation evidence (tasks §22.2)."""
from pathlib import Path
import ctypes
import gc
import gzip
import json
import re
import struct
import types
import numpy as np
from sensetwin.envs.pour_audio.liquid_reference.boundary import rotation_matrix
from sensetwin.envs.pour_audio.liquid_reference.motion import translating_frame


def mesh_volume(path, scale):
    with gzip.open(path, 'rb') as stream:
        count = struct.unpack('<i', stream.read(4))[0]
        points = np.frombuffer(stream.read(count*12), dtype='<f4').reshape(-1,3).astype(float)
        normals = struct.unpack('<i', stream.read(4))[0]
        stream.read(normals*12)
        count = struct.unpack('<i', stream.read(4))[0]
        faces = np.frombuffer(stream.read(count*12), dtype='<i4').reshape(-1,3)
    if not np.isfinite(points).all():
        raise ValueError('Nonfinite display mesh')
    a,b,c = (points[faces[:,i]] for i in range(3))
    return abs(np.einsum('ij,ij->i',a,np.cross(b,c)).sum()/6)*scale**3


def fit_isovalue(measure, target, lower=-.4, upper=1.5, tolerance=.001):
    """Fit a decreasing surface-volume function within a bounded mesh-cell offset."""
    if not np.isfinite(target) or target <= 0:
        raise ValueError('Surface target volume must be positive and finite')
    low_volume, high_volume = measure(lower), measure(upper)
    if not (np.isfinite([low_volume,high_volume]).all() and low_volume >= target >= high_volume):
        raise ValueError('Nominal water volume cannot be fitted within the permitted surface displacement')
    for _ in range(16):
        offset = (lower+upper)/2
        volume = measure(offset)
        if not np.isfinite(volume):
            raise ValueError('Nonfinite surface volume')
        if abs(volume-target) <= tolerance*target:
            return offset,volume
        if volume > target:
            lower = offset
        else:
            upper = offset
    raise RuntimeError('Surface volume fit did not converge')


def active_particles(path):
    raw = gzip.open(path,'rb').read()
    if raw[:4] != b'PB02' or struct.unpack('<i',raw[24:28])[0] != 16:
        raise ValueError('Expected Mantaflow PB02 particles with 16-byte records')
    count = struct.unpack('<i',raw[4:8])[0]
    values = np.frombuffer(raw,offset=len(raw)-count*16,
                          dtype=np.dtype([('position','<f4',3),('flags','<i4')]))
    # Blender 5.1 particle.h: PNEW=1, PDELETE=1<<10, PINVALID=1<<30.
    if (values['flags'] & (1<<30)).any():
        raise ValueError('Invalid particles in the native cache')
    points = values['position'][(values['flags'] & (1<<10)) == 0].astype(float)
    if not len(points) or not np.isfinite(points).all():
        raise ValueError('Native active particles must be nonempty and finite')
    return points


def _mesh_scope(latest=False):
    found = {}
    for module in gc.get_objects():
        if isinstance(module,types.ModuleType):
            for key,value in list(vars(module).items()):
                match = re.fullmatch(r'liquid_step_mesh_(\d+)',key)
                if match and callable(value):
                    found[match.group(1)] = value.__globals__
    if latest and found:
        # Blender keeps functions from freed bake solvers in its module globals.
        sid = max(found,key=int)
        return sid,found[sid]
    if len(found) != 1:
        raise RuntimeError(f'Expected exactly one initialized native liquid mesh solver; found {list(found)}')
    return next(iter(found.items()))


def initialize_particle_mesher(directory, lo, hi, voxel_m):
    """Initialize only the mesher; bootstrap FLIP states are discarded (§22.3)."""
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    directory = Path(directory).resolve()
    # Integer cell extents avoid a half-cell translation in a noncubic domain.
    lo,hi = np.floor(np.asarray(lo)/voxel_m)*voxel_m,np.ceil(np.asarray(hi)/voxel_m)*voxel_m
    scene = bpy.context.scene
    scene.render.fps = 30
    scene.frame_start = scene.frame_end = 1
    bpy.ops.mesh.primitive_cube_add(size=1,location=(lo+hi)/2)
    domain = bpy.context.object
    domain.dimensions = hi-lo
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    modifier = domain.modifiers.new('Meshing grid','FLUID')
    modifier.fluid_type = 'DOMAIN'
    settings = modifier.domain_settings
    settings.domain_type = 'LIQUID'
    settings.resolution_max = int(round(max(hi-lo)/voxel_m))
    settings.use_mesh = True
    settings.mesh_scale = 2
    settings.mesh_particle_radius = 1.5
    settings.mesh_smoothen_pos = settings.mesh_smoothen_neg = 2
    settings.cache_type = 'ALL'
    cache = directory/'surface-bootstrap'
    settings.cache_directory = str(cache)
    settings.cache_frame_start = settings.cache_frame_end = 1
    settings.cache_data_format,settings.cache_mesh_format = 'UNI','BOBJECT'
    bpy.ops.mesh.primitive_cube_add(size=voxel_m*3,location=(lo+hi)/2)
    flow = bpy.context.object.modifiers.new('Mesher initialization','FLUID')
    flow.fluid_type = 'FLOW'
    flow.flow_settings.flow_type = 'LIQUID'
    flow.flow_settings.flow_behavior = 'GEOMETRY'
    bpy.ops.object.select_all(action='DESELECT')
    domain.select_set(True)
    bpy.context.view_layer.objects.active = domain
    bpy.ops.wm.save_as_mainfile(filepath=str(directory/'surface-bootstrap.blend'))
    bpy.ops.fluid.bake_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(directory/'surface-bootstrap.blend'))
    header = bytearray(gzip.open(cache/'data/pp_0001.uni','rb').read()[:292])
    dimensions = np.array(struct.unpack('<3i',header[8:20]))
    spacing = float(max(hi-lo))/settings.resolution_max
    grid_origin = (lo+hi)/2-dimensions*spacing/2
    # Baking frees the solver. Loading the cached domain initializes its mesher.
    bpy.ops.wm.open_mainfile(filepath=str(directory/'surface-bootstrap.blend'))
    bpy.context.scene.frame_set(1)
    domain = next(obj for obj in bpy.data.objects if any(
        modifier.type == 'FLUID' and modifier.fluid_type == 'DOMAIN' for modifier in obj.modifiers))
    evaluated = domain.evaluated_get(bpy.context.evaluated_depsgraph_get())
    evaluated.to_mesh()
    evaluated.to_mesh_clear()
    return lo,hi,spacing,grid_origin,header,_mesh_scope(latest=True)


def reconstruct_surface(job, directory, poses, labels, scene_loaded=False):
    directory = Path(directory)
    status = directory/'liquid.json'
    metadata = json.loads(status.read_text())
    if metadata.get('surface_reconstruction',{}).get('complete'):
        return
    if metadata['status'] not in ('simulated','rendered','reconstructing_surface'):
        raise ValueError('Surface reconstruction requires a completed native simulation')
    if metadata['source_recording_sha256'] != job['source_recording_sha256']:
        raise ValueError('Surface cache does not match the source recording')
    particles = directory/'fluid-cache/data'
    meshes = directory/'fluid-cache/mesh'
    frames = range(1,job['frames']+1)
    if any(not (particles/f'pp_{frame:04d}.uni').is_file() for frame in frames):
        raise ValueError('Surface reconstruction requires a complete native particle sequence')
    marker_counts = None
    if metadata['particle_min'] == 0 and metadata['particle_band_width'] == 0:
        marker_counts = [len(active_particles(particles/f'pp_{frame:04d}.uni')) for frame in frames]
        if max(marker_counts) > marker_counts[0] or min(marker_counts) < .99*marker_counts[0]:
            raise ValueError('Fixed-marker simulation added particles or lost over one percent')
    lo,hi = np.array(metadata['domain_min_m']),np.array(metadata['domain_max_m'])
    scale,dx = max(hi-lo),metadata['voxel_m']
    target = metadata['initial_nominal_volume_m3']
    audit_path = directory/'native-mesh-volumes.json'
    if metadata['status'] != 'reconstructing_surface':
        audit = [mesh_volume(meshes/f'fluid_mesh_{frame:04d}.bobj.gz',scale) for frame in frames]
        audit_path.write_text(json.dumps(audit)+'\n')
    else:
        audit = json.loads(audit_path.read_text())
    metadata['status'] = 'reconstructing_surface'
    status.write_text(json.dumps(metadata,indent=2)+'\n')
    import bpy
    if not scene_loaded:
        bpy.ops.wm.open_mainfile(filepath=str(directory/'fluid.blend'))
    bpy.context.scene.frame_set(1)
    domain = bpy.data.objects['_LiquidDomain']
    evaluated = domain.evaluated_get(bpy.context.evaluated_depsgraph_get())
    evaluated.to_mesh()
    evaluated.to_mesh_clear()
    sid,scope = _mesh_scope()
    surface,mesh = scope[f'phi_sm{sid}'],scope[f'mesh_sm{sid}']
    dims = (surface.getSizeZ(),surface.getSizeY(),surface.getSizeX())
    values = np.ctypeslib.as_array((ctypes.c_float*int(np.prod(dims))).from_address(
        int(surface.getDataPointer(),0))).reshape(dims)
    source = poses[:,labels.index('/World/envs/env_0/AudioSpecimen')]
    shift = translating_frame(source,job['fps'])[0] if metadata['computational_frame']=='vessel_translation' else np.zeros((len(source),3))
    tilted = np.flatnonzero(1-2*(source[:,3]**2+source[:,4]**2)<np.cos(.8))
    contained_until = int(tilted[0])+1 if len(tilted) else len(source)+1
    records = []
    working = directory/'surface-working.bobj.gz'
    for frame in frames:
        path = particles/f'pp_{frame:04d}.uni'
        local = active_particles(path)*dx+lo
        world = local+shift[frame-1]
        margin = float(np.minimum(local-lo,hi-local).min())
        if margin <= 0:
            raise ValueError(f'Native particles escaped the domain at frame {frame}')
        side = floor = 0.
        if job['task'] != 'stir' and (frame < contained_until or job['task']=='slosh'):
            cup = (world-source[frame-1,:3])@rotation_matrix(source[frame-1,3:])
            side = float(np.maximum(abs(cup[:,:2])-.025,0).max())
            floor = float(max(0,-.037-cup[:,2].min()))
            if max(side,floor) >= .001:
                raise ValueError(f'Native particle containment failed at frame {frame}: {side}, {floor}')
        scope[f'pp_s{sid}'].load(str(path))
        # This is a separate presentation stage; the simulation and particle files are untouched.
        scope[f'phi_s{sid}'].setConst(9999)
        scope[f'liquid_step_mesh_{sid}']()
        baseline = values.copy()
        mesh.save(str(working))
        raw_volume = mesh_volume(working,scale)

        def measure(offset):
            values[:] = baseline+offset
            surface.createMesh(mesh)
            mesh.save(str(working))
            return mesh_volume(working,scale)

        offset,volume = fit_isovalue(measure,target)
        (meshes/f'fluid_mesh_{frame:04d}.bobj.gz').write_bytes(working.read_bytes())
        received = ((abs(world[:,0]-.5)<.087)&(abs(world[:,1]-.1)<.087)&
                    (world[:,2]>.007)&(world[:,2]<.084)).mean()
        records.append(dict(frame=frame,native_volume_m3=audit[frame-1],
            particle_surface_volume_m3=raw_volume,display_volume_m3=volume,
            isovalue_offset_m=offset*dx/metadata['mesh_scale'],particles=len(world),
            domain_margin_m=margin,cup_side_excess_m=side,cup_floor_excess_m=floor,
            received_particle_fraction=float(received)))
        if frame%30==0:
            print(f'Surface {frame}/{job["frames"]}; offset {records[-1]["isovalue_offset_m"]*1000:.3f} mm',flush=True)
    working.unlink()
    (directory/'surface-audit.json').write_text(json.dumps(records,indent=2)+'\n')
    first = audit[0]
    summary = dict(method='particle_levelset_with_nominal_volume_constraint',complete=True,
        presentation_only=True,solver_volume_conservation_certified=False,
        target_volume_m3=target,native_volume_min_m3=min(audit),native_volume_max_m3=max(audit),
        native_mesh_volume_check_passed=min(audit)>.9*first and max(audit)<1.1*first,
        max_absolute_isovalue_offset_m=max(abs(r['isovalue_offset_m']) for r in records),
        particle_checks_passed=True,initial_active_particles=records[0]['particles'],
        min_particle_domain_margin_m=min(r['domain_margin_m'] for r in records),
        max_particle_cup_side_excess_m=max(r['cup_side_excess_m'] for r in records),
        max_particle_cup_floor_excess_m=max(r['cup_floor_excess_m'] for r in records),
        final_received_particle_fraction=records[-1]['received_particle_fraction'])
    if marker_counts is not None:
        summary.update(marker_count_initial=marker_counts[0],marker_count_min=min(marker_counts),
                       marker_count_max=max(marker_counts),marker_retention_checked=True)
    metadata.update(status='surface_reconstructed',surface_reconstruction=summary)
    status.write_text(json.dumps(metadata,indent=2)+'\n')
    job['surface'] = 'volume-constrained'
    (directory/'job.json').write_text(json.dumps(job,indent=2)+'\n')
