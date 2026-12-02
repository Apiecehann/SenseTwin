"""PBF display mesh and Blender adapter; see tasks §22.3."""
from pathlib import Path
import ctypes, gzip, json, struct, time
import numpy as np
from sensetwin.envs.pour_audio.liquid_reference.surface import fit_isovalue, initialize_particle_mesher, mesh_volume
from sensetwin.envs.pour_audio.liquid_reference.motion import translating_frame


def reconstruct(job,directory,poses,labels):
    import bpy
    from sensetwin.envs.pour_audio.liquid_reference.blender import simulate
    directory=Path(directory)
    if (directory/'fluid.blend').is_symlink():
        raise ValueError('Reconstruction needs an owned output scene, not a linked source scene')
    audit=json.loads((directory/'audit.json').read_text())
    if audit['status']!='particles_simulated' or len(audit['frames'])!=job['frames']:
        raise ValueError('Meshing requires a complete PBF particle sequence')
    source=poses[:,labels.index('/World/envs/env_0/AudioSpecimen')]
    if not np.array_equal(np.load(directory/'source.npy'),source):
        raise ValueError('PBF particles do not match the requested rigid trajectory')
    # Save the glass geometry for the common renderer; no FLIP bake is needed.
    simulate(job,directory,poses,labels,initialize_only=True)
    meta=json.loads((directory/'liquid.json').read_text())
    for key in ('flip_ratio','particle_min','particle_max','particle_number','particle_band_width','cfl',
                'collision_surface_voxels','collision_subframes'):
        meta.pop(key,None)
    meta.update(solver='PBF',status='particles_simulated',frames=job['frames'],
        particle_count=audit['particles'],particle_spacing_m=(audit['volume_m3']/audit['particles'])**(1/3),
        particle_mass_kg=audit['volume_m3']*998/audit['particles'],total_water_mass_kg=audit['volume_m3']*998,
        initial_nominal_volume_m3=audit['volume_m3'],min_substeps=32,max_substeps=32,density_iterations=4,
        particle_coordinate_frame='world',surface_coordinate_frame='vessel_translation',
        collision_model='swept_sphere_box_and_table',contact_radius_m=(audit['volume_m3']/audit['particles'])**(1/3)/2,
        simulation_seconds=audit['seconds'],note=job['note'])
    shift=translating_frame(source,job['fps'])[0]
    lo,hi=np.array(meta['domain_min_m']),np.array(meta['domain_max_m'])
    dx=job['voxel_mm']/1000
    for index in range(job['frames']):
        points=np.load(directory/f'particles/{index+1:04d}.npz')['points']-shift[index]
        if len(points)!=audit['particles'] or not np.isfinite(points).all():
            raise ValueError(f'Invalid PBF particle frame {index+1}')
        lo=np.minimum(lo,points.min(0)-dx*2)
        hi=np.maximum(hi,points.max(0)+dx*2)
    frames=range(1,job['frames']+1)
    out=directory/'fluid-cache/mesh'
    out.mkdir(parents=True,exist_ok=True)
    lo,hi,dx,grid_origin,header,(sid,scope)=initialize_particle_mesher(directory,lo,hi,dx)
    surface,mesh=scope[f'phi_sm{sid}'],scope[f'mesh_sm{sid}']
    scale=max(hi-lo)
    meta.update(domain_min_m=lo.tolist(),domain_max_m=hi.tolist(),voxel_m=dx,mesh_grid_origin_m=grid_origin.tolist(),resolution=round(scale/dx))
    (directory/'liquid.json').write_text(json.dumps(meta,indent=2)+'\n')
    dims=(surface.getSizeZ(),surface.getSizeY(),surface.getSizeX())
    values=np.ctypeslib.as_array((ctypes.c_float*int(np.prod(dims))).from_address(int(surface.getDataPointer(),0))).reshape(dims)
    header[4:8]=struct.pack('<i',audit['particles'])
    working=directory/'surface-working.bobj.gz';pointfile=directory/'surface-particles.uni'
    records=[];started=time.monotonic()
    for frame in frames:
        world=np.load(directory/f'particles/{frame:04d}.npz')['points']
        assert len(world)==audit['particles'] and np.isfinite(world).all()
        local=world-shift[frame-1];margin=float(np.minimum(local-lo,hi-local).min());assert margin>0,(frame,margin)
        data=np.zeros(len(world),dtype=[('p','<f4',3),('flags','<i4')]);data['p']=(local-grid_origin)/dx
        with gzip.open(pointfile,'wb') as stream:stream.write(header);stream.write(data.tobytes())
        scope[f'pp_s{sid}'].load(str(pointfile));scope[f'phi_s{sid}'].setConst(9999)
        scope[f'liquid_step_mesh_{sid}']();baseline=values.copy();mesh.save(str(working));raw=mesh_volume(working,scale)
        def measure(offset):
            values[:]=baseline+offset;surface.createMesh(mesh);mesh.save(str(working));return mesh_volume(working,scale)
        offset,volume=fit_isovalue(measure,audit['volume_m3'])
        name=f'fluid_mesh_{frame:04d}.bobj.gz'
        (out/name).write_bytes(working.read_bytes())
        records.append(dict(frame=frame,raw_volume_m3=raw,display_volume_m3=volume,isovalue_offset_m=offset*dx/2,
                            domain_margin_m=margin,received_particle_fraction=audit['frames'][frame-1]['received']))
        if frame%30==0:print('PBF surface',frame,'raw_ml',raw*1e6,'offset_mm',offset*dx/2*1000,'seconds',round(time.monotonic()-started,1),flush=True)
    tilted=np.flatnonzero(1-2*(source[:,3]**2+source[:,4]**2)<np.cos(.8));until=int(tilted[0]) if len(tilted) else len(source)
    side=max(r['side_m'] for r in audit['frames'][:until]);floor=max(r['floor_m'] for r in audit['frames'][:until])
    assert side<.001 and floor<.001
    summary=dict(method='PBF_particles_with_volume_constrained_levelset',complete=True,presentation_only=True,
        solver_volume_conservation_certified=False,particle_mass_conservation_checked=True,particle_checks_passed=True,
        initial_active_particles=audit['particles'],marker_count_initial=audit['particles'],marker_count_min=audit['particles'],marker_count_max=audit['particles'],
        marker_retention_checked=True,target_volume_m3=audit['volume_m3'],
        native_volume_min_m3=min(r['raw_volume_m3'] for r in records),native_volume_max_m3=max(r['raw_volume_m3'] for r in records),
        native_mesh_volume_check_passed=all(.9<r['raw_volume_m3']/records[0]['raw_volume_m3']<1.1 for r in records),
        max_absolute_isovalue_offset_m=max(abs(r['isovalue_offset_m']) for r in records),
        min_particle_domain_margin_m=min(r['domain_margin_m'] for r in records),
        max_particle_cup_side_excess_m=side,max_particle_cup_floor_excess_m=floor,
        final_received_particle_fraction=audit['frames'][-1]['received'])
    meta.update(status='surface_reconstructed',surface_reconstruction=summary)
    (directory/'surface-audit.json').write_text(json.dumps(records,indent=2)+'\n')
    (directory/'liquid.json').write_text(json.dumps(meta,indent=2)+'\n')
    working.unlink();pointfile.unlink()


def load_surface(domain,path,scale):
    import bpy
    with gzip.open(path,'rb') as stream:
        count=struct.unpack('<i',stream.read(4))[0]
        vertices=np.frombuffer(stream.read(count*12),dtype='<f4').reshape(-1,3)*scale
        normals=struct.unpack('<i',stream.read(4))[0]
        stream.read(normals*12)
        count=struct.unpack('<i',stream.read(4))[0]
        faces=np.frombuffer(stream.read(count*12),dtype='<i4').reshape(-1,3)
    mesh=bpy.data.meshes.new('PBF water surface')
    mesh.from_pydata(vertices.tolist(),[],faces.tolist())
    mesh.update()
    mesh.materials.append(bpy.data.materials['Liquid reference water'])
    previous=domain.data
    domain.data=mesh
    if previous.users==0:
        bpy.data.meshes.remove(previous)
