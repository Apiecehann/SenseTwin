"""Audit contact recovery episodes and assemble labelled expert data without loading their images into RAM."""
import argparse
import csv
import json
from pathlib import Path
import sys
import h5py
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def audit_attempt(folder):
    from recording import read_recording
    if (folder/'renderer-startup.json').exists():
        raise ValueError('ovrtx startup ended before first frame')
    meta=json.loads((folder/'collection.json').read_text())
    runs=list((folder/'runs').rglob('summary.json'))
    if len(runs)!=1:
        raise ValueError('Expected one completed episode summary')
    run=runs[0].parent
    summary=json.loads(runs[0].read_text())
    if 'error' in summary:
        raise ValueError('Runner error: '+str(summary['error']))
    if summary.get('successes')!=1:
        raise ValueError('Expert did not achieve online seating')
    cfg=json.loads((run/'config.json').read_text())
    if not cfg['charger_success_by_seating']:
        raise ValueError('Collection requires the seating predicate')
    sources=list(run.rglob('franka_panda.h5'))
    if len(sources)!=1:
        raise ValueError('Expected exactly one exported expert HDF5')
    rec=read_recording(run/'recording.rrd')
    with (folder/'actions.csv').open() as fh:
        labels=list(csv.DictReader(fh))
    with h5py.File(sources[0]) as src:
        group=src['episode_0000']
        if not json.loads(group.attrs['meta'])['success']:
            raise ValueError('HDF5 and online seating disagree')
        actions=group['action'][:]
        n=len(actions)
        keys={b['name']:b['offset'] for b in json.loads(src.attrs['manifest'])['state']['blocks']}
        col=keys['privileged.scene_state']
        pose=group['observation.state'][:,col:col+7]
        g=group['action'][:,-1]
        np.testing.assert_allclose(group['action'][:,:7],rec.channels['robot/action/joint_targets'][:,0],atol=1e-6,rtol=0)
        # Rerun reads the recorded float32 scalars as float64; the live controller subtracts in float32.
        measured=rec.channels['robot/state/joint_position'][:,0].astype(np.float32)
        applied=rec.channels['robot/action/joint_targets'][:,0].astype(np.float32)
        online_residual=np.zeros_like(measured)
        online_residual[1:]=applied[:-1]-measured[1:]
        offline_residual=np.zeros_like(measured)
        offline_residual[1:]=group['action'][:-1,:7]-group['observation.state'][1:,:7]
        np.testing.assert_array_equal(offline_residual,online_residual)
    if n!=len(labels) or n!=rec.rows:
        raise ValueError(f'Action label, recording and export lengths differ: {len(labels)}, {rec.rows}, {n}')
    np.testing.assert_allclose([[float(row['plug_'+c]) for c in 'xyz'] for row in labels],pose[:,:3],atol=2e-6,rtol=0)
    np.testing.assert_allclose([float(row['gripper']) for row in labels],g,atol=1e-6,rtol=0)
    labels_array=np.array([r['label'] for r in labels])
    mask=np.isin(labels_array,['recovery','expert'])
    force=np.array([float(r['force_N']) for r in labels])
    xy=np.linalg.norm(pose[:,:2]-cfg['goal_position'][:2],axis=1)*1000
    dz=(pose[:,2]-cfg['goal_position'][2])*1000
    ee=rec.channels['robot/state/ee_pose'][:,0]
    wrist=Rotation.from_quat(ee[:,3:])
    relative=wrist.inv().apply(pose[:,:3]-ee[:,:3])
    rotation=wrist.inv()*Rotation.from_quat(pose[:,3:7])
    counts=np.array([int(r['touches']) for r in labels])
    switch=np.flatnonzero(np.diff(np.r_[0,counts])>0)
    funnel = meta['kind'].endswith('_funnel')
    required={'direct':0,'probe':1,'double':2,'takeover':1}[meta['kind'].removesuffix('_funnel')]
    if len(switch)!=required or not mask.any():
        raise ValueError(f'Expected {required} recovery transitions, observed {len(switch)}')
    diagnostics=[]
    for number,stop in enumerate(switch):
        start=stop
        while start>0 and int(labels[start-1]['contact_age'])>0:
            start-=1
        end=int(switch[number+1]) if number+1<len(switch) else n
        clearance_mm = float(labels[stop]['entry_dz'])*1000-.5 if funnel else 29.3
        clearance=np.flatnonzero((dz[stop:end]>=clearance_mm)&(force[stop:end]<.2)&(g[stop:end]<0))
        slip=1000*np.linalg.norm(relative[start:stop+1]-relative[start],axis=1)
        angle=np.rad2deg((rotation[start].inv()*rotation[start:stop+1]).magnitude())
        event=dict(contact_row=int(start),unload_row=int(stop),first_clearance_row=int(stop+clearance[0]) if len(clearance) else None,
                   xy_mm=float(xy[start]),contact_force_N=float(force[start]),extra_down_steps=int(stop-start),
                   max_press_slip_mm=float(slip.max()),max_press_rotation_deg=float(angle.max()))
        if not(18<=dz[start]<=24 and force[start]>1 and len(clearance) and (3 if funnel else 0)<=stop-start<=5):
            raise ValueError(f'Contact/unload/clearance contract failed: {event}')
        if slip.max()>=.6 or angle.max()>=.3:
            raise ValueError(f'Probe exceeded grasp displacement/rotation limits: {event}')
        diagnostics.append(event)
    extra = {}
    if funnel:
        from tools.charger_funnel_audit import validate_funnel
        mask, extra['funnel'] = validate_funnel(labels, actions, xy, dz, diagnostics)
    return dict(**extra, seed=meta['seed'],kind=meta['kind'],frames=n,supervised_frames=int(mask.sum()),
                task=str((folder/'task.yml').resolve()),original=str(sources[0].resolve()),recording=str((run/'recording.rrd').resolve()),
                trace=str((folder/'actions.csv').resolve()),events=diagnostics)


def merge(entries, root, *, required_counts=None):
    counts={k:sum(r['kind']==k for r in entries) for k in (required_counts or ('direct','probe','double','takeover'))}
    if required_counts and (counts != required_counts or len(entries) != sum(required_counts.values())):
        raise ValueError(f'Incomplete collection: {counts}')
    if not required_counts and (len(entries)!=100 or counts['direct']!=30 or counts['double']!=15 or counts['takeover']<1):
        raise ValueError(f'Incomplete 30/70 collection: {counts}')
    if len({r['seed'] for r in entries})!=len(entries):
        raise ValueError('Duplicate seeds in accepted data')
    dataset=root/'dataset';dataset.mkdir(exist_ok=True)
    final=dataset/'franka_panda.h5'
    if final.exists():
        raise FileExistsError(final)
    with h5py.File(final.with_suffix('.partial'),'w') as dst:
        manifest=None
        for i,r in enumerate(entries):
            with h5py.File(r['original']) as src:
                m=json.loads(src.attrs['manifest'])
                if manifest is None: manifest=m
                if any(m[k]!=manifest[k] for k in ('fps','state','action','space','representation')):
                    raise ValueError('Incompatible HDF5 channels')
                key=f'episode_{i:04d}';src.copy('episode_0000',dst,name=key)
                grp=dst[key];meta=json.loads(grp.attrs['meta']);grp.attrs['meta']=json.dumps(dict(meta,index=i))
            if required_counts:
                continue  # Funnel labels are stored in their signed sidecar.
            with Path(r['trace']).open() as fh:
                labels=[row['label'] for row in csv.DictReader(fh)]
            mask=np.isin(labels,['expert','recovery']);assert int(mask.sum())==r['supervised_frames']
            grp.create_dataset('supervised_action',data=mask)
            grp.create_dataset('recovery_action',data=np.array(labels)=='recovery')
        total=sum(r['frames'] for r in entries)
        manifest.update(num_frames=total,num_episodes=len(entries))
        manifest['source']['merged_sources']=[r['original'] for r in entries]
        encoded=json.dumps(manifest,sort_keys=True)
        dst.attrs['manifest']=encoded;dst.create_group('meta').attrs['manifest']=encoded
    final.with_suffix('.partial').replace(final)
    (root/'audit.json').write_text(json.dumps(dict(episodes=entries,total_frames=total,counts=counts),indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path,help='Completed attempt with a recording and HDF5 export')
    args=p.parse_args()
    row=audit_attempt(args.folder)
    (args.folder/'accepted.json').write_text(json.dumps(row,indent=2))
    print(row)


if __name__ == '__main__':
    main()
