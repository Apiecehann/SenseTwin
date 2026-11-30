"""Summarize spontaneous contact recovery on the independent randomized layouts."""
import argparse
import csv
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED,ZipFile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def recovery_cases(test):
    from recording import read_recording
    comparisons = json.loads((test.parent/'scores-B.json').read_text())
    matched = [r for r in comparisons if Path(r['evaluation']).resolve() == test.resolve()]
    if len(matched) != 1:
        raise ValueError(f'Expected scores for exactly one evaluation at {test}')
    scored = matched[0]['results']
    scores={r['seed']:r for r in scored}
    rows=[]
    for entry in json.loads((test/'summary.json').read_text())['results']:
        folder=Path(entry['model'])
        cfg=json.loads((folder/'config.json').read_text())
        rec=read_recording(folder/'recording.rrd')
        state=rec.channels['observation/privileged.scene_state'][:,0]
        fields=rec.identity['spec']['metadata']['metric_fields']
        delta=1000*(state[:,:3]-cfg['goal_position'])
        xy=np.linalg.norm(delta[:,:2],axis=1);z=delta[:,2]
        closed=rec.channels['robot/action/gripper'][:,0,0]<0
        force=state[:,fields['support_force']]
        hits=np.flatnonzero((xy<20)&(z>=18)&(z<=24)&closed&(state[:,fields['lifted']]>.5)&(force>1))
        hit=int(hits[0]) if len(hits) else None
        up=aligned=None
        if hit is not None:
            # Require measured and commanded elevation with the gripper still closed, before any release.
            opened=np.flatnonzero(~closed[hit:])
            end=hit+int(opened[0]) if len(opened) else len(z)
            q=rec.channels['robot/action/ee_pose'][:,0,2]
            ids=np.arange(hit,end)
            clear=ids[(z[ids]>=z[hit]+4)&((q[ids]-q[hit])>=.002)&(force[ids]<.2)]
            if len(clear):
                up=int(clear[0]);after=np.arange(up,end)
                fit=after[(state[after,fields['geometry_valid']]>.5)&(z[after]<z[hit]-2)]
                if len(fit):aligned=int(fit[0])
        score=scores[entry['seed']]
        dual = (dict(online_seating=score['online_seating'], physical=score['physical']['success'],
                     final_height_mm=score['physical']['final_height_mm'],
                     final_open_ratio=score['physical']['final_open_ratio'],
                     final_clearance_mm=score['physical']['final_clearance_mm']) if 'physical' in score else {})
        rows.append(dict(**dual, seed=entry['seed'],first_panel_step=hit,unload_step=up,realigned_step=aligned,
                         seating=bool(score['seating']['success']),recovered_and_seated=bool(aligned is not None and score['seating']['success']),
                         minimum_3d_mm=score['min_3d_mm'],final_3d_mm=score['final_3d_mm']))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    args=p.parse_args();run=args.run
    rows=recovery_cases(run/'test-B')
    with (run/'recovery-B.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    data=dict(episodes=len(rows),seated=sum(r['seating'] for r in rows),panel_contact=sum(r['first_panel_step'] is not None for r in rows),
              unloaded=sum(r['unload_step'] is not None for r in rows),recovered_and_seated=sum(r['recovered_and_seated'] for r in rows))
    if 'physical' in rows[0]:
        data.update(physical=sum(r['physical'] for r in rows), online_seating=sum(r['online_seating'] for r in rows))
    (run/'recovery-B.json').write_text(json.dumps(data,indent=2))
    name = run.name.removeprefix('dinov3-ode-')
    dest=run/f'charger-{name}-results.zip'
    temp=dest.with_suffix('.partial')
    with ZipFile(temp,'w',compression=ZIP_DEFLATED) as archive:
        for name in ('scores-A.json','scores-B.json','recovery-B.json','recovery-B.csv','training-loss.png','loss.csv','test/summary.json','test-B/summary.json'):
            archive.write(run/name,name)
        for extra in ('test-replan4/summary.json', 'benchmark-selection.json'):
            if (run/extra).is_file():
                archive.write(run/extra, extra)
        for group in ('report-A','report-B'):
            for file in (run/group).rglob('*'):
                if file.is_file():archive.write(file,file.relative_to(run))
    temp.replace(dest)


if __name__=='__main__':
    main()
