"""Durable 30 Hz collection. Admit only complete matched groups. Persist each attempt."""
from pathlib import Path
import sys,os,shutil,csv,json,time,ast,subprocess as sp,traceback,fcntl
import numpy as np
root=Path(__file__).resolve().parent
os.chdir(root)
def read(f):return Path(f).read_text(encoding='utf8')
def load(f):return json.loads(read(f))
def write(f,x):
    f.parent.mkdir(exist_ok=True,parents=True)
    tmp=f.with_suffix('.part')
    tmp.write_text(json.dumps(x,indent=1,allow_nan=False,default=lambda a:a.tolist()))
    tmp.replace(f)
def compact(t):return 'D%02d'%t
def path(t,i):return root/'admit'/compact(t)/f'{i:03}.json'
plan=load('plan.json')
cases={r['run']:r for r in csv.DictReader(open('d06plan.csv'))}
def key(t,i,a):
    v=plan[compact(t)][i]
    return (v['keys'] if t==2 else v)[a]
def cupdir(i,a):
    if i<4 and a==0:return 'cups000'
    return f'cups_{i:03}a{a}'
def dirs(t,i,a):
    k=key(t,i,a)
    ds={1:['D01/'+k+b for b in '01'],2:[cupdir(i,a)+'/'+k],3:['D03/'+x+k for x in ['lower','upper']],4:['D04/level-'+k+'-'+x for x in ['left','right']],6:['D06/'+k]}
    return [root/n for n in ds[t]]
def complete(t,i,a):
    return all((p/'pilot.npz').is_file() and (p/'result.json' if t!=2 else p.parent/(p.name+'-seat.json')).is_file() for p in dirs(t,i,a))
def command(t,i,a):
    k=key(t,i,a)
    return {1:['paint_collect.py','D01',k+'0',k+'1'],2:['D02.py',cupdir(i,a),str(plan['D02'][i]['height']) if t==2 else '',k],
       3:['D03.py',k,str(root/'shelf')],4:['D04.py',k,'level','left','right'],6:['D06.py',k]}[t]
def evaluate(t,i,a):
    paths=dirs(t,i,a)
    k=key(t,i,a)
    if t==2:
        import audit02
        d=audit02.inspect(paths[0].parent/(k+'-seat.npz'),plan['D02'][i]['height'])
        results=[dict(accepted=bool(d['clean'] and d['threaded_throughout']),**d)]
    elif t==1:
        results=[]
        for p in paths:
            d=load(p/'result.json');m=d['metrics']
            assert d['row']==load('paint.json')[p.name]
            results.append(dict(accepted=bool(d['passed'] and not m['bad'] and m['xy_mm']<10),**d))
    elif t==3:
        sys.path.insert(0,str(root.parent/'d03_y10_2BoQ9Uds'))
        import audit
        res=audit.inspect_pair(root/'D03',k,load('pairs.json')[k])
        results=[dict(accepted=bool(d['passed'] and d['clean'] and not d['wrong_pass'] and not d['before_push_pass']),**d) for d in res]
    elif t==4:
        import audit04
        results=[]
        for p in paths:
            d=load(p/'result.json')
            with np.load(p/'motion.npz') as z:m=audit04.review(z,load(p/'scene.json'),d['row']['target'])
            results.append(dict(accepted=bool(d['success'] and m['clean'] and not m['opposite_geometry']),extra=m,**d))
    elif t==6:
        sys.path.insert(0,str(root/'kit/review3d/D06/single'))
        import validate as val
        val.HERE=root/'D06'
        assign={n.targets[0].id:n.value for n in ast.parse(read('single.py')).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)}
        val.PARK=np.array([ast.literal_eval(assign['PARK_X'])[0],ast.literal_eval(assign['PARK_Y'])])*1000
        d=val.inspect(k)
        x,y=val.layout_error(k,cases[k])
        d.update(initial_xy_mm=x,initial_yaw_deg=y,accepted=bool(d['accepted'] and x<=1 and y<=1))
        results=[d]
    if len(paths)==2:
        rows=[load(p/'result.json')['row'] for p in paths]
        assert len({v['target'] for v in rows})==2 and rows[0]['poses']==rows[1]['poses'] and rows[0]['seed']==rows[1]['seed']
    assert len(results)==len(paths)
    return dict(task=compact(t),slot=i,key=k,attempt=a,accepted=all(x['accepted'] for x in results),results=results,paths=[str(p.relative_to(root)) for p in paths])
