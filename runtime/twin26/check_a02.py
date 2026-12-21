"""Development-only evidence on the pinned A02 migration, with no optimizer or test layouts."""
import json
from collections import Counter
import h5py
import numpy as np
from torch.utils.data import DataLoader, Subset
from sensetwin.learning.twin26.dataset_protocol import Twin26WindowDataset
import torch
import a02_index as a02
from inputs import Episode, _config, recipe
from paths import A02_ROOT, file_sha256, sealed_codes
from parity import run, FrozenRGB


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError('Invalid A02 data accepted')


def check_reader(path, group, ep, goal):
    data = Twin26WindowDataset(path,history_steps=60,require_track_modalities=True)
    n = len(ep.state)
    if len(data)!=n:
        raise ValueError('Missing reset or last action')
    indices = [0,1,2,3,n//2,n-3,n-2,n-1]
    batch = next(iter(DataLoader(Subset(data,indices),batch_size=8)))
    if (batch['goal_onehot'].tolist()!=[list(np.eye(4)[int(goal)-1])]*8
            or batch['modality_mask'].tolist()!=[[0.,0.,1.]]*8
            or not torch.isfinite(batch['actions']).all()):
        raise ValueError('Wrong public goal or actions')
    a = data.episodes[0]
    np.testing.assert_array_equal(a['state'],ep.state.numpy())
    np.testing.assert_array_equal(a['action'],ep.action.numpy())
    np.testing.assert_array_equal(batch['actions'][:,0].numpy(),a['action'][indices])
    for key in ('scene','wrist','audio:mic','audio:pcm48k','audio:pitch_narrow'):
        camera = key in ('scene','wrist')
        values = a['images'][key] if camera else a['audio_mel' if key=='audio:mic' else key]
        stored = group['observation.images.'+key if camera else 'observation.sensors/'+key+'/values']
        np.testing.assert_array_equal(values[0],group['reset'][key][()])
        np.testing.assert_array_equal(values[1:],stored[:-1])
    if not (batch['audio:pitch_narrow'][0]==-16).all():
        raise ValueError('Incorrect Audio48 silence')


def main():
    if 'A02' not in sealed_codes():
        reject(lambda:recipe('A02'))
    rows = a02.preview(A02_ROOT,file_sha256)
    torch.manual_seed(209)
    rgb = FrozenRGB('dino').cuda()
    counts = Counter()
    frames = 0
    results = []
    for path,row in rows.items():
        if file_sha256(path)!=row['current']:
            raise ValueError('Changed A02 recording '+str(path))
        cfg = _config('A02',a02.PREVIEW)
        with h5py.File(path,'r') as f:
            g = f['episode_0000']
            ep = Episode(g,cfg)
            goal = cfg['goals'][ep.goal]
            if len(f)!=1 or len(ep.state)!=row['frames'] or int(goal)!=row['goal']:
                raise ValueError('A02 migration mismatch')
            meta = json.loads(g.attrs['meta'])
            manifest = json.loads(f.attrs['manifest'])
            for bad in (dict(meta,goal='4'),dict(meta,goal_onehot=[0,0,0,1]),dict(meta,instruction='')):
                reject(lambda:a02.check_metadata(manifest,bad,goal))
            reject(lambda:a02.check_metadata(dict(manifest,sim2real_contract={'collection_split':'test'}),meta,goal))
            check_reader(path,g,ep,goal)
            if not counts[goal]:
                for fuse in (False,True):
                    config = _config('A02',a02.PREVIEW,extra=None if fuse else [])
                    with torch.no_grad():
                        metrics = run('A02',g,rgb,None,fuse,True,cfg=config)
                    results.append(dict(goal=goal,seed=row['seed'],fusion=fuse,max_abs=metrics))
            counts[goal] += 1
            frames += len(ep.state)
    if counts!={'1':5,'2':5,'3':4} or frames!=8086:
        raise ValueError('Unexpected migration snapshot')
    print(json.dumps(dict(protocol=a02.PROTOCOL,preview_only=True,optimized=False,
                          frames=frames,reader_batches=len(rows),batch_size=8,counts=counts,negative_tests=4*len(rows),parity=results)))


if __name__=='__main__':
    main()
