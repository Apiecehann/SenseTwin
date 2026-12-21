"""Negative controls and fresh replay with HDF5 and legacy feature reads denied."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import h5py
from deployment import load_policy
from task_cache import save_json, load, require
from verify_group import verify_group


def must_fail(fn, message):
    try:
        fn()
    except ValueError as err:
        if message in str(err):
            return
        raise
    raise AssertionError(message)


def run(root, fingerprint):
    require(not (root/'features').exists(), 'Cleanup not complete')
    def guard(event,args):
        if event=='open' and isinstance(args[0],(str,bytes)):
            name = Path(args[0].decode() if isinstance(args[0],bytes) else args[0])
            if name.suffix in ('.h5','.hdf5') or 'features' in name.parts:
                raise AssertionError(f'Attempted training read {name}')
    sys.addaudithook(guard)
    with patch.object(h5py,'File',side_effect=AssertionError('Training data dependency')):
        must_fail(lambda:verify_group(root,expected_sha='0'*64,live=False),'Wrong release digest')
        name = load(root/'plan.json')['variants'][0]
        must_fail(lambda:load_policy(root/name,expected_sha='0'*64),'Checkpoint SHA-256')
        must_fail(lambda:load_policy(root/name),'Incomplete or nonproduction policy')
        verify_group(root,allow_smoke=True,expected_sha=fingerprint)
    save_json(root/'isolation.json',dict(complete_sha256=fingerprint,denied=['features','hdf5'],
              wrong_release_rejected=True,wrong_policy_rejected=True,smoke_rejected_by_default=True,
              independent_live_replay=True))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('sha256')
    args = parser.parse_args()
    run(args.root,args.sha256)
