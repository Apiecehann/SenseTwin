"""Simulate and render a terry towel before adding a robot (tasks §52.8)."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--config',type=Path,default=Path('examples/towel_preview/towel.json'),help='Physical and appearance configuration')
    p.add_argument('--out',type=Path,default=Path('outputs/towel-preview'),help='Motion, video and validation directory')
    p.add_argument('--stage',choices=('all','simulate','render'),default='all',help='Stage to run')
    p.add_argument('--preview',action=argparse.BooleanOptionalAction,default=False,help='Render selected still frames instead of the full video')
    a=p.parse_args()
    cfg=json.loads(a.config.read_text())
    if a.stage in ('all','simulate'):
        from deps.towel_simulation import simulate
        simulate(cfg,a.out)
    if a.stage in ('all','render'):
        from deps.towel_render import render
        render(cfg,a.out,a.preview)


if __name__=='__main__':main()
