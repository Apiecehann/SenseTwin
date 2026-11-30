"""Calculate a denser, separate liquid reference on recorded rigid motion (tasks §22.1)."""
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--recording', type=Path, required=True, help='Source RRD file or run directory')
    p.add_argument('--task-config', type=Path, required=True, help='Original task YAML sheet')
    p.add_argument('--out', type=Path, required=True, help='Separate output directory')
    p.add_argument('--blender', default='blender', help='Blender executable')
    p.add_argument('--stage', choices=('all','export','simulate','surface','render'), default='all', help='Stage to execute; surface explicitly reconstructs a volume-constrained display mesh')
    p.add_argument('--surface', choices=('native','volume-constrained'), default='native', help='Surface method saved during export; it does not change cached particle motion')
    p.add_argument('--solver', choices=('flip','pbf'), default='flip', help='Solver saved during export; PBF requires a volume-constrained surface')
    p.add_argument('--voxel-mm', type=float, default=3.3, help='Maximum fluid grid spacing in mm')
    p.add_argument('--samples', type=int, default=48, help='Cycles samples per frame')
    p.add_argument('--threads', type=int, default=8, help='Blender CPU thread limit')
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if not 0.5 <= args.voxel_mm <= 5 or args.samples < 1 or args.threads < 1:
        raise ValueError('voxel spacing must be 0.5–5 mm; samples and threads must be positive')
    args.out = args.out.resolve()
    source = args.recording.resolve()
    source_directory = source.parent if source.suffix == '.rrd' else source
    if args.out == source_directory:
        raise ValueError('liquid reference output must be separate from the source recording directory')
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage in ('all','export'):
        if args.solver == 'pbf' and args.surface != 'volume-constrained':
            raise ValueError('PBF requires --surface volume-constrained')
        from deps.liquid_reference_export import export_scene
        export_scene(args.recording, args.task_config, args.out, args.voxel_mm, args.samples, args.surface, args.solver)
    if args.stage == 'export':
        return
    executable = shutil.which(args.blender)
    if executable is None:
        raise FileNotFoundError(f'Blender executable not found: {args.blender}')
    executable = Path(executable).resolve()
    env = os.environ.copy()
    # A system TBB loaded before Blender's bundled TBB can break Embree at startup.
    libraries = executable.parent / 'lib'
    if sys.platform == 'linux' and libraries.is_dir():
        env['LD_LIBRARY_PATH'] = str(libraries) + os.pathsep + env.get('LD_LIBRARY_PATH','')
    env['OMP_NUM_THREADS'] = str(args.threads)
    job_path = args.out/'job.json'
    job = json.loads(job_path.read_text())
    stages = [args.stage]
    if job.get('solver') == 'PBF':
        if args.stage in ('all','simulate'):
            subprocess.run([sys.executable,str(ROOT/'deps/liquid_reference_pbf.py'),str(job_path)],check=True)
        stages = ['surface','render'] if args.stage=='all' else ([] if args.stage=='simulate' else [args.stage])
    for stage in stages:
        subprocess.run([str(executable), '-b', '-t', str(args.threads), '--python-exit-code', '1', '--python',
                    str(ROOT / 'deps/liquid_reference_blender.py'), '--',
                    str(args.out / 'job.json'), stage], check=True, env=env)


if __name__ == "__main__":
    main()
