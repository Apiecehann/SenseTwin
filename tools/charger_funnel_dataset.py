"""Collect and audit three camera pilots before accepting a 60-episode funnel dataset."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.charger_funnel_audit import COUNTS, write_sidecar
from tools.charger_recovery_dataset import attempt, merge, write

FIRST = {'direct_funnel': 20581000, 'probe_funnel': 20582000, 'double_funnel': 20583000}


def pilot(root, kind, slot):
    for seed in range(FIRST[kind], FIRST[kind]+12):
        result = attempt(root, kind, seed, slot, pilot=True)
        if result:
            return result
    raise RuntimeError(f'No qualifying camera pilot for {kind}')


def collect(root):
    root.mkdir(parents=True, exist_ok=True)
    audit_path = root/'audit.json'
    if audit_path.exists():
        audit = json.loads(audit_path.read_text())
        if audit.get('counts') != COUNTS or len(audit['episodes']) != sum(COUNTS.values()):
            raise ValueError(f'This output already contains a different dataset: {root}')
        return finish(root, audit)
    with ThreadPoolExecutor(max_workers=3) as pool:
        pilots = [pool.submit(pilot, root, kind, slot) for slot, kind in enumerate(COUNTS)]
        accepted = [future.result() for future in pilots]
        write(root/'pilot-audit.json', accepted)
        counts = {kind: 1 for kind in COUNTS}
        next_seed = {kind: first+20 for kind, first in FIRST.items()}
        pending = {}
        while True:
            write(root/'progress.json', dict(accepted=len(accepted), counts=counts, workers=3))
            if counts == COUNTS:
                break
            for slot in sorted(set(range(3)) - {s for _, s in pending.values()}):
                remaining = {kind: target-counts[kind]-sum(k==kind for k,_ in pending.values())
                             for kind, target in COUNTS.items()}
                kind = max(remaining, key=remaining.get)
                if remaining[kind] <= 0:
                    break
                seed = next_seed[kind]
                next_seed[kind] += 1
                if seed >= FIRST[kind]+20+5*COUNTS[kind]:
                    raise RuntimeError(f'Repeated camera/physics rejections for {kind}')
                pending[pool.submit(attempt, root, kind, seed, slot)] = kind, slot
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                kind, _ = pending.pop(future)
                result = future.result()
                if result:
                    accepted.append(result)
                    counts[kind] += 1
                    print('accepted', kind, result['seed'], flush=True)
    merge(sorted(accepted, key=lambda row: row['seed']), root, required_counts=COUNTS)
    finish(root, json.loads(audit_path.read_text()))


def finish(root, audit):
    windows = write_sidecar(root, audit)
    write(root/'mask-audit.json', dict(windows=windows, frames=audit['total_frames'],
                                       updates_per_epoch=(windows+63)//64))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--output', type=Path, required=True, help='New audited funnel dataset directory')
    collect(parser.parse_args().output)


if __name__ == "__main__":
    main()
