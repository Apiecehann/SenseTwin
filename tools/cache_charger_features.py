"""Build a separate signed FP16 full-grid cache from audited ChargerSocket demonstrations."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--config', type=Path, required=True, help='Action-head training/cache YAML')
    parser.add_argument('--device', default='cuda:0', help='Frozen encoder device')
    args = parser.parse_args()
    import torch
    import yaml
    from policy.charger_config import resolve_counts
    from policy.charger_features import build_spatial_cache
    from policy.charger_training import seed_training
    config = resolve_counts(yaml.safe_load(args.config.read_text()), ROOT)
    seed_training(config['heads']['ode']['seed'])
    torch.set_num_threads(4)
    meta = build_spatial_cache(config, ROOT, args.device, lambda row: print(json.dumps(row), flush=True))
    print(json.dumps(dict(stage='complete', frames=meta['total_frames'], encoder_sha256=meta['encoder_sha256'])), flush=True)


if __name__ == "__main__":
    main()
