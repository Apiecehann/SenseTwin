"""Check pretrained SigLIP 2 loading and frozen-body gradients before collection."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def digest(module):
    import torch
    h = hashlib.sha256()
    for key, value in module.state_dict().items():
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-config', default='examples/charger-siglip2/model.yml')
    p.add_argument('--out', default='temp/setup/freeze-audit.json')
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    import torch
    from policy.config_file import read_model_config
    from policy.registry import build_model
    from policy.normalize import Normalizer
    torch.manual_seed(1)
    torch.set_num_threads(4)
    cfg = read_model_config(args.model_config).build(observation_dim=16, action_dim=8, chunk_size=16, seed=1)
    normalizer = Normalizer(torch.zeros(16), torch.ones(16), torch.zeros(8), torch.ones(8), -torch.ones(8), torch.ones(8))
    model = build_model('dp', config=cfg, normalizer=normalizer).to(args.device)
    before = [digest(e.body) for e in model.model.encoders]
    model.train()
    assert all(not e.body.training for e in model.model.encoders)
    result = model({'policy': torch.zeros(2, 16, device=args.device)},
        sensed={'camera': torch.randint(0, 256, (2, 2, 240, 320, 3), dtype=torch.uint8, device=args.device)},
        actions=torch.zeros(2, 16, 8, device=args.device), is_pad=torch.zeros(2, 16, dtype=torch.bool, device=args.device))
    assert torch.isfinite(result['loss'])
    result['loss'].backward()
    for encoder in model.model.encoders:
        assert all(not p.requires_grad and p.grad is None for p in encoder.body.parameters())
        assert encoder.project.weight.grad is not None
    after = [digest(e.body) for e in model.model.encoders]
    assert before == after
    report = {'pretrained_model': 'vit_base_patch16_siglip_224.v2_webli', 'frozen_body_hashes': before,
        'frozen_parameters': sum(p.numel() for p in model.parameters() if not p.requires_grad),
        'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'finite_loss': float(result['loss'].detach()), 'backbone_gradients': False, 'backbone_hash_unchanged': True}
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
