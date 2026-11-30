"""Frozen-encoder image variants and recording-compatible execution (section 17b)."""
import io
import numpy as np
import torch
from torch.nn import functional as F


def augmentation_options(config):
    options = dict(config.get('feature_augmentation') or {})
    variants = int(options.get('variants', 1))
    if variants < 1:
        raise ValueError('Feature variants must include the canonical view')
    if not 0 < float(options.get('crop_ratio', 1.)) <= 1:
        raise ValueError('crop_ratio must be in (0, 1]')
    for key in ('brightness', 'contrast', 'saturation'):
        if not 0 <= float(options.get(key, 0.)) <= 1:
            raise ValueError(f'{key} must be in [0, 1]')
    if not 0 <= float(options.get('hue', 0.)) <= .5:
        raise ValueError('hue must be in [0, .5]')
    return options, variants


@torch.no_grad()
def augment_frames(frames, options, *, episode, variant, camera, input_size):
    """Keep one transform throughout an episode/view; variant zero is canonical."""
    if variant == 0:
        return frames
    from torchvision.transforms import functional as TF
    rng = np.random.default_rng(np.random.SeedSequence(
        [int(options.get('seed', 42)), int(episode), int(variant), int(camera)]))
    values = frames.float() / 255. if frames.dtype == torch.uint8 else frames.float()
    values = values.permute(0, 3, 1, 2).contiguous()
    height, width = map(int, input_size)
    values = F.interpolate(values, (height, width), mode='bilinear',
                           align_corners=False, antialias=True)
    ratio = float(options.get('crop_ratio', 1.))
    crop_h, crop_w = max(1, int(height * ratio)), max(1, int(width * ratio))
    top = int(rng.integers(height - crop_h + 1))
    left = int(rng.integers(width - crop_w + 1))
    values = F.interpolate(values[:, :, top:top+crop_h, left:left+crop_w],
                           (height, width), mode='bilinear', align_corners=False, antialias=True)
    factors = [float(rng.uniform(1-float(options.get(key, 0.)), 1+float(options.get(key, 0.))))
               for key in ('brightness', 'contrast', 'saturation')]
    hue = float(options.get('hue', 0.))
    factors.append(float(rng.uniform(-hue, hue)))
    transforms = [TF.adjust_brightness, TF.adjust_contrast, TF.adjust_saturation, TF.adjust_hue]
    for index in rng.permutation(4):
        values = transforms[int(index)](values, factors[int(index)])
    return values.permute(0, 2, 3, 1).contiguous()


@torch.no_grad()
def recording_compatible_frames(frames, transport=None):
    """Encode live RGB once; training HDF5 images are already decoded recordings."""
    if not transport or transport.get('encoding', 'raw') == 'raw':
        return frames
    if transport.get('encoding') != 'jpeg':
        raise ValueError('Supported image transport encodings are raw and jpeg')
    from PIL import Image
    quality = int(transport.get('quality', 90))
    subsampling = int(transport.get('subsampling', 0))
    if not 1 <= quality <= 100 or subsampling not in (0, 1, 2):
        raise ValueError('Invalid JPEG transport parameters')
    shape = frames.shape
    if len(shape) < 4 or shape[-1] != 3:
        raise ValueError('Expected RGB images with channels last')
    values = frames if frames.dtype == torch.uint8 else (frames.clamp(0, 1) * 255).round().to(torch.uint8)
    decoded = []
    for frame in values.reshape(-1, *shape[-3:]).cpu().numpy():
        stream = io.BytesIO()
        Image.fromarray(frame).save(stream, format='JPEG', quality=quality, subsampling=subsampling)
        stream.seek(0)
        with Image.open(stream) as image:
            decoded.append(np.array(image))
    return torch.from_numpy(np.stack(decoded)).reshape(shape).to(frames.device)
