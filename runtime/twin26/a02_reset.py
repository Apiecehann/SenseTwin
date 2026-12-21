"""A real reset frame is separate from the post-action stream. No extrapolation."""
import numpy as np


def audio_views(code):
    if code != "A02":
        raise ValueError(code)
    return ("scene", "wrist")


def validate_reset(group, code):
    dim = 8
    fields = {"state": ((dim,), np.float32), "audio:pcm48k": ((1600,), np.int16),
              "audio:mic": ((64, 16, 1), np.float32), "audio:pitch_narrow": ((64, 4, 1), np.float32)}
    fields.update({name: ((224, 224, 3), np.uint8) for name in audio_views(code)})
    if set(fields) != set(group):
        raise ValueError("Unexpected or missing reset key")
    result = {}
    for name, (shape, dtype) in fields.items():
        v = np.asarray(group[name])
        if v.shape != shape or v.dtype != dtype or not np.isfinite(v).all():
            raise ValueError("Invalid reset " + name)
        if name in audio_views(code) and v.std(axis=(0, 1)).max() <= 1:
            raise ValueError("Flat reset camera")
        result[name] = v
    for k, silence in (("audio:mic", -8), ("audio:pitch_narrow", -16), ("audio:pcm48k", 0)):
        if not np.all(result[k] == silence):
            raise ValueError("Non-silent reset " + k)
    return result


def install_reset(episode, group):
    # Keep raw row t = (o_{t+1}, a_t) unchanged on disk. The training
    # representation is [o_0, ..., o_{T-1}] paired with [a_0, ..., a_{T-1}].
    def prepend(x, first):
        return np.concatenate((np.asarray(first)[None], x[:-1]), axis=0)
    for key in ("state", "audio:pcm48k", "audio:pitch_narrow", "audio_mel"):
        episode[key] = prepend(episode[key], group["audio:mic" if key == "audio_mel" else key])
    for key, x in episode["images"].items():
        episode["images"][key] = prepend(x, group[key])
    episode["primary_cam"] = episode["images"]["scene"]
    episode["has_reset"] = True
