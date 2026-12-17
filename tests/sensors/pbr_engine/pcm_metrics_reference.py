"""Shared whole-versus-split PCM metric comparison scaffold."""
from scripts.benchmark_sonic_collide_metrics import PCMMetrics


def whole_and_split_metrics(pcm, split=777, **kwargs):
    """Measure the same PCM whole and in two contiguous blocks."""
    whole = PCMMetrics(pcm.shape[0], **kwargs)
    split_metrics = PCMMetrics(pcm.shape[0], **kwargs)
    whole.add(pcm)
    split_metrics.add(pcm[:, :split])
    split_metrics.add(pcm[:, split:])
    return whole.finish(), split_metrics.finish()
