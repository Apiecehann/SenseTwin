"""Exercise a larger A05 pitch error without changing Bench defaults."""

from sensetwin.envs.sim2real_bench.sim26_tasks_audio import (
    task_aud_05_bimanual_ukulele_tuning,
)


def wide_task():
    task = task_aud_05_bimanual_ukulele_tuning()
    sample = task.sample_episode

    def wider(rng, variant_id, seed):
        episode = sample(rng, variant_id, seed)
        episode.params["initial_cents"] = 28.0
        return episode

    task.sample_episode = wider
    return task
