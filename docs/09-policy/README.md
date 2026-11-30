# 09 Policy — the model tier: ACT, Diffusion Policy, the training loop, the checkpoint

Code: [`policy/`](../../policy), trained by [`tools/train_task.py`](../../tools/train_task.py) on a dataset
[`tools/run_task.py --export`](../../tools/run_task.py) wrote.

| § | Subject | File |
|---|---|---|
| 1 | Two words, kept apart | [contract.md](contract.md) |
| 2 | The contract | [contract.md](contract.md) |
| 3 | The wrapper | [contract.md](contract.md) |
| 4 | The traps already known | [contract.md](contract.md) |
| 5 | How an observation ladder is expressed | [contract.md](contract.md) |
| 7 | ACT | [act.md](act.md) |
| 7a | The image path: cameras a task observes, frames a dataset holds, and the one place a frame is prepared | [act.md](act.md) |
| 7b | The sensor side of a model: one block per sensed input, and the group it arrives in | [act.md](act.md) |
| 8 | Training | [training.md](training.md) |
| 9 | The checkpoint | [training.md](training.md) |
| 10 | The three stages | [stages.md](stages.md) |
| 10a | The first ACT, and what the loop measured | [stages.md](stages.md) |
| 10b | The same loop with a pretrained encoder on one camera | [stages.md](stages.md) |
| 10c | One camera read out of a two-camera collection | [stages.md](stages.md) |
| 10d | The same loop with two cameras, at §10a's budget, evaluated as one wave | [stages.md](stages.md) |
| 10e | The cube-in-plate loop: fifty demonstrations, a 20,000-step budget, a hundred evaluations | [stages-cube-plate.md](stages-cube-plate.md) |
| 10f | The same three stages after the refactor: the serving is exact, the hand is not at the cube | [stages-cube-plate.md](stages-cube-plate.md) |
| 11 | Diffusion Policy | [dp.md](dp.md) |
| 11a | The sampler: two schedules, a deterministic ladder, and the bound | [dp.md](dp.md) |
| 11b | Training it, and what is not modelled | [dp.md](dp.md) |
| 11c | The denoiser: the convolutional U-Net and the transformer over the horizon | [dp.md](dp.md) |
| 12 | The sensor side: what a model reads besides state | [sensors.md](sensors.md) |
| 13 | The model file a training run states | [training.md](training.md) |

| 15 | Frozen SigLIP 2 | [siglip2.md](siglip2.md) |

Owns the **model** tier: the observation keys a model is handed, the sensed arrays it reads besides them (cameras today —
§12), the action chunk it answers, the wrapper that makes a model a controller a run can step, and the models the
repository can run — **ACT** (a transformer over the demonstrated chunk) and **Diffusion Policy** (a denoiser over the
horizon: the published convolutional U-Net or a transformer, chosen by name, §11c), both trained by `tools/train_task.py`
on a dataset `tools/run_task.py --export` wrote and both reached by `policy.checkpoint.load_policy`. What the two share as
a *policy* is `policy/base.py`, so a third model is a network, a loss and a name (`policy/registry.py`); what a diffusion
policy's network *is* is `policy/denoisers.py`, so a third denoiser is the same three things one level down.

Depends on `docs/06-control §1` (the protocol the wrapper satisfies), `docs/02-tasks` (observation groups, action
dim 8) and `docs/10-export` (the dataset a model is trained on).

| 16 | Single-trajectory diagnostic | [single-trajectory.md](single-trajectory.md) |

| 17 | UMI-derived ChargerSocket training | [umi-dp.md](umi-dp.md) |
| 17b | Frozen features with image augmentation | [umi-dp.md](umi-dp.md) |

| 17c | TensorBoard training curves | [umi-dp.md](umi-dp.md) |

| 18 | ChargerSocket ODE/FM adapters | [action-heads.md](action-heads.md) |
| 18a | Action-head training and continuation | [action-heads.md](action-heads.md) |
| 18b | Full spatial features and geometric projection | [action-heads.md](action-heads.md) |
| 18c | Recorded physical evaluation | [action-heads.md](action-heads.md) |
