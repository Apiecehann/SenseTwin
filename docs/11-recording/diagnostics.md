# 11 Recording — diagnostics, what an analysis reads

## 8. Diagnostics: what an analysis reads
The rows above are everything the *loop* uses. A question asked afterwards — how hard the jaws were pressing when the
object slipped, what the model intended at the step it failed — is about signals nothing in the loop consumes, and those
are recorded as **diagnostics** (`runtime/diagnostics.py`, `ROLE_DIAGNOSTIC`):

| Name | Channels | Scope | Read from |
|---|---|---|---|
| `force` | `diagnostics/force/jaw` `(2)`, `diagnostics/force/hand` `(1)` [N] | every environment | the Newton contact sensor, through `MoveCupEnv.jaw_forces`/`hand_forces` |
| `plan` | `diagnostics/plan/action` `(chunk x action_dim)`, `diagnostics/plan/cursor` `(1)` | the recorded environment | `policy.adapter.ModelController.plan`/`plan_cursor` |
| `attention` | `diagnostics/attention/share` `(2 + cameras)` | the recorded environment | the decoder's own cross-attention, through `policy.act.ACT.attention_shares` |

Three rules, each about the file rather than about a source:

* **A diagnostic sits outside the loop.** Nothing computes from it and no dataset carries it — the conversion reads the
  state, action and observation channels by name — so adding one cannot change what a policy is trained on.
* **A missing signal is refused, not zeroed.** A diagnostic whose source is not in the scene (`force` on a task with no
  contact sensor) or not in the controller (`plan` under a controller that does not predict) is refused when the run
  starts, exit 3, naming what it needed: a channel of zeros is indistinguishable from a real measurement of zero.
* **A channel is declared before it is written**, so a diagnostic's *width* is known before the first step. The plan is
  the case that makes this explicit: the controller installs its chunk on its first call, so the width comes from the
  model's own configuration (`chunk_size x action_dim`), not from a prediction that has not happened yet.

`--diagnostics force,plan` asks for them; `none` turns them off. The default follows the mode: an **evaluation** is the
run that gets taken apart afterwards, so it reads the diagnostics this run has — while a collection is demonstrations
and a smoke run is a proof that the loop steps, and neither pays for numbers nobody reads. `run.json` records what was
read. **The one that is a model's own is read only when the model says it has one**: `attention` needs a decoder that
exposes its weights (`runtime.diagnostics.MODEL_DIAGNOSTICS`), a model declares whether it does
(`policy.base.ModelPolicyBase.DIAGNOSTICS` — ACT does, `docs/09-policy` §11's diffusion policy does not), and the model
the run is about to load is read off the checkpoint's own record *before* the scene is built. A run with no checkpoint
has no model, so its default is `force` only. A checkpoint-backed controller also records its action `plan`;
ACT additionally records `attention`, while DP does not. Explicitly requesting `plan` from a controller
that cannot predict is still refused by name. Asking for a diagnostic by name is unchanged: a run that asks for
`attention` on a model without one is refused, exit 3, naming what it needed.

A diagnostic is written at the **same step as the row**, from the recorder's own counter, so a force curve lines up
with the states and frames around it. One scoped to the recorded environment carries **one** value per row rather than
one per environment, so the plan beside the video is the plan of the world in the video (a chunk for each of 64
environments would be 64 times the file).

**What it costs**, 4 environments, 660 control steps, two runs each way: **91.3 ms** per
control step with the force and **90.8** without — **0.5 ms/step** for its two channels — and **7.37 MB** on disk
against **6.50 MB** for the same run, i.e. **1.3 kB/step** for twelve numbers, an eighth of one JPEG frame. The plan is
65 numbers per step (`chunk x action_dim + 1`, for the recorded environment only), estimated at **about 7 kB/step** from
the force's own rate per number.

**The attention is a split, not a map.** A decoder's cross-attention is one number per head per query per memory token —
``heads x chunk x (2 + cells)`` — which at ACT's published configuration (8 heads, a 100-step chunk, a ResNet-18's
15 x 9 cells per camera) is **217,600 numbers per step** for two cameras, some 500 times one JPEG frame. What is
recorded instead is how much of its attention each group of the memory took, averaged over the heads and the chunk's
queries and summed over each group's tokens, so the shares add up to about one. The groups are the CVAE's latent, the
projected observation and one per camera, known from the model's **configuration**
(`policy.act.ACT.attention_groups`), not from a forward pass — which is what lets the channel be declared before the
first step. The weights are averaged over the decoder's **layers**, not read off the last one, because ACT supervises
every layer; and they are captured only when a run asks (`Diagnostics` turns capture on for a model controller when
`attention` is recorded). The capture changes nothing about the arithmetic: the default ``nn.MultiheadAttention`` call
already reads the weights and averages the heads.

**Scope of the recorded set.** *Raw attention maps*: what a head looks at, query by query, is not recorded — the
paragraph above has the size, and a source is where it would go (`runtime.diagnostics.DIAGNOSTICS`). *Depth per world*:
a multi-environment recording is colour only (§4).
