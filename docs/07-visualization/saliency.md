# 07 Visualization — what a model looked at: the weight on each pixel

## 10. A model's weight on the pixels of its own input

`tools/saliency_from_recording.py`, over `policy.attribution`. A recording holds the exact observation and the exact
frames a model was handed (`docs/11-recording` §4), and the run's own identity names the checkpoint it loaded, so **"what
was this model looking at" is a question those two files already answer** — no simulator, no re-run, no second render.
The tool reads a trial's rows, rebuilds the observation **by channel name** out of the recorded observation columns, runs
the model on the recorded frames, and writes the weight back onto the picture:

    python tools/saliency_from_recording.py runs/<task>/<run> --trial 21 --steps 4

- **One PNG per frame per camera**, three panels side by side: the frame as it was recorded, the weight in grey, and the
  frame **multiplied by the weight scaled to `[0, 1]`** — the pixels the model ignored go dark. `saliency.json` is the
  same list as data, `saliency.html` the page that shows it.
- **The scaling is a flag**, because a weight is in the units of the score's change per pixel and not a picture.
  `--normalise percentile` (the default, at `--percentile 99`) survives the one hot pixel that `--normalise max` lets set
  the scale for the whole frame; `--normalise mean` is the least dark and the most readable of the three. `--floor` lifts
  the darkest pixels off black and `--gamma` bends the curve between them.
- **Which rows.** `--steps N` takes N rows spread evenly through the trial and `--step N` an exact control step. A chunk
  is **open loop** over its length (`policy/interfaces.py`), so the model is asked once every `chunk_size` control steps: the
  recording's plan cursor says which row of an open chunk a row's action came from, `--replan` takes the rows where it is
  zero, and a weight at any other row is the counterfactual "what it would answer if asked here". Measured on the
  100-layout evaluation `docs/09-policy` §4 describes (seeds 21..120), the successful seed 21 was asked **13 times in 400
  rows** — a chunk of 32 — so a row spread evenly through a trial is eight times in ten *not* one the model read.
- **The weight is per environment, per camera, per pixel.** Twenty worlds averaged into one map is a map of none of
  them; `ACT.attention_shares` makes the opposite choice for its one number per sensor, and says so.

**The pictures are of the model that ran, and the one thing that disagrees with it is measured.** Where a run recorded
the model's own plan (`--diagnostics plan`, `docs/11-recording` §8), the tool re-predicts the chunk from the recording and
prints how far it lands from the chunk the run wrote down. The model read the renderer's bytes and the recording stored
them JPEG-encoded, so the two cannot agree exactly — and how far apart they are is a number rather than a disclaimer. On
that evaluation the worst of the **four replan rows the successful seed 21 has** (eight frames, two cameras each)
was **0.169** and the median **0.091**, against recorded chunks whose own mean is 0.97 and peak 3.06, i.e. a few percent
of the chunk's own maximum. Putting a *known* perturbation through the same model says what that distance is worth:
uniform pixel noise of ±1/255 moves the chunk by **0.040** at its worst, ±2/255 by **0.112** and ±3/255 by **0.195**, so
the codec's own error accounts for the whole of the difference. The observation rebuild itself is exact: on
a recording whose frames were stored **raw**, the re-predicted chunk is the recorded one to float32
(`tests/tools/test_saliency_from_recording.py`).

**What the two methods said on that evaluation**, which is a result about this checkpoint rather than about the tool. The
gradient is structured and extremely sparse — over the sixteen frames of §10's own run, **99.0 to 100.0 %** of pixels
were below a quarter of the frame's peak weight, and the absolute weight grew four-fold from the middle of the successful
trial to the end of the failing one (peak 1.96–5.14 against 4.67–16.3). The attention map is the opposite: on the later
replan rows its strongest cell is only **×1.4** the average one, so on this checkpoint the decoder spreads its attention
almost evenly over both feature maps and says nothing about *where*. A peaked attention map and an evenly spread one are
told apart by that ratio and not by a picture, which is why the page prints it; how much of the whole plan's attention
each camera took is the model's own split, recorded by a run as the `attention` diagnostic (`docs/11-recording` §8), and a
per-pixel map cannot state it.

## 11. Five ways to weigh a pixel, and they are not five estimates of one number

`policy/attribution.py`, over `attribution_methods.py` for the scores and the arithmetic of all five. `--method` chooses,
and each one is a claim about something different:

| method | the claim | what it costs |
|---|---|---|
| `gradient` (default) | `\|d s / d pixel\|`: what a hair's change to this pixel would do to *this* answer, here | one backward pass |
| `gradient-input` | the same derivative times the pixel, so a black pixel weighs nothing | one backward pass |
| `integrated-gradients` | the same, integrated from a baseline frame to this one, times their difference: complete | `--ig-steps` backward passes |
| `occlusion` | the answer's drop when a block is hidden behind the baseline: asks the model, saturated or not | one pass per block |
| `attention` | where the decoder *read* (`ACT.camera_attention`) — not evidence that those pixels moved the answer | one pass |

- **What is explained is chosen too.** A chunk of 32 actions over 8 channels is not one number: `--chunk-steps`,
  `--actions` (a name in the checkpoint's own vocabulary, or an index) and `--score {l1,l2,max}` say which part of the
  answer the weight is of. `--sign {abs,positive,negative}` keeps both sides of the derivative or one of them, and
  `--reduce {max,mean}` takes a pixel's strongest channel or its average.
- **A gradient is local and a network saturates**, which is the whole reason the other four exist.
  `integrated-gradients` is the one that satisfies completeness, and its **baseline** (`--baseline black|grey|blur`) is a
  choice the caller has to make, because "nothing to see" is not a fact about a frame. What comes back is a magnitude
  unless one side is kept, so a picture of magnitudes does not sum to the answer's change — the kept side minus the
  dropped one does.
- **A coarse method draws a coarse picture.** Occlusion is one number per block and attention one number per feature
  cell: a 270x480 frame through the default ResNet is a **9x15** grid whose cells are 30x32 pixels of the picture (§7b),
  and both methods return their weight constant within that block rather than smoothing it — the blockiness is the
  method's own resolution and not an artefact of the drawing.
- **The reported weight is the raw one.** `saliency.json` carries each frame's max, mean, p99 and the fraction of pixels
  below a quarter of the peak, so a picture's darkness is a number a script can check rather than an impression.
- **The plan cursor is only recorded for the world a run kept its diagnostics of** (`SCOPE_RECORDED`: one world's plan is
  one world's), so `--replan` applies to the trials that ran *in that world* and refuses the others by name rather than
  choosing the wrong rows. `--video-env all` keeps every world's *frames*, which is what gives every trial a picture; it
  does not give every trial a cursor, because there is only one plan diagnostic per recording.
