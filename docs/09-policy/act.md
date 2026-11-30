# 09 Policy — ACT, its encoder tier and the image path

## 7. ACT

- `policy/act_network.py` and `policy/act_transformer.py` are the architecture (Zhao et al., 2023), reached through
  `policy/act.py`: a CVAE whose latent is inferred from the demonstrated chunk
  **during training only**, and a transformer whose `chunk_size` learned query tokens attend to the observation and each
  answer one future action. The transformer layers reimplement DETR's (Carion et al., 2020), which a stock
  `torch.nn.Transformer` cannot express.
- The observation enters twice, on purpose: as the CVAE encoder's proprioception token (with the action chunk) and as
  the decoder's own token (without it) — ACT's published architecture, not a duplication.
- `forward` returns **every** decoder layer's chunk, `(layers, batch, chunk, action_dim)`, and the loss covers all of
  them — ACT's published behaviour, inherited from DETR's auxiliary supervision. `ACTPolicy.act` takes the **last**
  layer's row as the answer; the reference deployment wrapper flattens all layers into one action array, which is not
  copied.
- The loss is L1 plus `kl_weight` times the KL, and the L1 is the mean over **valid** action entries only. That is a
  deliberate difference from the published implementation, which divides by *every* entry. Measured on a batch of
  4 x chunk 16 with the last 3 rows padded:
  replacing the padded targets with noise five times their scale leaves the L1 **bit-identical** at 0.9338457584381104.
- Inference is **deterministic**: `z` is zero rather than sampled, so two calls on one observation return the same
  chunk — what makes an evaluation reproducible, asserted by seeding differently between two calls.
- **Five of 79 tensors never receive a gradient**, measured on a two-layer state-only model: the first decoder layer's
  self-attention (its input and output projections and its first norm) and `is_pad_head` — the first because every query
  starts at zero, so its values are zero (DETR's too); the second predicts a padding mask nothing reads.
- The rotation channels of an End-Effector action are compared as three independent numbers, so the L1 on them is a
  proxy: the Euclidean distance between two rotation vectors is a lower bound on the angle, not the angle. A
  rotation-aware loss belongs with the channel kinds in `export.spaces`; `act_loss` says so where it is implemented.
- Configuration defaults are ACT's published ones (`hidden_dim` 512, `dim_feedforward` 3200, eight heads, four encoder
  and seven decoder layers, dropout 0.1, a 32-wide latent, `kl_weight` 10); the two this study changes are the task's:
  the observation and action widths.
- Temporal aggregation of overlapping chunks is a *replay* policy, not a model one, so it belongs in `policy.adapter` —
  what the reference ACT implements at deployment — and it changes how often the model is asked, the `plans` number.

### 7a. The image path: cameras a task observes, frames a dataset holds, and the one place a frame is prepared

- **The frames reach the model by name, at both ends.** A model file's `sensors.cameras` selects the pictures a model
  reads, in the order its camera axis is in; they come from the dataset's **videos**, which only the LeRobot copy of a
  collection carries (`docs/10-export` §5), so a number-only dataset is refused by name. At run
  time `run_task --camera-observe wrist --camera-observe scene` makes those views one observation group
  (`tasks.spec.CAMERA_GROUP`, kind `rgb`, `camera.rgb`, view-major), and `ModelController` reshapes that row by the pixel
  grid the spec declares, picking the model's views out **by name**.
- **A model reads a selection of the views; the run may observe more than it reads.** A collection keeps every view its
  task observed, so a two-camera dataset and a one-camera model is the ordinary case: `sensors.cameras: [wrist]` reads
  the wrist's frames, never the scene's, and `cameras_held` says which views the run's dataset had. A camera is selected
  by **name**, never by position — the environment's order is the collection's, a dataset's is the *format's*, and all
  frames are the same shape. `CheckpointIdentity.cameras` holds the model's own axis; `load_policy` refuses a checkpoint
  reading a view the run does not observe and accepts a run observing more. What `spec_hash` pins is the collection's
  surface, so a model trained from a two-camera collection runs in a two-camera run: the run observes both, the model
  reads one. §10c measures it.
- **A frame is prepared once, by the encoder that reads it** (`policy.encoders.EncoderBlock.prepare`, one implementation
  in `policy.images.image_tensor`): bytes divided by 255 or floats kept as they are, channels-last permuted to
  channels-first, resized to the size the model declares, and normalised by the statistics the model declares. **The
  statistics are the block's, not a constant**: measured, `timm`'s `resnet18` declares ImageNet's
  `(0.485, 0.456, 0.406)` / `(0.229, 0.224, 0.225)` and its `vit_tiny_patch16_224` declares `0.5` for both mean and
  deviation, so one hard-coded constant is wrong for one of the two. Both producers (a dataset's `uint8` videos, the
  environment's float row) reach the model in the renderer's layout, so nothing converts.
- **The frames are read per batch and never materialised** (`policy.data.Frames`): 64 episodes of 660 control steps and
  two views is **21 GB** of `uint8`, so a training run holds an *index* into the arrays the dataset decoded and builds
  one batch at a time. `Batch.images` is `(B, cameras, height, width, 3)` uint8, channels last — the renderer's order.
- The vision path is **one encoder per camera** (§7b). It is exercised against synthetic frames in
  `tests/policy/test_act_attention.py` and `tests/policy/test_encoders.py`, trained on a written LeRobot copy in
  `tests/tools/test_train_task_sensors.py`, and read by the `attention` diagnostic (`docs/11-recording` §8): the memory's
  camera groups exist exactly when `cameras` is not empty.
- **Which cameras a model reads is part of the task's spec, so a collection has to be made with them.** The camera
  group's `terms` are the *observed* views and sit inside `env.spec.spec_hash()`, which `load_policy` checks first:
  measured, the one-camera collection hashes `75e4b171e8f1a55f` with 388 800 channels (one 270x480 view) and the
  two-camera collection of §10b hashes `0f7c2f698933219f` with 777 600 (two views). A two-camera model cannot be
  evaluated by a run observing one, so a two-camera experiment re-collects rather than re-using a one-camera dataset.
- **Measured on one visual run** (two scripted episodes, `--camera-observe wrist`, one epoch at `hidden_dim` 64 over 279
  frames): **11.36 M** parameters, **3.4 s** per epoch, decoder attention split **97.93 % camera / 1.04 % state /
  1.03 % latent** across 400 evaluation steps.
- **Which camera geometry a model is trained on is a choice a run renders.** `SensorsCfg.projection`/`fov_deg` (or an
  entry's own `projection`/`fov_deg`) and `tools/run_task.py --camera-projection [VIEW=]MODE [--camera-fov [VIEW=]DEG]`
  re-lens a run's carried cameras — all or one, which lets a model be trained on two different cameras at once — and the
  ray tracer draws all eight projections and two distortion models (`docs/04-hardware` §4). The state rasteriser and the
  reprojection are the two paths needing no simulator (`docs/07-visualization` §8), and the recording states the lens each
  view's frames were drawn through.
- `torchvision` is imported **inside the ResNet encoder's constructor** (`policy/encoders.py`) and nowhere else: a
  state-only ACT needs only `torch`, and the resource-only dependency is refused by name when a camera is configured and
  the package is missing. `timm` likewise, only when a run names the `timm` block. Measured:
  `import policy` loads neither package; a two-camera ACT at `hidden_dim` 64 is **22.59 M** parameters against the
  state-only model's **0.175 M**.
- Pretrained weights are off by default and are a *download*; `pretrained=True` with no cameras is refused.

### 7b. The sensor side of a model: one block per sensed input, and the group it arrives in

`policy/encoders.py`. An **encoder** turns one sensed input's array into the tokens a model's base reads — a camera's
frames for ACT (§12) — one per input, so a run can read one view through a pretrained Vision Transformer and another
through the default ResNet. The task states which sensors exist (`tasks.cfg.SensorsCfg`); the model states how it reads
them, so one collected dataset can be trained through several encoders — "a better encoder" is an experiment, not a new
collection.

- **Three ways to name one, one mechanism at three distances.** `resnet` (torchvision, the default), `timm` (any model
  in timm's catalogue, **pretrained or random**), and `module.path:Attribute` — a user's own block, resolved by import at
  build time, or registered under a name with `policy.encoders.register_encoder`. A user's block subclasses
  `EncoderBlock`, declares four facts and implements `forward`.
- **The sensor side of a model's configuration is one object** (`policy.encoders.SensorsCfg`): the camera views a model
  reads, the backbone behind a view that names no encoder of its own, and the per-input overrides — each entry naming the
  observation group it arrives in, so a camera is one kind of sensor and not the only one (§12). ACT keeps `cameras`,
  `backbone`, `pretrained` and `encoders` as flat fields, because that is what its checkpoints store, and
  `ACTConfig.sensors` is the same facts in the form a second model holds and validates them through — so the
  channel-count rule and the backbone set are written once for every model that reads arrays.
- **The four facts a block declares.** `channels` (how many channels of sensor data it reads — three for a camera, because
  the camera observation group carries three; any count for a block in another group), `output_dim` (the width of its
  tokens, which is the transformer's `hidden_dim`, since the decoder attends to them), `mean`/`std` (the statistics its
  own weights were fitted to) and `input_size` (the pixel size the weights expect, or `None` for a block that reads any —
  a ResNet is fully convolutional, a ViT has one position-embedding entry per patch). Each is checked against the
  configuration, so a wrong width or channel count is a build error naming both numbers.
- **Two output kinds, and one of them is not a grid.** A convolutional block returns `(batch, channels, height, width)`,
  flattened into cells with DETR's 2-D sine position embedding (a convolution is translation-equivariant, which a
  learned absolute position throws away). A transformer block returns `(batch, tokens, features)` with its prefix tokens
  (the class token, any registers) **dropped** and **no** positional embedding of ours — its own is inside the model,
  and a second sine table would count position twice. Measured on `vit_tiny_patch16_224` at 224x224, `forward_features`
  returns `(1, 197, 192)` — one prefix token and 196 patch cells — where timm's `resnet18` returns `(1, 512, 7, 7)`.
- **`timm`'s declared input size and statistics are read off the model, not from a table**:
  `timm.data.resolve_model_data_config` is where a model says what it was trained on. The output kind and feature width
  are settled by a **probe forward at build time**, in evaluation mode under `no_grad` — a batch norm in training mode
  would rewrite a pretrained model's running statistics with the zeros it was shown. Measured on this task's own 270x480
  frames, one camera each: torchvision's `resnet18` reads them as they are (**135** cells, 11.242 M parameters),
  `timm`'s `resnet18` resizes to the 224x224 it declares (**49** cells) and `vit_tiny_patch16_224` emits **196** tokens
  of 192 features (5.549 M parameters, of which 5,524,416 are the ViT body and 24,704 the projection into a 128-wide
  transformer).
- **Freezing is about the body, not the block.** `frozen=True` keeps a pretrained body fixed and leaves the projection
  into the transformer trained; freezing both gives a fixed random feature extractor. Measured on the frozen ViT above:
  **24,704** trainable parameters out of 5,549,120 — the 192x128 projection and its bias — and `model.json` records
  both counts.
- **A checkpoint with a pretrained encoder loads with no network.** The file carries every weight, so `load_policy`
  builds the encoders with `load_pretrained=False` and installs the trained tensors over them. Measured: a two-camera
  checkpoint whose wrist encoder is a pretrained ViT loads with
  `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` set, where a fetch would fail rather than be slow. Cold fetch:
  **8.14 s** for timm's `resnet18` and **4.07 s** for `vit_tiny_patch16_224` on the first build, **0.74 s** and
  **0.31 s** once the hub's cache has them, against **0.05 s** and **0.03 s** built random. **A fetch can also fail** —
  one attempt at torchvision's `resnet18` came back with a body whose sha256 was not the one it declares, which
  `torch.hub` reports as a `RuntimeError`, and a retry took **3.73 s** and passed — which is why `build_encoder` reports
  a builder's `RuntimeError`/`OSError` as a build error naming the block.
- **The attention split is read against the cells the encoders emitted.** Two cameras need not emit the same number of
  tokens, so `ACT.attention_shares` uses the counts the last forward pass recorded rather than dividing the memory
  evenly. Measured on a two-encoder model at `hidden_dim` 128 (wrist a pretrained ViT, scene torchvision's `resnet18`)
  with this task's frames: **196 + 135** cells, 18.265 M parameters, one forward pass **0.056 s**. §10b's evaluation
  recorded the split over 150 steps: **72.17 % wrist / 27.24 % scene / 0.36 % observation / 0.24 % latent**.
- **A share per sensor is one number; a map per sensor needs the grid.** `EncoderOutput.grid` is the `(height, width)` a
  convolutional block's cells are the row-major flattening of — `None` for a transformer, whose tokens are a sequence
  whose order is the model's own and not a grid this repository laid out — and `ACT.camera_attention` drops the latent and
  observation tokens, reshapes each camera's own slice of the key axis onto that grid and keeps the **batch**, unlike
  `attention_shares` (a map over twenty worlds averaged together is a map of none of them). Measured on this task's
  270x480 frames through the default ResNet: a **9x15** grid, so one cell is 30x32 pixels of the picture
  (`docs/07-visualization` §10 is the per-pixel tool, which does not use this grid at all).
- **`sensors.encoders` is where a model file states it**, one entry per view that differs from the default:
  `{source: wrist, name: timm, model: vit_tiny_patch16_224, pretrained: true, frozen: false}`. A view with no entry is
  read through `sensors.backbone`/`pretrained`, and `ACTConfig.encoders` is the explicit form the checkpoint stores. An
  entry whose block is not `resnet` states its own `model`: `backbone: resnet18` would otherwise quietly mean a
  *different* resnet18, the two catalogues' names overlapping.
- **A sensor that is not three-channel colour, and where it goes.** `in_chans` is declared and validated, and the camera
  observation group carries three channels per pixel (`tasks.mdp.cameras`), so a block named for the camera group with
  another count is refused where the frames would arrive. A field of another count is read as **its own observation
  group**: `EncoderCfg(group=..., source=..., in_chans=...)` and the group's array in `sensed` is all a second kind needs
  from this tier (§12). A camera of another *kind* — depth — is a task-side change.
