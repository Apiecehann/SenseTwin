# Policies

Policy code owns model declarations, observation-to-model mappings, remote inference contracts, checkpoint identities, and action-chunk prediction. It does not own environment stepping or action-prefix execution.

Local training covers ACT, Diffusion Policy, DP3, ODE-Policy, and VLA/WAM. Pi0.5 is a served model: SenseTwin declares its OpenTacBench vision contract and maps observations to an external OpenPI websocket server, while OpenPI owns the JAX/Gemma weights and training.

The Pi0.5 declaration comes from OpenTacBench's `policy/openpi/abs_joint/config.py`, training entry `pi05_insert_usb_sim_abs_joint_vision_lora`:

```text
Pi0Config(
  pi05=True,
  action_horizon=20,
  discrete_state_input=False,
  paligemma_variant="gemma_2b_lora",
  action_expert_variant="gemma_300m_lora",
)
```

Its client boundary follows `policy/openpi/client.py` and `policy/openpi/msgpack_numpy.py`. The OpenPI service must already run a matching Pi0.5 checkpoint, task normalization statistics, and prompt contract. SenseTwin reads an API key only from the environment variable named by the policy file; neither the value nor the authentication header is recorded in evaluation summaries.

The configuration, protocol codec, websocket transport, bounded client pool, and policy adapter have separate files in `sensetwin/learning/policies/`. `pi05.py` is the public facade and `registry.py` places the remote builder outside the local checkpoint builders.

## Incoming Connections

Evaluation and real-world deployment select either a local checkpoint or a Pi0.5 policy file. Remote selection supplies configuration-level server, prompt, camera, state, action-horizon, and execution-mode settings; runtime supplies observation groups and camera frames.

When an environment explicitly opts into the device audio source, its native `audio` sensed group demands the current pre-step preparation and returns the coordinator's cached Torch view. The coordinator, owned by the environment, makes that demand idempotent with recording and `env.step`; the policy performs no D2H at this boundary. Environments without the opt-in keep the existing sensed-array adapter path.

## Outgoing Connections

Local policies return action chunks directly. Pi0.5 returns one OpenPI request per environment, sends them through a bounded concurrent client pool, validates and truncates the returned chunks, and hands the same `ModelController`/`ActionPrefixExecutor` contract to evaluation or deployment.

Pi0.5's vision contract uses two cameras in `base, wrist` order. Joint modes use an 8D state and action: seven arm coordinates plus the absolute gripper opening. `relative_joint` and `delta_joint` encode the seven arm actions relative to the joint state at inference time; the policy decodes each chunk to absolute joint targets before execution because OpenTacBench treats the names as compatibility aliases.

`delta_eef` uses a 7D action: base-frame translation delta, base-frame rotation vector, and absolute gripper opening. Its state is either 8D position + xyzw quaternion + gripper opening or 10D position + two rotation-matrix columns + gripper opening. The gripper value is physical opening in metres; each execution boundary maps it to that task's normalized command between the configured closed and open endpoints. Simulation converts every emitted delta to joint targets with the existing damped pose servo. Real-world deployment rejects `delta_eef` before opening an OpenPI connection because the physical arm interface has no Cartesian-delta execution contract.

The default pool holds four persistent websocket clients, so four environment requests may overlap. Results are collected by input position even when requests finish out of order. A failed request closes the pool and fails that prediction; the client does not reconnect indefinitely.

Pi0.5 is available to evaluation and real-world deployment only. `sensetwin-train --model pi05` exits with a message directing the caller to `--policy-config`; no JAX, Gemma weights, fake checkpoint, or local fine-tuning path is added to SenseTwin.

Read [configs.md](configs.md) for the shipped presets: which modality set each one exercises, how a preset names a recording group, source and encoder, and the chunk-execution runtime knob.
