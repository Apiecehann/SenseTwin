# Coupled robot vibration

The independent CPU solve advances small vibrations around one measured posture and support configuration. Bind the robot serial and joint to that configuration. A drive calibration for another serial or mount cannot authorize excitation.

```mermaid
flowchart LR
    A[Measured pair impulse] --> B[Signed projection on contacted body]
    C[Current and rotor and carrier phases] --> D[Calibrated internal force pairs]
    E[Matching device and joint measurements] --> D
    D --> F[Common midpoint velocity]
    B --> F
    G[Gripper through wrist and links to mounted base] <--> F
    F <-->|Normal speed and reaction| H[Passive exterior load]
    F --> I[Pair work including other body]
    F --> J[Independent drive work]
    I --> K{Both funded}
    J --> K
    K -->|Yes| L[Advance structure and air together]
    K -->|No| M[Reject interval]
```

Each body has one translational coordinate along a supplied world axis. Each joint resists relative vector displacement. The last spring and damper connect the base to ground. Posture changes the projection of motion across joints and the applied impulse. Supply structural loss excluding exterior loss and signed surface traces for the same pose. Start a fresh solve at rest for each configuration. Moving posture and state transfer between bases are outside this model.

Supply one completed point per pair per interval with impulse on the first body, including its normal and tangential partitions. The other side receives the reverse impulse. Include the counterpart's work and all other debits in the same pair account. The reduced solve allows no storage credit from contact compression or other intervals. Internal drives debit only their available vibration work after useful shaft work and other losses. The common trajectory determines all signed work. The caller owns unique interval delivery and exclusion from other source paths.

The reduced drive approximates the first rotating magnetic stress order with squared fundamental current. Carrier ripple contributes only the cross term in squared current. This truncation separates [inverter excitation](https://www.mdpi.com/2075-1702/13/4/259) from the fundamental and omits higher sidebands. Static magnetic stress belongs to preload. At powered hold only alternating ripple remains. Shaft torque over pitch radius drives the pinion tooth order and radial load drives the [outer race ball pass order](https://www.mathworks.com/help/pdf_doc/wavelet/wavelet_ref.pdf#page=504). The latter assumes rolling without slip and a fixed outer race. Provide continuous unwrapped shaft and carrier phases with the same reference used during identification. Coasting can retain mechanical excitation.

Identify signed coupling from synchronised blocked-force observations with independent variation of the four predictors. Use one device, joint, mounting and phase convention per fit. Retain the measurement reference and fit error. Reject ambiguous fits and mismatched identities. Provenance is caller-attested. Synthetic tests establish algebraic behavior only. Real device calibration, operating-range validation and independent pressure validation remain outstanding.
