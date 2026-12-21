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
    F --> I[Signed reaction work on robot]
    F --> J[Independent drive work]
    J --> K{Within each motor allowance?}
    K -->|Yes| L[Advance structure and air together]
    K -->|No| M[Reject interval]
    I & J & L -.-> N[Read-only energy report]
```

Each body has one translational coordinate along a supplied world axis. Each joint resists relative vector displacement. The last spring and damper connect the base to ground. Posture changes the projection of motion across joints and the applied impulse. Supply structural loss excluding exterior loss and signed surface traces for the same pose. Start a fresh solve at rest for each configuration. Moving posture and state transfer between bases are outside this model.

Supply one completed point per pair per interval with impulse on the first body, including its normal and tangential partitions. The other side receives the reverse impulse. The measured impulse drives vibration directly. Rigid work and counterpart debits do not constrain its magnitude. The available vibration work of each calibrated motor after shaft work and other losses remains a separate physical input limit. Exceeding it rejects the proposed interval before any state changes. The caller owns unique interval delivery and exclusion from other source paths.

The interval report measures both sources against the same realized displacement. It includes recoverable joint, inertial and exterior energy at both boundaries and charges structural loss and outgoing radiation once. Fixed posture and joint parameters add no parameter work. The signed residual checks the [vibrational balance](../render/intervals.md#independent-energy-audit) independently of motor validation. The available point evidence cannot establish a cross-system work comparison.

The shared check in `mechanical_audit.py` also covers [string blocks](../render/strings.md#work-during-tuning). For these double-precision reports the absolute residual tolerance is 10⁻¹³ J plus 10⁻¹⁰ times the sum of the absolute balance terms. Heat and radiation must independently be nonnegative.

The reduced drive approximates the first rotating magnetic stress order with squared fundamental current. Carrier ripple contributes only the cross term in squared current. This truncation separates [inverter excitation](https://www.mdpi.com/2075-1702/13/4/259) from the fundamental and omits higher sidebands. Static magnetic stress belongs to preload. At powered hold only alternating ripple remains. Shaft torque over pitch radius drives the pinion tooth order and radial load drives the [outer race ball pass order](https://www.mathworks.com/help/pdf_doc/wavelet/wavelet_ref.pdf#page=504). The latter assumes rolling without slip and a fixed outer race. Provide continuous unwrapped shaft and carrier phases with the same reference used during identification. Coasting can retain mechanical excitation.

Identify signed coupling from synchronised blocked-force observations with independent variation of the four predictors. Use one device, joint, mounting and phase convention per fit. Retain the measurement reference and fit error. Reject ambiguous fits and mismatched identities. Provenance is caller-attested. Synthetic tests establish algebraic behavior only. Real device calibration, operating-range validation and independent pressure validation remain outstanding.
