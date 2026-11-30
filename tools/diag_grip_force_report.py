"""What a set of presses prints, and the verdict it supports.

``print_curve`` prints one trace, ``report`` the per-repeat table and the settable/repeatable verdict, ``report_entry``
the close-entry geometry against the onset, and ``report_solver`` whether the solve ran out of iterations or contacts.
The tolerances the verdict compares against live here, beside the lines that use them.
"""

from __future__ import annotations

import numpy as np
import torch

from tasks.move_cup.env import MoveCupEnv

from tools.diag_grip_force_cycle import RAMP_STEP, TARGET_FORCE, Press, Sample


RESOLUTION_TOLERANCE = 3.0
"""Force a single press step at :data:`RAMP_STEP` may change [N].

Measured median 3.4 kN/m gives ~0.17 N per step at the controller's own 0.05 mm press rate, so this is not the binding
constraint — and that is the point: the check exists because a contact so stiff that one step jumped tens of newtons
would make stopping *on a force* impossible, and the design notes claimed exactly that (~94 kN/m). It is not true.
"""


ONSET_SPREAD_TOLERANCE = 2.0e-3
"""Spread the contact onset may have across repeats before the close stops being repeatable [m].

Kept as the *reported* scale rather than the verdict, for continuity with the earlier rounds, which are stated in these
terms. It was the verdict until two runs of the identical configuration reported **0.407 mm** and **5.328 mm** — see
:data:`MIN_BRANCH_FRACTION`. The binding constraint the earlier rounds identified still stands: the same command meets
the object several millimetres from where it met it last time, against a clearance budget of about 10 mm per side, and a
force a controller can resolve to 0.17 N is no use if the geometry it starts from moves.
"""


MIN_REPEATS = 4
"""Usable presses a spread verdict needs before it is allowed to print one.

Added because the tool passed itself on two: with ``--repeat 2`` both presses landed on the identical onset
(33.369 mm, **0.000 mm** of spread) and it reported "settable and repeatable" and exited 0. Identical outcomes do occur
in this scene — several runs produce the same onset two or three times — so a spread over too few samples measures luck
rather than repeatability. Below this count the tool reports the situation as **inconclusive** and exits non-zero,
because a verdict that can pass on two samples is the error this whole document keeps recording.
"""


CLUSTER_WIDTH = 1.0e-3
"""Onsets this close count as the same landing [m]."""


MIN_BRANCH_FRACTION = 0.8
"""Fraction of presses that must land in the dominant cluster before the close is called repeatable [-].

**This replaced the spread as the verdict, and the reason is a measurement of this tool rather than a preference.**
Two runs of the *identical* `--update-data-interval 1` configuration reported 0.407 mm and 5.328 mm of spread: the
onset takes one of a few discrete values, so a five-press run sometimes lands entirely in the low cluster and sometimes
draws the high one. The per-run spread is therefore itself a high-variance statistic, and a single run cannot decide
whether one configuration is more repeatable than another. The fraction of presses in the dominant cluster is a
*per-press* statistic, so it pools across runs and is estimable from a modest number of presses. The spread is still
printed, because it is the number the earlier rounds used.
"""


def print_curve(samples: list[Sample], press: Press, held: torch.Tensor, radius: float) -> None:
    """Prints one press trace, sampled to a readable number of rows.

    Args:
        samples: The ramp.
        press: The reduced summary, for the contact point.
        held: The pose the cup was held at.
        radius: Nominal radius of the object where the pads close [m].
    """
    offset = press.contact_position - radius
    print(f"\n  cup at           {[round(float(v), 4) for v in held[:3]]} "
          f"(nominal radius {radius * 1000:.2f} mm)")
    print(f"  contact at       finger {press.contact_position * 1000:.3f} mm; the pads' faces are then "
          f"{offset * 1000:+.3f} mm from the nominal radius")
    print(f"\n{'intended':>10}{'realised':>10}{'contact':>10}{'force':>10}{'dF/dx':>10}")
    print(f"{'[mm]':>10}{'[mm]':>10}{'[mm]':>10}{'[N]':>10}{'[N/m]':>10}")
    start = samples.index(next(s for s in samples if s.position == press.contact_position))
    stride = max(1, len(samples[start:]) // 18)
    for index in range(start, len(samples), stride):
        sample = samples[index]
        slope = float("nan")
        if index > start and samples[index - 1].position != sample.position:
            slope = (sample.force - samples[index - 1].force) / (samples[index - 1].position - sample.position)
        print(f"{sample.target * 1000:>10.2f}{sample.position * 1000:>10.3f}"
              f"{(press.contact_position - sample.position) * 1000:>10.3f}{sample.force:>10.1f}{slope:>10.0f}")


def _dominant_cluster(contacts: list[float]) -> tuple[float, float, int]:
    """Returns the fraction of presses landing in the tightest cluster, its centre, and the count.

    Args:
        contacts: Onset positions across repeats [m].

    Returns:
        ``(fraction, centre, count)`` for the cluster holding the most presses.
    """
    best = (0.0, 0.0, 0)
    for centre in contacts:
        near = [value for value in contacts if abs(value - centre) <= CLUSTER_WIDTH]
        if len(near) > best[2]:
            best = (len(near) / len(contacts), centre, len(near))
    return best


def report(presses: list[Press], radius: float, *, free: bool, attempts: int) -> bool:
    """Prints the per-repeat summary and returns whether the contact is a force a controller can set.

    Repeated for the same reason ``tools/diag_grasp.py`` is: this solver is not reproducible run to run, and the reset
    event adds ±0.10 rad of noise to every arm joint, so the approach lands in a slightly different place each time.
    The first version of this tool reported a single trace and produced a clean 13 kN/m spring on one run and a
    jittery, half-the-force trace on the next. The verdict is the **median** stiffness, not one run's.

    Args:
        presses: The repeats that produced a usable trace.
        radius: Nominal radius of the object where the pads close [m].
        free: Whether the cup was left free.
        attempts: How many repeats were asked for.

    Returns:
        Whether the median contact stiffness resolves :data:`TARGET_FORCE` within one press step.
    """
    print(f"\n  mode             {'free' if free else 'held (infinitely heavy: this is a contact law, not a grasp)'}")
    if not presses:
        print(f"  (no repeat loaded the jaws at all, out of {attempts})")
        return False

    print(f"\n{'#':>3}{'contact':>10}{'stiffness':>12}{'at target':>11}{'per step':>10}{'peak':>8}{'drift':>8}")
    print(f"{'':>3}{'[mm]':>10}{'[N/m]':>12}{'[mm]':>11}{'[N]':>10}{'[N]':>8}{'[mm]':>8}")
    for index, press in enumerate(presses):
        print(f"{index:>3}{press.contact_position * 1000:>10.3f}{press.slope:>12.0f}"
              f"{press.target_interference * 1000:>11.2f}{press.per_step:>10.2f}{press.peak:>8.1f}"
              f"{press.drift * 1000:>8.2f}")
    if len(presses) < attempts:
        print(f"  ({len(presses)} of {attempts} repeats produced a trace through the grip range)")

    slopes = sorted(press.slope for press in presses)
    median = slopes[len(slopes) // 2]
    per_step = median * RAMP_STEP
    contacts = sorted(press.contact_position for press in presses)
    spread = contacts[-1] - contacts[0]
    peaks = sorted(press.peak for press in presses)
    print(f"\n  median stiffness {median:.0f} N/m (range {slopes[0]:.0f}-{slopes[-1]:.0f})")
    print(f"  resolution       at the controller's own press rate ({RAMP_STEP * 1000:.2f} mm per step) each step moves the "
          f"force by {per_step:.2f} N")
    print(f"  contact onset    {contacts[0] * 1000:.3f}-{contacts[-1] * 1000:.3f} mm across repeats, "
          f"a spread of {spread * 1000:.3f} mm (a high-variance statistic: see MIN_BRANCH_FRACTION)")
    print(f"  peak force       {peaks[0]:.1f}-{peaks[-1]:.1f} N across repeats "
          f"({peaks[-1] / max(peaks[0], 1e-9):.0f}x) for the same command")
    fraction, centre, count = _dominant_cluster(contacts)

    settable = np.isfinite(per_step) and 0.0 < per_step <= RESOLUTION_TOLERANCE
    repeatable = fraction >= MIN_BRANCH_FRACTION
    if len(presses) < MIN_REPEATS:
        # Checked *before* the landing line is printed: "100% of 2 presses land together" is a true statement and a
        # misleading one, and this tool has already reported a green verdict it had not earned once.
        print(f"\n  INCONCLUSIVE: only {len(presses)} of {attempts} presses produced a usable trace, and a repeatability "
              f"verdict needs {MIN_REPEATS}. Identical onsets do occur in this scene, so two presses landing together "
              f"measures luck, not repeatability. Raise --repeat.")
        return False
    print(f"  landing          {count} of {len(presses)} presses within {CLUSTER_WIDTH * 1000:.1f} mm of "
          f"{centre * 1000:.3f} mm ({fraction * 100:.0f}%)")
    print(f"\n  settable         {'yes' if settable else 'NO'} - the contact law is {median:.0f} N/m, so the close "
          f"resolves it to {per_step:.2f} N per step and can stop on {TARGET_FORCE:.0f} N")
    print(f"  repeatable       {'yes' if repeatable else 'NO'} - {fraction * 100:.0f}% of presses land together, "
          f"against a required {MIN_BRANCH_FRACTION * 100:.0f}%")
    if settable and repeatable:
        print("\nOK: the grip force is settable and lands in the same place every time.")
        return True
    if settable:
        print(
            f"\nNOT YET: the contact is **not** the blocker - the force it produces is soft, nearly linear and far more "
            f"resolvable than the design notes assumed. What is not repeatable is *where the close starts*: only "
            f"{fraction * 100:.0f}% of presses land within {CLUSTER_WIDTH * 1000:.1f} mm of each other, against a "
            f"clearance budget of about 10 mm per side, on a contact that measures ~3.6 kN/m rather than ~94 kN/m."
        )
    return False


def report_entry(presses: list[Press]) -> None:
    """Compares the onset against the close-entry geometry, and says which one carries the branch.

    The two statistics are deliberately printed side by side. ``|δ|`` is the cup's misalignment on the jaws' closing
    axis and the onset should move *with* it one-for-one; ``onset + |δ|`` divides that motion out. Which of the two is
    flat is the answer to the open question:

    * corrected flat, raw not -> the arm arrives somewhere different each press, and the contact solve is exonerated;
    * both spread -> the entry pose is not what moves the onset, and the solve is still in the frame.

    A single press has nothing to compare, and fewer than :data:`MIN_REPEATS` is reported as a scale rather than a
    verdict, for the same reason the main report is.

    Args:
        presses: The repeats that produced a usable trace.
    """
    if len(presses) < 2:
        print("\n  close-entry geometry needs at least two presses to compare")
        return
    print(f"\n{'#':>3}{'axis':>9}{'lean':>8}{'tilt':>8}{'across':>9}{'height':>9}{'jaws':>8}{'onset':>10}{'onset+|d|':>11}")
    print(f"{'':>3}{'[mm]':>9}{'[mrad]':>8}{'[mrad]':>8}{'[mm]':>9}{'[mm]':>9}{'[mrad]':>8}{'[mm]':>10}{'[mm]':>11}")
    for index, press in enumerate(presses):
        entry = press.entry
        print(f"{index:>3}{entry.axis_offset * 1000:>9.3f}{entry.cup_lean * 1000:>8.1f}{entry.cup_tilt * 1000:>8.1f}"
              f"{entry.lateral_offset * 1000:>9.3f}{entry.height * 1000:>9.3f}{entry.tilt * 1000:>8.1f}"
              f"{press.contact_position * 1000:>10.3f}{press.corrected_contact * 1000:>11.3f}")

    onsets = np.array([press.contact_position for press in presses])
    corrected = np.array([press.corrected_contact for press in presses])
    miss = np.array([press.entry.misalignment for press in presses])
    heights = np.array([press.entry.height for press in presses])
    tilts = np.array([press.entry.tilt for press in presses])
    leans = np.array([press.entry.cup_lean for press in presses])
    raw_spread = float(onsets.max() - onsets.min())
    corrected_spread = float(corrected.max() - corrected.min())
    print(f"\n  entry misalignment |d|  {miss.min() * 1000:.3f}-{miss.max() * 1000:.3f} mm across presses, "
          f"a spread of {float(miss.max() - miss.min()) * 1000:.3f} mm")
    print(f"  object lean             {leans.min() * 1000:+.1f} to {leans.max() * 1000:+.1f} mrad across the closing "
          f"axis, a spread of {float(leans.max() - leans.min()) * 1000:.1f} mrad "
          f"(|lean| moves each pad by R x lean = {abs(leans).max() * 34.0 * 1000:.2f} mm at worst)")
    terms = np.array([press.entry.tilt_term for press in presses])
    print(f"  hand-tilt term          {terms.min() * 1000:+.2f} to {terms.max() * 1000:+.2f} mm - this is what a "
          f"three-dimensional projection would have reported as the object's offset")
    print(f"  onset spread            {raw_spread * 1000:.3f} mm")
    print(f"  onset + |d| spread      {corrected_spread * 1000:.3f} mm"
          f"{'  <- the entry geometry explains the onset' if corrected_spread < raw_spread * 0.5 else ''}")
    if miss.max() - miss.min() > 1e-9:
        slope = float(np.polyfit(miss, onsets, 1)[0])
        correlation = float(np.corrcoef(miss, onsets)[0, 1])
        print(f"  d(onset)/d(|d|)         {slope:+.3f} (first contact moves *earlier* as |d| grows, so the geometry "
              f"predicts about -1)")
        print(f"  correlation(|d|,onset)  {correlation:+.3f}")
    for label, values, unit in (
        ("lean", leans, "mrad"),
        ("tilt", tilts, "mrad"),
        ("height", heights, "mm"),
    ):
        if float(values.max() - values.min()) > 1e-12:
            print(f"  correlation({label}, onset) {float(np.corrcoef(values, onsets)[0, 1]):+.3f}"
                  f"   (spread {float(values.max() - values.min()) * 1000:.3f} {unit})")
    if len(presses) < MIN_REPEATS:
        print(f"  (scale only - {len(presses)} presses is below the {MIN_REPEATS} a verdict needs)")
        return
    if corrected_spread < CLUSTER_WIDTH <= raw_spread:
        print(
            f"\n  ENTRY-BOUND: dividing the misalignment out collapses the spread from {raw_spread * 1000:.3f} mm to "
            f"{corrected_spread * 1000:.3f} mm, i.e. below the {CLUSTER_WIDTH * 1000:.1f} mm cluster width. The close "
            f"starts in a different place each press and *that* is what moves the onset - not the contact solve. The "
            f"fix is in the approach, not in the solver."
        )
    elif corrected_spread >= raw_spread * 0.5:
        print(
            f"\n  NOT ENTRY-BOUND: the entry misalignment is {float(miss.max() - miss.min()) * 1000:.3f} mm but "
            f"correcting for it leaves {corrected_spread * 1000:.3f} mm of onset spread against {raw_spread * 1000:.3f} "
            f"mm raw. The entry pose is not what moves the onset; the solve is still in the frame. Next suspects: the "
            f"pad geometry and the finger servo's realised position."
        )


def report_solver(env: MoveCupEnv, worst: dict[str, float]) -> None:
    """Prints whether the solve ran out of iterations or contacts, against the configured budgets.

    A solve that stops on its iteration cap has a residual that depends on the order constraints were visited, and a
    contact budget being hit makes the result depend on which contacts fit. Either one is a mechanism for the spread,
    and neither is visible in the forces.

    Args:
        env: The environment.
        worst: Largest counts seen during the presses.
    """
    solver_cfg = env.cfg.sim.physics.solver_cfg
    cap = int(solver_cfg.iterations)
    print("\n  solver:")
    if "niter_max" in worst:
        reached = worst["niter_max"] >= cap
        print(f"    iterations     max {worst['niter_max']:.0f} / mean {worst.get('niter_mean', float('nan')):.1f} "
              f"against a cap of {cap}{' -- NOT CONVERGING' if reached else ' -- converged'}")
    else:
        print("    iterations     not readable from this manager")
    if "ncon_max" in worst:
        budget = solver_cfg.nconmax
        print(f"    contacts       max {worst['ncon_max']:.0f} against nconmax {budget}"
              f"{' -- BUDGET HIT' if budget is not None and worst['ncon_max'] >= budget else ''}")
    else:
        print("    contacts       not readable from this manager")
