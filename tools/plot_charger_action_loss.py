"""Plot per-update training losses and 500-update means for one action head."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args(argv)
    with (args.run / "loss.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    fields = ["total", "joints", "gripper"]
    if rows[0]["diversity"]:
        fields.append("diversity")
    updates = np.array([int(row["update"]) for row in rows])
    fig, axes = plt.subplots(len(fields), 1, sharex=True, figsize=(10, 2.3 * len(fields)),
                             layout="constrained")
    for axis, field in zip(axes, fields, strict=True):
        values = np.array([float(row[field]) for row in rows])
        blocks = len(values) // 500
        means = values[:blocks * 500].reshape(blocks, 500).mean(axis=1)
        axis.plot(updates, values, color="#628198", alpha=0.20, lw=0.6, label="Per update")
        axis.plot(updates[499:blocks * 500:500], means, color="#172e53", label="500-update mean")
        axis.set_ylabel(field.capitalize())
        axis.grid(alpha=0.2)
    axes[0].legend()
    axes[-1].set_xlabel("Optimizer update")
    fig.savefig(args.run / "training-loss.png", dpi=150)


if __name__ == "__main__":
    main()
