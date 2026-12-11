"""Render the mixed-size figure from the saved Skipjack fit summary."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from tools.plot_style import INK, OCHRE, RUST, SLATE, apply_style, save_figure


ROOT = Path(__file__).resolve().parents[1]
OUTCOMES = (
    ("untreated_tumor_day20_median", "Untreated tumor median"),
    ("untreated_tumor_day20_iqr", "Untreated tumor IQR"),
    ("adoptive_il2_tumor_day20_q90", "Combination tumor 90th percentile"),
    ("adoptive_il2_incremental_response_day20", "Incremental-benefit probability"),
)
ARMS = (
    ("true", "True sizes", SLATE, "o"),
    ("equal", "All 47", OCHRE, "s"),
    ("swapped", "Swapped sizes", RUST, "^"),
)


def main():
    data = json.loads((ROOT / "manuscript/generated/mixed_cohort_sizes.json").read_text())
    config = json.loads((ROOT / "config/evaluation.json").read_text())
    nominal = config["reporting"]["interval_probability"]
    apply_style()
    fig, (error, coverage) = plt.subplots(1, 2, figsize=(8.9, 3.1), sharey=True)
    fig.subplots_adjust(left=.34, right=.98, top=.78, bottom=.20, wspace=.26)

    for offset, (arm, label, color, marker) in zip((-.20, 0, .20), ARMS, strict=True):
        values = [data["functionals"][key][arm] for key, _ in OUTCOMES]
        positions = [index + offset for index in range(len(OUTCOMES))]
        for axis, field in ((error, "rmse"), (coverage, "coverage")):
            axis.scatter([value[field] for value in values], positions, s=47,
                         color=color, marker=marker, label=label, zorder=3)

    error.set(yticks=range(len(OUTCOMES)), yticklabels=[label for _, label in OUTCOMES],
              ylim=(len(OUTCOMES) - .55, -.45), xlim=(0, .26),
              xticks=(0, .05, .10, .15, .20, .25), xlabel="RMSE (outcome units)")
    coverage.set(xlim=(0, 1.045), xticks=(0, .25, .50, .75, 1),
                 xlabel="Datasets with truth inside interval")
    coverage.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    coverage.axvline(nominal, color=INK, lw=1, linestyle="--", zorder=2)
    for axis, title in ((error, "A  Prediction error"), (coverage, "B  Interval coverage")):
        axis.set_title(title, loc="left", pad=9)
        axis.grid(axis="x", alpha=.35)
        axis.spines["left"].set_visible(False)
        axis.tick_params(axis="y", length=0)
    handles, labels = error.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.63, 1.02),
               ncol=3, columnspacing=1.25)
    save_figure(fig, ROOT / "output/mixed_cohort_sizes.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
