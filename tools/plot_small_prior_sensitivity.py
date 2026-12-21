"""Render the synthetic prior-sensitivity figure from verified aggregates."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from tools.plot_style import INK, RUST, SLATE, apply_style, save_figure


ROOT = Path(__file__).resolve().parents[1]
TRUTHS = ("reference", "perturbed")
PRIORS = (
    ("Baseline", INK, "o"),
    ("Broader centers", SLATE, "s"),
    ("Lower widths", RUST, "^"),
)


def main():
    data = json.loads((ROOT / "manuscript/generated/prior_sensitivity_aggregates.json").read_text())
    apply_style()
    fig, (widths, predictions) = plt.subplots(
        1, 2, figsize=(8.9, 3.5), gridspec_kw={"width_ratios": [1, 1.25]}
    )
    fig.subplots_adjust(left=.12, right=.99, top=.78, bottom=.20, wspace=.88)

    for column, (offset, (label, color, marker)) in enumerate(
        zip((-.20, 0, .20), PRIORS, strict=True)
    ):
        widths.scatter([data[t]["mean_width"][column] for t in TRUTHS],
                       [offset, 1 + offset], color=color, marker=marker, s=45,
                       label=label, zorder=3)
    widths.set(title="A  Estimated widths", xlabel="Mean fitted population width",
               xlim=(.25, .34), xticks=(.26, .28, .30, .32, .34),
               yticks=(0, 1), yticklabels=("Reference truth", "Perturbed truth"),
               ylim=(1.5, -.5))

    outcomes = ("Untreated\nmedian", "Untreated\nIQR", "Combination\n90th percentile",
                "Incremental\nbenefit")
    for truth, offset, face in (("reference", -.08, None), ("perturbed", .08, "none")):
        for field, offset_prior, (_, color, marker) in zip(
            ("broader_center_median_absolute_shift", "lower_width_median_absolute_shift"),
            (-.15, .15), PRIORS[1:], strict=True
        ):
            predictions.scatter(data[truth][field],
                                [i + offset + offset_prior for i in range(len(outcomes))],
                                marker=marker, facecolors=face or color, edgecolors=color,
                                s=40, linewidths=1.2, zorder=3)
    predictions.set(title="B  Withheld prediction shifts", xlim=(0, .09),
                    xticks=(0, .02, .04, .06, .08),
                    xlabel="Median shift / baseline interval width",
                    yticks=range(len(outcomes)), yticklabels=outcomes, ylim=(3.5, -.5))
    predictions.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    for axis in (widths, predictions):
        axis.grid(axis="x", alpha=.35)
        axis.spines["left"].set_visible(False)
        axis.tick_params(axis="y", length=0)
    handles, labels = widths.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center")
    save_figure(fig, ROOT / "output/small_prior_sensitivity.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
