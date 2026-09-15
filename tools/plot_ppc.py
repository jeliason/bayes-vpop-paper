import glob
import os
from pathlib import Path
import sys
import textwrap

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/vpop2-matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/vpop2-cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from tools import pdac_numpy as post


FIT_TAG = os.environ.get(
    "VPOP_FIT_TAG", "eligibility_weighted_delta_corrected_de_4k20k_slim"
)
CHAINS = ROOT / f"artifacts/posterior_{FIT_TAG}_chain*.npz"
OUTPUT = ROOT / f"output/ppc_forest_{FIT_TAG}"
DRAWS_PER_CHAIN = 25
PREDICTIVE_DRAWS = 100
SEED = 20260828

SCENARIOS = {
    "baseline_no_treatment": "Baseline / no treatment",
    "clinical_progression": "Clinical progression",
    "gvax_neoadjuvant": "GVAX neoadjuvant",
    "gvax_nivo_neoadjuvant": "GVAX + nivolumab neoadjuvant",
}


def posterior_draws():
    draws = []
    for path in sorted(glob.glob(str(CHAINS))):
        with np.load(path) as data:
            c_mu = data["walker_c_mu"].reshape(-1, post.B_MU.shape[1])
            c_w = data["walker_c_w"].reshape(-1, post.B_W.shape[1])
            idx = np.linspace(0, len(c_mu) - 1, DRAWS_PER_CHAIN, dtype=int)
            draws.extend(zip(c_mu[idx], c_w[idx]))
    return draws


def ppc():
    moments = []
    for i, draw in enumerate(posterior_draws(), 1):
        mean, covariance = post.synthetic_moments(*draw)
        moments.append((mean, np.diag(covariance + post.V_OMIT)))
        if i % 10 == 0:
            print(f"posterior predictive moments {i}", flush=True)
    means, variances = zip(*moments)
    means, variances = np.asarray(means), np.asarray(variances)

    rng = np.random.default_rng(SEED)
    samples = means[:, :, None] + np.sqrt(variances[:, :, None]) * rng.normal(
        size=(*means.shape, PREDICTIVE_DRAWS)
    )
    samples = samples.transpose(1, 0, 2).reshape(means.shape[1], -1)

    rows = [row.copy() for row in post.ROWS]
    for i, row in enumerate(rows):
        x = inverse_transform(samples[i], row)
        observed = float(row["value"])
        low, q25, median, q75, high = np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])
        row["low"] = 100 * (low / observed - 1)
        row["median"] = 100 * (median / observed - 1)
        row["high"] = 100 * (high / observed - 1)
        row["percentile"] = 100 * np.mean(x <= observed)
        row["riqr"] = 100 * (q75 - q25) / abs(median)
        row["inside"] = low <= observed <= high
    return rows


def inverse_transform(x, row):
    transform = row["transform"]
    if transform == "log":
        return np.exp(x)
    if transform == "logit":
        return 1 / (1 + np.exp(-x))
    if transform == "asinh":
        return np.sinh(x)
    return x


def statistic(row):
    if row["type"] != "quantile":
        return row["type"]
    q = 100 * float(row["q"])
    return f"q{q:g}"


def percent(value):
    magnitude = abs(value)
    if magnitude >= 1e6:
        return f"{value / 1e6:g}M%"
    if magnitude >= 1e3:
        return f"{value / 1e3:g}k%"
    return f"{value:g}%"


def plot(rows):
    groups = [[r for r in rows if r["scenario"] == key] for key in SCENARIOS]
    fig, axes = plt.subplots(
        4, 1, figsize=(13, 27), sharex=True,
        gridspec_kw={"height_ratios": [len(group) + 4 for group in groups]},
    )
    colors = {True: "#3274a1", False: "#c44e52"}

    for ax, (key, title), group in zip(axes, SCENARIOS.items(), groups):
        group.sort(key=lambda row: abs(row["percentile"] - 50), reverse=True)
        y = np.arange(len(group))[::-1]
        for yi, row in zip(y, group):
            color = colors[row["inside"]]
            ax.plot([row["low"], row["high"]], [yi, yi], color=color, lw=1.8)
            ax.plot(row["median"], yi, "o", color=color, ms=4)
            ax.text(1.015, yi, f'{row["percentile"]:.1f}%', transform=ax.get_yaxis_transform(),
                    va="center", fontsize=7)
            ax.text(1.13, yi, f'{row["riqr"]:,.0f}%', transform=ax.get_yaxis_transform(),
                    va="center", fontsize=7)

        labels = [
            f'{textwrap.shorten(row["target_id"].replace("_", " "), width=48, placeholder="…")} · {statistic(row)}'
            for row in group
        ]
        ax.set_yticks(y, labels, fontsize=7)
        ax.set_ylim(-1, len(group))
        ax.set_title(f"{title} ({len(group)} targets)", loc="left", fontsize=10)
        ax.text(1.015, 1.01, "Obs pct", transform=ax.transAxes, fontsize=7, weight="bold")
        ax.text(1.13, 1.01, "rIQR", transform=ax.transAxes, fontsize=7, weight="bold")
        ax.axvline(0, color="black", ls="--", lw=0.8)
        ax.grid(axis="x", color="0.9")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)

    limit = max(abs(r[x]) for r in rows for x in ("low", "high"))
    outer = 10 ** np.ceil(np.log10(max(limit, 100)))
    powers = []
    tick = 100
    while tick <= outer:
        powers.append(tick)
        tick *= 100
    ticks = [-x for x in powers[::-1]] + [0] + powers
    for ax in axes:
        ax.set_xscale("symlog", linthresh=50)
        ax.set_xticks(ticks, [percent(x) for x in ticks])
    axes[-1].set_xlim(-outer, outer)
    axes[-1].set_xlabel("Predictive statistic relative to observed target (percent difference)")
    fig.suptitle("Reduced-model posterior predictive checks", fontsize=14, y=0.997)
    coverage = np.mean([row["inside"] for row in rows])
    fig.text(0.5, 0.987, f"{coverage:.1%} coverage; bars are 90% intervals, dots are medians",
             ha="center", fontsize=9)
    fig.legend(
        handles=[
            Line2D([0], [0], color=colors[True], marker="o", label="Inside 90% interval"),
            Line2D([0], [0], color=colors[False], marker="o", label="Outside 90% interval"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, 0.979), ncol=2, frameon=False,
    )
    fig.subplots_adjust(left=0.46, right=0.89, top=0.95, bottom=0.035, hspace=0.12)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=200)
    print(f"saved {OUTPUT}.png")


if __name__ == "__main__":
    plot(ppc())
