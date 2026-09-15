"""External check against the digitized Sivakumar et al. Figure 6a."""

import csv
import glob
import os
from pathlib import Path
import sys

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/vpop2-matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/vpop2-cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tools import pdac_numpy as post


TAG = os.environ.get(
    "VPOP_FIT_TAG", "eligibility_weighted_delta_corrected_de_4k20k_slim"
)
SOURCE = ROOT / "data/fig6_savikumar.csv"
OUTPUT = ROOT / "output/pdac_external_sivakumar"
N_DRAWS = 25
METRICS = ("CD8 q10", "CD8 median", "CD8 q90",
           "CD163 q10", "CD163 median", "CD163 q90", "Correlation")


def coordinates():
    draws = []
    paths = sorted(glob.glob(str(ROOT / f"artifacts/posterior_{TAG}_chain*.npz")))
    for path in paths:
        with np.load(path) as fit:
            c_mu = fit["walker_c_mu"].reshape(-1, post.B_MU.shape[1])
            c_w = fit["walker_c_w"].reshape(-1, post.B_W.shape[1])
            rows = np.linspace(0, len(c_mu) - 1, N_DRAWS, dtype=int)
            draws.extend(zip(c_mu[rows], c_w[rows]))
    return draws


def cohort(z_mu, z_w, rng, n):
    eps = rng.normal(size=(post.N_PATIENTS, post.P)) @ post.L_R.T
    y, indices = post.outputs_from_z(z_mu, z_w, eps, rng.random(n))
    y = y[indices]
    cd8 = y[:, 2]
    cd163 = y[:, 18] / (1 + y[:, 14])
    return np.log10(np.column_stack((cd8, cd163)))


def statistics(x):
    q = np.quantile(x, (0.1, 0.5, 0.9), axis=0).T.ravel()
    return np.r_[q, np.corrcoef(x.T)[0, 1]]


def intervals(samples, observed):
    low, median, high = np.quantile(samples, (0.05, 0.5, 0.95), axis=0)
    z = (observed - samples.mean(0)) / samples.std(0, ddof=1)
    return low, median, high, z


def main():
    observed_points = np.loadtxt(SOURCE, delimiter=",")
    observed = statistics(observed_points)
    rng = np.random.default_rng(20260906)

    posterior_points = []
    posterior = []
    for c_mu, c_w in coordinates():
        z_mu, z_w = post.recover(c_mu, c_w, rng)
        points = cohort(z_mu, z_w, rng, len(observed_points))
        posterior_points.append(points)
        posterior.append(statistics(points))

    prior = []
    for _ in posterior:
        points = cohort(rng.normal(size=post.P), rng.normal(size=post.P),
                        rng, len(observed_points))
        prior.append(statistics(points))

    predictions = {"Prior": np.asarray(prior),
                   "Posterior": np.asarray(posterior)}
    OUTPUT.parent.mkdir(exist_ok=True)
    with open(OUTPUT.with_suffix(".csv"), "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("model", "metric", "observed", "low", "median", "high",
                         "standardized_residual", "inside_90"))
        for model, samples in predictions.items():
            low, median, high, z = intervals(samples, observed)
            for values in zip(METRICS, observed, low, median, high, z):
                writer.writerow((model, *values, values[2] <= values[1] <= values[4]))

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    panels = ((observed_points, "Digitized Figure 6a"),
              (posterior_points[0], "One posterior-predictive cohort"))
    limits = (min(x[:, 0].min() for x, _ in panels),
              max(x[:, 0].max() for x, _ in panels),
              min(x[:, 1].min() for x, _ in panels),
              max(x[:, 1].max() for x, _ in panels))
    for ax, (points, title) in zip(axes[:2], panels):
        ax.scatter(*points.T, s=8, alpha=0.45)
        ax.set(xlim=limits[:2], ylim=limits[2:], title=title,
               xlabel="log10 CD8 cells/mm²", ylabel="log10 CD163 cells/mm²")
        ax.text(0.04, 0.94, f"r = {np.corrcoef(points.T)[0, 1]:.2f}",
                transform=ax.transAxes, va="top")

    ax = axes[2]
    y = np.arange(len(METRICS))[::-1]
    for offset, (model, color) in zip((-0.12, 0.12),
                                      (("Prior", "0.6"), ("Posterior", "C0"))):
        low, median, high, _ = intervals(predictions[model], observed)
        ax.hlines(y + offset, low, high, color=color, lw=2, label=model)
        ax.plot(median, y + offset, "o", color=color, ms=4)
    ax.plot(observed, y, "D", color="black", ms=4, label="Observed")
    ax.set_yticks(y, METRICS)
    ax.set_title("External predictive statistics")
    ax.grid(axis="x", color="0.9")
    ax.legend(frameon=False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)

    fig.suptitle("External validation: Sivakumar et al. (2025)")
    fig.tight_layout()
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=200)
    print(f"saved {OUTPUT}.png and {OUTPUT}.csv")


if __name__ == "__main__":
    main()
