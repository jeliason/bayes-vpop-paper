"""Plot population learning and diagnosed-patient heterogeneity."""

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
CHAINS = ROOT / f"artifacts/posterior_{TAG}_chain*.npz"
OUT = ROOT / "output"
DRAWS_PER_CHAIN = 25
QUANTILES = (0.1, 0.5, 0.9)
EPS = post.patient_residuals()
UNIFORMS = (np.arange(post.N_PATIENTS) + 0.5) / post.N_PATIENTS

BASELINE = (
    ("CD8/Treg balance", 8),
    ("Terminally exhausted CD8", 6),
    ("Progenitor-exhausted CD8", 7),
    ("M1/M2 ratio", 14),
    ("APC maturation ratio", 1),
    ("Collagen fraction", 12),
    ("iCAF fraction of CAFs", 13),
    ("Diameter growth (cm/year)", 24),
)


def posterior_draws():
    out = []
    for path in sorted(glob.glob(str(CHAINS))):
        with np.load(path) as fit:
            c_mu = fit["walker_c_mu"].reshape(-1, post.B_MU.shape[1])
            c_w = fit["walker_c_w"].reshape(-1, post.B_W.shape[1])
            rows = np.linspace(0, len(c_mu) - 1, DRAWS_PER_CHAIN, dtype=int)
            out.extend(zip(c_mu[rows], c_w[rows]))
    if not out:
        raise FileNotFoundError(CHAINS)
    return out


def population_summaries(z_mu, z_w):
    candidates, indices = post.outputs_from_z(z_mu, z_w, EPS, UNIFORMS)
    y = candidates[indices]
    baseline = np.stack([y[:, index] for _, index in BASELINE], axis=1)

    cd8_g, exh_g, treg_g = y[:, 26], y[:, 27], y[:, 30]
    cd8_n, exh_n, treg_n = y[:, 32], y[:, 33], y[:, 37]
    delta_n = np.log2((cd8_n / treg_n) / (cd8_g / treg_g))
    treatment = np.stack(
        [cd8_g, cd8_n, treg_g, treg_n, exh_g, exh_n, delta_n], axis=1
    )
    return (
        np.quantile(baseline, QUANTILES, axis=0),
        np.quantile(treatment, QUANTILES, axis=0),
    )


def interval(ax, values, labels, colors=None):
    low, center, high = np.quantile(values, (0.05, 0.5, 0.95), axis=0)
    y = np.arange(len(labels))[::-1]
    colors = colors or ["C0"] * len(labels)
    for yi, lo, mid, hi, color in zip(y, low, center, high, colors):
        ax.plot((lo, hi), (yi, yi), color=color, lw=2)
        ax.plot(mid, yi, "o", color=color, ms=5)
    ax.set_yticks(y, labels)
    ax.grid(axis="x", color="0.9")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)


def parameter_figure(recovered):
    mu, log_omega = zip(*[
        post.parameters_from_z(z_mu, z_w) for z_mu, z_w in recovered
    ])
    fit = {"mu": np.asarray(mu), "log_omega": np.asarray(log_omega)}
    prior_sd = {
        "mu": np.sqrt(np.diag(post.SIGMA_MU)),
        "log_omega": np.sqrt(np.diag(post.SIGMA_W)),
    }
    rows = []
    held = set(post.HELD)
    for kind, values in fit.items():
        mean, sd = values.mean(0), values.std(0, ddof=1)
        reference = post.MU0 if kind == "mu" else post.LOG_OMEGA0
        shift = (mean - reference) / prior_sd[kind]
        contraction = 1 - (sd / prior_sd[kind]) ** 2
        for j, name in enumerate(post.PARAM_NAMES):
            if j not in held:
                rows.append((kind, name, shift[j], contraction[j]))

    OUT.mkdir(exist_ok=True)
    with open(OUT / f"pdac_parameter_learning_{TAG}.csv", "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("type", "parameter", "standardized_shift", "contraction"))
        writer.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    for ax, (kind, title) in zip(
        axes, (("mu", "Population centers"), ("log_omega", "Population widths"))
    ):
        selected = [row for row in rows if row[0] == kind]
        x = np.asarray([row[2] for row in selected])
        y = np.asarray([row[3] for row in selected])
        ax.scatter(x, y, s=15, alpha=0.55)
        score = np.abs(x) + np.maximum(y, 0)
        for j in np.argsort(score)[-4:]:
            ax.annotate(selected[j][1], (x[j], y[j]), fontsize=7,
                        xytext=(3, 3), textcoords="offset points")
        ax.axhline(0, color="0.4", lw=0.8)
        ax.axvline(0, color="0.4", lw=0.8)
        ax.set_title(title)
        ax.set_xlabel("Posterior mean shift (prior SD)")
    axes[0].set_ylabel("Variance contraction")
    fig.suptitle("Prior-to-posterior population learning")
    fig.tight_layout()
    fig.savefig(OUT / f"pdac_parameter_learning_{TAG}.png", dpi=200)
    plt.close(fig)


def population_figures(draws):
    baseline, treatment = zip(*[
        population_summaries(c_mu, c_w) for c_mu, c_w in draws
    ])
    baseline, treatment = np.asarray(baseline), np.asarray(treatment)

    fig, axes = plt.subplots(4, 2, figsize=(11, 13))
    for ax, (name, _), values in zip(axes.flat, BASELINE, baseline.transpose(2, 0, 1)):
        interval(ax, values, ("Population q10", "Population median", "Population q90"))
        ax.set_title(name, loc="left")
    fig.suptitle("Baseline heterogeneity across posterior diagnosed populations")
    fig.tight_layout()
    fig.savefig(OUT / f"pdac_baseline_heterogeneity_{TAG}.png", dpi=200)
    plt.close(fig)

    panels = (
        ("Tumor CD8 fraction", (0, 1)),
        ("Tumor Treg fraction", (2, 3)),
        ("Exhausted CD8 fraction", (4, 5)),
        ("Nivolumab effect on CD8/Treg balance", (6,)),
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (title, columns) in zip(axes.flat, panels):
        values, labels, colors = [], [], []
        for q, qname in enumerate(("q10", "median", "q90")):
            for column in columns:
                values.append(treatment[:, q, column])
                arm = "GVAX" if column % 2 == 0 else "GVAX + nivolumab"
                labels.append(qname if len(columns) == 1 else f"{arm} {qname}")
                colors.append("C0" if column % 2 == 0 else "C1")
        interval(ax, np.stack(values, axis=1), labels, colors)
        ax.set_title(title, loc="left")
    axes[1, 1].set_xlabel("Paired log2 fold change")
    fig.suptitle("Paired treatment-response heterogeneity")
    fig.tight_layout()
    fig.savefig(OUT / f"pdac_treatment_heterogeneity_{TAG}.png", dpi=200)
    plt.close(fig)


def main():
    rng = np.random.default_rng(20260906)
    draws = posterior_draws()
    recovered = [post.recover(c_mu, c_w, rng) for c_mu, c_w in draws]
    parameter_figure(recovered)
    population_figures(recovered)
    print(f"saved PDAC posterior figures under {OUT}")


if __name__ == "__main__":
    main()
