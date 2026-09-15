"""Summarize reduced-model MCMC runs."""

import json
import os
from pathlib import Path

import numpy as np
from numpyro.diagnostics import effective_sample_size
from scipy.stats import norm, rankdata


ROOT = Path(__file__).resolve().parents[1]
TAG = os.environ.get("VPOP_FIT_TAG", "shared_production")
RUNS = int(os.environ.get("VPOP_NUM_RUNS", 4))


def rank_rhat(x):
    """Rank-normalized, folded split R-hat for independent chains."""
    shape = x.shape

    def normalize(values):
        flat = values.reshape(-1, shape[-1])
        ranks = rankdata(flat, axis=0)
        z = norm.ppf((ranks - 0.375) / (len(flat) + 0.25))
        return z.reshape(shape)

    def split_rhat(values):
        half = values.shape[1] // 2
        values = np.concatenate([values[:, :half], values[:, -half:]], axis=0)
        chain_mean = values.mean(axis=1)
        between = values.shape[1] * chain_mean.var(axis=0, ddof=1)
        within = values.var(axis=1, ddof=1).mean(axis=0)
        variance = ((values.shape[1] - 1) * within + between) / values.shape[1]
        return np.sqrt(variance / within)

    bulk = split_rhat(normalize(x))
    folded = np.abs(x - np.median(x, axis=(0, 1), keepdims=True))
    return np.maximum(bulk, split_rhat(normalize(folded)))


def autocorrelation_time(x, c=5):
    """Integrated autocorrelation time for iteration-by-coordinate values."""
    centered = x - x.mean(axis=0)
    fft = np.fft.rfft(centered, n=2 * len(x), axis=0)
    acf = np.fft.irfft(fft * fft.conjugate(), axis=0)[:len(x)].real
    acf /= acf[0]
    tau = 2 * np.cumsum(acf, axis=0) - 1
    windows = []
    for j in range(tau.shape[1]):
        stop = np.flatnonzero(np.arange(len(x)) >= c * tau[:, j])
        windows.append(stop[0] if len(stop) else len(x) - 1)
    return tau[windows, np.arange(tau.shape[1])]


def coordinate_names(fit):
    mu = fit["walker_c_mu"] if "walker_c_mu" in fit else fit["c_mu"]
    width = fit["walker_c_w"] if "walker_c_w" in fit else fit["c_w"]
    return [
        *(f"c_mu[{i}]" for i in range(mu.shape[-1])),
        *(f"c_w[{i}]" for i in range(width.shape[-1])),
    ]


def main():
    fits = [np.load(ROOT / f"artifacts/posterior_{TAG}_chain{i}.npz")
            for i in range(RUNS)]
    grouped = "walker_c_mu" in fits[0]

    if not grouped:
        values = np.stack([
            np.concatenate([fit["c_mu"], fit["c_w"]], axis=-1)
            for fit in fits
        ])
        rhat = rank_rhat(values)
        report = {
            "tag": TAG,
            "independent_chains": RUNS,
            "draws_per_chain": values.shape[1],
            "maximum_rank_rhat": float(rhat.max()),
            "minimum_ess": float(np.min(effective_sample_size(values))),
        }
    else:
        values = [
            np.concatenate([fit["walker_c_mu"], fit["walker_c_w"]], axis=-1)
            for fit in fits
        ]
        if not all(np.isfinite(x).all() for x in values):
            raise ValueError("posterior samples contain non-finite values")
        labels = coordinate_names(fits[0])
        summaries = {
            "mean": np.stack([x.mean(axis=0) for x in values]),
            "sd": np.stack([x.std(axis=0) for x in values]),
            "median": np.stack([np.median(x, axis=0) for x in values]),
        }
        rhats = {name: rank_rhat(x) for name, x in summaries.items()}
        worst = sorted(
            ({"summary": summary, "coordinate": labels[i], "rhat": float(value)}
             for summary, x in rhats.items() for i, value in enumerate(x)),
            key=lambda item: item["rhat"], reverse=True,
        )[:10]
        # Randomized AIES splits permute walker slots, so diagnose each whole
        # ensemble using permutation-invariant summaries over its walkers.
        taus = np.stack([autocorrelation_time(x.mean(axis=0)) for x in values])
        run_means = np.stack([x.mean(axis=(0, 1)) for x in values])
        pooled = np.concatenate(values).reshape(-1, run_means.shape[1])
        run_spread = np.ptp(run_means, axis=0) / pooled.std(axis=0)
        draws = values[0].shape[1]
        mean_variance = summaries["mean"].var(axis=1, ddof=1)
        mcse = np.sqrt(np.sum(mean_variance * taus / draws, axis=0)) / RUNS
        relative_mcse = mcse / pooled.std(axis=0)
        acceptance = np.asarray([
            fit["diagnostic_mean_accept_prob"] for fit in fits
        ])
        report = {
            "tag": TAG,
            "independent_ensembles": RUNS,
            "walkers_per_ensemble": values[0].shape[0],
            "draws_per_walker": draws,
            "mean_acceptance": (
                None if np.all(np.isnan(acceptance))
                else float(np.nanmean(acceptance))
            ),
            "maximum_ensemble_summary_rhat": float(max(x.max() for x in rhats.values())),
            "summary_coordinates_rhat_above_1.01": int(sum(
                np.sum(x > 1.01) for x in rhats.values()
            )),
            "worst_ensemble_summary_rhat": worst,
            "per_ensemble_maximum_tau": [float(x.max()) for x in taus],
            "per_ensemble_median_tau": [float(np.median(x)) for x in taus],
            "minimum_chain_length_over_tau": float(np.min(draws / taus)),
            "minimum_total_effective_ensemble_iterations": float(np.min(
                np.sum(draws / taus, axis=0)
            )),
            "maximum_mean_mcse_pooled_sd": float(relative_mcse.max()),
            "median_mean_mcse_pooled_sd": float(np.median(relative_mcse)),
            "autocorrelation_estimate_reliable": bool(np.all(draws >= 50 * taus)),
            "maximum_run_mean_range_sd": float(run_spread.max()),
            "median_run_mean_range_sd": float(np.median(run_spread)),
        }

    path = ROOT / f"artifacts/posterior_{TAG}_summary.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    print("saved", path, flush=True)


if __name__ == "__main__":
    main()
