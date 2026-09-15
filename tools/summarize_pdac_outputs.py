"""Check MCMC agreement for the reported PDAC population outputs."""

import csv
import json
import os
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from tools import pdac_numpy as post
from tools.plot_pdac_posterior import BASELINE, population_summaries
from tools.summarize_reduced_fit import autocorrelation_time, rank_rhat


TAG = os.environ.get(
    "VPOP_FIT_TAG", "eligibility_weighted_delta_corrected_de_4k20k_slim"
)
N_DRAWS = int(os.environ.get("VPOP_OUTPUT_DRAWS", 200))
CHAINS = 4
QUANTILES = ("q10", "median", "q90")
TREATMENT = (
    "GVAX tumor CD8 fraction",
    "GVAX + nivolumab tumor CD8 fraction",
    "GVAX tumor Treg fraction",
    "GVAX + nivolumab tumor Treg fraction",
    "GVAX exhausted CD8 fraction",
    "GVAX + nivolumab exhausted CD8 fraction",
    "Nivolumab effect on CD8/Treg balance",
)


def labels():
    baseline = [f"{name} {q}" for q in QUANTILES for name, _ in BASELINE]
    treatment = [f"{name} {q}" for q in QUANTILES for name in TREATMENT]
    return baseline + treatment


def chain_values(chain):
    path = ROOT / f"artifacts/posterior_{TAG}_chain{chain}.npz"
    with np.load(path) as fit:
        n_walkers, n_iterations = fit["walker_c_mu"].shape[:2]
        iterations = np.linspace(0, n_iterations - 1, N_DRAWS, dtype=int)
        rng = np.random.default_rng(20260907 + chain)
        walkers = rng.integers(n_walkers, size=N_DRAWS)
        c_mu = fit["walker_c_mu"][walkers, iterations]
        c_w = fit["walker_c_w"][walkers, iterations]

    values = []
    for i, (mu, width) in enumerate(zip(c_mu, c_w), 1):
        z_mu, z_w = post.recover(mu, width, rng)
        baseline, treatment = population_summaries(z_mu, z_w)
        values.append(np.r_[baseline.ravel(), treatment.ravel()])
        if i % 25 == 0:
            print(f"chain {chain}: {i}/{N_DRAWS}", flush=True)
    return np.asarray(values)


def minimum_pairwise_overlap(values):
    low, high = np.quantile(values, (0.05, 0.95), axis=1)
    overlap = []
    for a, b in combinations(range(CHAINS), 2):
        shared = np.maximum(0, np.minimum(high[a], high[b])
                            - np.maximum(low[a], low[b]))
        overlap.append(shared / np.minimum(high[a] - low[a], high[b] - low[b]))
    return np.min(overlap, axis=0)


def main():
    values = np.stack([chain_values(chain) for chain in range(CHAINS)])
    names = labels()
    pooled = values.reshape(-1, values.shape[-1])
    pooled_sd = pooled.std(axis=0, ddof=1)
    rhat = rank_rhat(values)
    tau = np.stack([autocorrelation_time(chain) for chain in values])
    mean_range = np.ptp(values.mean(axis=1), axis=0) / pooled_sd
    mean_variance = values.var(axis=1, ddof=1)
    mcse = np.sqrt(np.sum(mean_variance * tau / N_DRAWS, axis=0)) / CHAINS
    relative_mcse = mcse / pooled_sd
    overlap = minimum_pairwise_overlap(values)

    rows = zip(names, rhat, tau.max(axis=0), mean_range, relative_mcse, overlap)
    csv_path = ROOT / f"output/pdac_output_diagnostics_{TAG}.csv"
    with open(csv_path, "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("output", "rhat", "maximum_tau", "mean_range_sd",
                         "mean_mcse_sd", "minimum_pairwise_90_interval_overlap"))
        writer.writerows(rows)

    report = {
        "tag": TAG,
        "independent_ensembles": CHAINS,
        "evaluated_draws_per_ensemble": N_DRAWS,
        "maximum_output_rhat": float(rhat.max()),
        "outputs_rhat_above_1.01": int(np.sum(rhat > 1.01)),
        "maximum_output_tau": float(tau.max()),
        "maximum_output_mean_range_sd": float(mean_range.max()),
        "median_output_mean_range_sd": float(np.median(mean_range)),
        "maximum_output_mean_mcse_sd": float(relative_mcse.max()),
        "median_output_mean_mcse_sd": float(np.median(relative_mcse)),
        "minimum_pairwise_90_interval_overlap": float(overlap.min()),
        "median_pairwise_90_interval_overlap": float(np.median(overlap)),
    }
    json_path = ROOT / f"artifacts/posterior_{TAG}_output_diagnostics.json"
    json_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    print(f"saved {csv_path} and {json_path}", flush=True)


if __name__ == "__main__":
    main()
