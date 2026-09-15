"""Check inverse-CDF sampling against a known conditioned distribution."""

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/weighted_resampling_check.json"


def logistic(x):
    return 1 / (1 + np.exp(-x))


def summaries(x):
    return np.array([x.mean(), x.std(), *np.quantile(x, (.1, .5, .9))])


def main():
    grid = np.linspace(-7, 7, 500_001)
    density = np.exp(-grid**2 / 2) * logistic(1.5 * (grid - .4))
    density /= np.trapezoid(density, grid)
    cdf = np.cumsum(density)
    cdf /= cdf[-1]
    reference = np.array([
        np.trapezoid(grid * density, grid),
        np.sqrt(np.trapezoid(grid**2 * density, grid)
                - np.trapezoid(grid * density, grid) ** 2),
        *np.interp((.1, .5, .9), cdf, grid),
    ])

    estimates = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        candidates = rng.normal(size=2_000)
        weights = logistic(1.5 * (candidates - .4))
        uniforms = rng.random(100_000)
        index = np.searchsorted(np.cumsum(weights), uniforms * weights.sum())
        estimates.append(summaries(candidates[index]))

    estimates = np.asarray(estimates)
    error = estimates - reference
    result = {
        "summaries": ["mean", "sd", "q10", "median", "q90"],
        "reference": reference.tolist(),
        "mean_estimate": estimates.mean(axis=0).tolist(),
        "mean_absolute_error": np.abs(error).mean(axis=0).tolist(),
        "maximum_absolute_error": np.abs(error).max(axis=0).tolist(),
        "candidate_patients": 2_000,
        "resampled_patients": 100_000,
        "replicates": len(estimates),
    }
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
