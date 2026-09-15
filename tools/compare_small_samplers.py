"""Compare matched AIES and NUTS benchmark posteriors."""

import json
from pathlib import Path

import numpy as np

from small_benchmark import FIT_DIR


PRIMARY = FIT_DIR / "finite_030_summary.json"
AIES = FIT_DIR / "computational/finite_030_aies_summary.json"
OUTPUT = Path(__file__).resolve().parents[1] / "artifacts/sampler_comparison.json"


def comparison():
    nuts = json.loads(PRIMARY.read_text())
    aies = json.loads(AIES.read_text())
    functionals = {}
    for name, reference in nuts["functionals"].items():
        comparison = aies["functionals"][name]
        scale = np.std(reference["draws"], ddof=1)
        functionals[name] = {
            "mean_difference_primary_sd": (
                comparison["mean"] - reference["mean"]
            ) / scale,
            "lower_difference_primary_sd": (
                comparison["lower"] - reference["lower"]
            ) / scale,
            "upper_difference_primary_sd": (
                comparison["upper"] - reference["upper"]
            ) / scale,
            "intervals_overlap": (
                comparison["lower"] <= reference["upper"]
                and reference["lower"] <= comparison["upper"]
            ),
        }

    with (
        np.load(FIT_DIR / "finite_030.npz") as primary_fit,
        np.load(FIT_DIR / "computational/finite_030_aies.npz") as fit,
    ):
        half_differences = []
        mean_differences, sd_ratios = [], []
        for name in ("z_mu", "z_w"):
            primary_draws, draws = primary_fit[name], fit[name]
            pooled_sd = np.sqrt(
                (primary_draws.var(axis=0, ddof=1) + draws.var(axis=0, ddof=1)) / 2
            )
            mean_differences.extend(
                np.abs(draws.mean(axis=0) - primary_draws.mean(axis=0)) / pooled_sd
            )
            sd_ratios.extend(
                draws.std(axis=0, ddof=1) / primary_draws.std(axis=0, ddof=1)
            )
        for name in ("walker_z_mu", "walker_z_w"):
            draws = fit[name]
            midpoint = draws.shape[1] // 2
            scale = draws.reshape(-1, draws.shape[-1]).std(axis=0, ddof=1)
            difference = (
                draws[:, midpoint:].mean(axis=(0, 1))
                - draws[:, :midpoint].mean(axis=(0, 1))
            ) / scale
            half_differences.extend(np.abs(difference))

    result = {
        "functionals": functionals,
        "maximum_absolute_mean_difference_primary_sd": float(max(
            abs(x["mean_difference_primary_sd"]) for x in functionals.values()
        )),
        "maximum_absolute_half_mean_difference_posterior_sd": float(max(
            half_differences
        )),
        "population_coordinates": {
            "maximum_absolute_mean_difference_pooled_sd": float(max(
                mean_differences
            )),
            "minimum_sd_ratio": float(min(sd_ratios)),
            "maximum_sd_ratio": float(max(sd_ratios)),
        },
        "aies_diagnostics": aies["diagnostics"],
    }
    return result


def main():
    result = comparison()
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
