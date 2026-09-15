"""Prior-predictive check for the Kirschner--Panetta benchmark design."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from small_model import PARAMETER_NAMES, REFERENCE_PARAMETERS, simulate


CONFIG = json.loads(
    (Path(__file__).resolve().parents[1] / "config/evaluation.json").read_text()
)["small_model"]
INITIAL_STATE = tuple(
    CONFIG["initial_state"][name] for name in ("effector_cells", "tumor_cells", "il2")
)
READOUT_TIMES = (0.0, *CONFIG["readout_days"])
SCENARIOS = {
    name: (values["s1"], values["s2"])
    for name, values in CONFIG["scenarios"].items()
}


def draw_patients(rng, populations, patients):
    reference = np.array([REFERENCE_PARAMETERS[name] for name in PARAMETER_NAMES])
    mu = np.log(reference) + 0.4 * rng.normal(size=(populations, len(reference)))
    omega = np.exp(np.log(0.30) + 0.35 * rng.normal(size=mu.shape))
    z = rng.normal(size=(populations, patients, len(reference)))
    return np.exp(mu[:, None, :] + omega[:, None, :] * z).reshape(-1, len(reference))


def quantiles(values):
    return dict(zip(("q05", "q25", "q50", "q75", "q95"),
                    map(float, np.quantile(values, (0.05, 0.25, 0.5, 0.75, 0.95)))))


def run_check(populations=20, patients=50, seed=20260830):
    theta = draw_patients(np.random.default_rng(seed), populations, patients)
    tumor = {name: np.full((len(theta), 2), np.nan) for name in SCENARIOS}
    failures = {name: 0 for name in SCENARIOS}

    for i, values in enumerate(theta):
        parameters = dict(zip(PARAMETER_NAMES, values))
        for name, (s1, s2) in SCENARIOS.items():
            try:
                trajectory = simulate(
                    parameters, INITIAL_STATE, READOUT_TIMES, s1=s1, s2=s2
                )
                tumor[name][i] = trajectory[1:, 1]
            except RuntimeError:
                failures[name] += 1

    scenarios = {}
    for name, values in tumor.items():
        valid = np.all(np.isfinite(values), axis=1)
        t20 = values[valid, 1]
        scenarios[name] = {
            "success_fraction": float(np.mean(valid)),
            "failures": failures[name],
            "log10_1p_tumor_day15": quantiles(np.log10(1.0 + values[valid, 0])),
            "log10_1p_tumor_day20": quantiles(np.log10(1.0 + t20)),
            "extinction_fraction_day20": float(np.mean(t20 < 1.0)),
            "capacity_fraction_day20": float(np.mean(t20 > 9e8)),
        }

    valid = np.all([
        np.all(np.isfinite(values), axis=1) for values in tumor.values()
    ], axis=0)
    untreated = np.log10(1.0 + tumor["untreated"][valid, 1])
    effects = {}
    for name in ("adoptive", "adoptive_il2"):
        reduction = untreated - np.log10(1.0 + tumor[name][valid, 1])
        effects[name] = {
            "log10_tumor_reduction_day20": quantiles(reduction),
            "fraction_reduction_at_least_0.5": float(np.mean(reduction >= 0.5)),
        }
    incremental = (
        np.log10(1.0 + tumor["adoptive"][valid, 1])
        - np.log10(1.0 + tumor["adoptive_il2"][valid, 1])
    )
    effects["combination_vs_adoptive"] = {
        "log10_tumor_reduction_day20": quantiles(incremental),
        "fraction_reduction_at_least_0.1": float(np.mean(incremental >= 0.1)),
    }

    untreated_summary = scenarios["untreated"]
    checks = {key: bool(value) for key, value in {
        "solver_success_at_least_0.99": min(
            item["success_fraction"] for item in scenarios.values()
        ) >= 0.99,
        "all_extinction_fractions_below_0.30": all(
            item["extinction_fraction_day20"] < 0.30
            for item in scenarios.values()
        ),
        "all_capacity_fractions_below_0.25": all(
            item["capacity_fraction_day20"] < 0.25
            for item in scenarios.values()
        ),
        "untreated_iqr_at_least_0.5_log10":
            untreated_summary["log10_1p_tumor_day20"]["q75"]
            - untreated_summary["log10_1p_tumor_day20"]["q25"] >= 0.5,
        "treatment_medians_are_positive": all(
            item["log10_tumor_reduction_day20"]["q50"] > 0.0
            for name, item in effects.items() if name != "combination_vs_adoptive"
        ),
        "combination_increment_fraction_at_least_0.25":
            effects["combination_vs_adoptive"]
            ["fraction_reduction_at_least_0.1"] >= 0.25,
    }.items()}
    return {
        "design": {
            "seed": seed,
            "populations": populations,
            "patients_per_population": patients,
            "initial_state_E_T_I": INITIAL_STATE,
            "readout_days": READOUT_TIMES[1:],
            "scenarios_s1_s2": SCENARIOS,
        },
        "scenarios": scenarios,
        "paired_effects": effects,
        "checks": checks,
        "passes": all(checks.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--populations", type=int, default=20)
    parser.add_argument("--patients", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20260830)
    args = parser.parse_args()
    print(json.dumps(run_check(args.populations, args.patients, args.seed), indent=2))


if __name__ == "__main__":
    main()
