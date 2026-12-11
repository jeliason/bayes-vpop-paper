"""Summarize one small-model fit."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from numpyro.diagnostics import effective_sample_size, split_gelman_rubin

from small_benchmark import (
    ARTIFACT_DIR,
    DEFAULT_CONFIG,
    functionals_from_patients,
    standardized_population_parameters,
)


def diagnostics(path):
    with np.load(path) as fit:
        if "walker_z_mu" in fit:
            acceptance = np.asarray(fit["diagnostic_mean_accept_prob"])
            return {
                "draws": int(fit["samples_per_walker"]),
                "walkers": int(fit["num_walkers"]),
                "mean_acceptance": float(acceptance.mean()),
                "wall_seconds": float(fit["wall_seconds"]),
            }
        ess, rhat = [], []
        for name in (("c_mu", "c_w") if "reconstruction_seed" in fit
                     else ("z_mu", "z_w")):
            values = fit[name][None, ...]
            ess.extend(np.asarray(effective_sample_size(values)).ravel())
            rhat.extend(np.asarray(split_gelman_rubin(values)).ravel())

        steps = fit["diagnostic_num_steps"]
        return {
            "draws": len(steps),
            "divergences": int(fit["diagnostic_diverging"].sum()),
            "mean_acceptance": float(fit["diagnostic_accept_prob"].mean()),
            "median_steps": float(np.median(steps)),
            "maximum_steps": int(steps.max()),
            "maximum_depth_fraction": float(np.mean(steps == 1023)),
            "minimum_ess": float(np.min(ess)),
            "maximum_split_rhat": float(np.max(rhat)),
            "wall_seconds": float(fit["wall_seconds"]) if "wall_seconds" in fit else None,
        }


def exact_functionals(path, benchmark=ARTIFACT_DIR / "benchmark.json"):
    config = json.loads(DEFAULT_CONFIG.read_text())
    design = config["small_model"]
    settings = design["posterior_evaluation"]
    with np.load(path) as fit:
        count = min(settings["posterior_draws"], len(fit["z_mu"]))
        index = np.linspace(0, len(fit["z_mu"]) - 1, count, dtype=int)
        z_mu, z_w = fit["z_mu"][index], fit["z_w"][index]
        metadata = {
            name: fit[name].tolist()
            for name in ("center", "corpus_index", "truth", "n", "replicate")
        }
        if "assumed_cohort_sizes" in fit:
            metadata["assumed_cohort_sizes"] = fit["assumed_cohort_sizes"].tolist()
        if "population_prior" in fit:
            metadata["population_prior"] = fit["population_prior"].item()
        metadata["initialization"] = (
            fit["initialization"].item() if "initialization" in fit else "default"
        )
        reconstruction = (json.loads(str(fit["reconstruction_provenance"]))
                          if "reconstruction_provenance" in fit else None)

    rng = np.random.default_rng(settings["patient_seed"])
    noise = rng.normal(size=(settings["patients_per_draw"], 8))
    values = {item["id"]: [] for item in design["primary_population_functionals"]}
    for number, (center_z, width_z) in enumerate(zip(z_mu, z_w), 1):
        mu, omega = standardized_population_parameters(center_z, width_z)
        theta = np.exp(mu + omega * noise)
        result = functionals_from_patients(design, theta)
        for name, value in result.items():
            values[name].append(value)
        if number % 25 == 0 or number == count:
            print(f"exact functionals {number}/{count}", flush=True)

    truth = json.loads(benchmark.read_text())[
        "truth_functionals"
    ][metadata["truth"]]
    tail = (1 - config["reporting"]["interval_probability"]) / 2
    summaries = {}
    for name, draws in values.items():
        low, high = np.quantile(draws, (tail, 1 - tail))
        summaries[name] = {
            "truth": truth[name],
            "draws": draws,
            "mean": float(np.mean(draws)),
            "lower": float(low),
            "upper": float(high),
            "width": float(high - low),
            "covered": bool(low <= truth[name] <= high),
        }
    return {
        "fit": metadata,
        "diagnostics": diagnostics(path),
        "evaluation": settings,
        "source_fit_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "reconstruction": reconstruction,
        "functionals": summaries,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("--benchmark", type=Path, default=ARTIFACT_DIR / "benchmark.json")
    parser.add_argument("--functionals", action="store_true")
    args = parser.parse_args()
    if args.functionals:
        report = exact_functionals(args.fit, args.benchmark)
        output = args.fit.with_name(f"{args.fit.stem}_summary.json")
        output.write_text(json.dumps(report, indent=2) + "\n")
        print("saved", output)
        return
    for name, value in diagnostics(args.fit).items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
