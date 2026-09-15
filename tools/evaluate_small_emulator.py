"""Compare emulated and exact small-model likelihood summaries."""

from __future__ import annotations

import json

import jax.numpy as jnp
import numpy as np

from small_benchmark import (
    ARTIFACT_DIR,
    OUTPUT_LABELS,
    draw_patients,
    emulator_training_data,
    load_design,
    summarize,
)
from small_emulator import load, predict


OUTPUT = ARTIFACT_DIR / "emulator_summary_metrics.json"


def evaluate(design, truth, seed):
    n = design["emulator"]["summary_validation_patients"]
    theta = draw_patients(design, truth, n, np.random.default_rng(seed))
    exact = emulator_training_data(design, theta)
    emulated = np.asarray(predict(load(), jnp.asarray(np.log(theta))))
    columns = {label: i for i, label in enumerate(OUTPUT_LABELS)}
    results = []
    for cohort in design["calibration_corpus"]["cohorts"]:
        for specification in cohort["summaries"]:
            column = columns[(cohort["scenario"], cohort["day"],
                              specification["state"])]
            observed = summarize(exact[:, column], specification)
            fitted = summarize(emulated[:, column], specification)
            results.append({
                "cohort": cohort["id"],
                "state": specification["state"],
                "statistic": specification["statistic"],
                "q": specification.get("q"),
                "exact": observed,
                "emulated": fitted,
                "error": fitted - observed,
            })
    return results


def main():
    design = load_design()
    seed = design["emulator"]["summary_validation_seed"]
    results = {
        truth: evaluate(design, truth, seed + i)
        for i, truth in enumerate(("reference", "perturbed"))
    }
    report = {
        "patients_per_truth": design["emulator"]["summary_validation_patients"],
        "maximum_absolute_error": max(
            abs(item["error"]) for values in results.values() for item in values
        ),
        "truths": results,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
