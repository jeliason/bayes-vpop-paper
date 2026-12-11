"""Synthetic-data utilities for the Kirschner--Panetta benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from small_model import PARAMETER_NAMES, REFERENCE_PARAMETERS, simulate


ROOT = Path(__file__).parent
DEFAULT_CONFIG = ROOT / "config/evaluation.json"
ARTIFACT_DIR = ROOT / "artifacts/small_model"
FIT_DIR = ARTIFACT_DIR / "fits"
STATE_INDEX = {"effector_cells": 0, "tumor_cells": 1, "il2": 2}
OUTPUT_LABELS = tuple(
    (scenario, day, state)
    for scenario in ("untreated", "adoptive", "adoptive_il2")
    for day in (15.0, 20.0)
    for state in STATE_INDEX
)


def load_design(path=DEFAULT_CONFIG):
    return json.loads(Path(path).read_text())["small_model"]


def population_parameters(design, truth):
    specification = design["population_truths"]
    values = specification[truth]
    z_mu = np.array([values["center_z"].get(name, 0.0) for name in PARAMETER_NAMES])
    z_width = np.array([
        values["log_width_z"].get(name, 0.0) for name in PARAMETER_NAMES
    ])
    return standardized_population_parameters(z_mu, z_width)


def standardized_population_parameters(z_mu, z_width):
    reference = np.array([REFERENCE_PARAMETERS[name] for name in PARAMETER_NAMES])
    return np.log(reference) + 0.4 * z_mu, np.exp(np.log(0.30) + 0.35 * z_width)


def draw_patients(design, truth, n, rng):
    mu, width = population_parameters(design, truth)
    return np.exp(mu + width * rng.normal(size=(n, len(mu))))


def initial_state(design):
    return tuple(design["initial_state"][name] for name in STATE_INDEX)


def transformed_states(design, theta, scenario, day):
    treatment = design["scenarios"][scenario]
    values = np.empty((len(theta), len(STATE_INDEX)))
    for i, patient in enumerate(theta):
        parameters = dict(zip(PARAMETER_NAMES, patient))
        values[i] = simulate(
            parameters,
            initial_state(design),
            (0.0, day),
            s1=treatment["s1"],
            s2=treatment["s2"],
        )[-1]
    return np.log10(1.0 + values)


def emulator_training_data(design, theta):
    values = np.empty((len(theta), len(OUTPUT_LABELS)))
    initial = initial_state(design)
    for i, patient in enumerate(theta):
        parameters = dict(zip(PARAMETER_NAMES, patient))
        columns = []
        for scenario in ("untreated", "adoptive", "adoptive_il2"):
            treatment = design["scenarios"][scenario]
            trajectory = simulate(
                parameters, initial, (0.0, 15.0, 20.0),
                s1=treatment["s1"], s2=treatment["s2"],
            )
            columns.extend(trajectory[1:].ravel())
        values[i] = columns
    return np.log10(1.0 + values)


def summarize(values, specification):
    kind = specification["statistic"]
    if kind == "mean":
        return float(np.mean(values))
    if kind == "sd":
        return float(np.std(values, ddof=1))
    if kind == "median":
        return float(np.median(values))
    if kind == "quantile":
        return float(np.quantile(values, specification["q"]))
    if kind == "iqr":
        return float(np.quantile(values, 0.75) - np.quantile(values, 0.25))
    raise ValueError(f"unknown statistic: {kind}")


def generate_corpus(design, truth, n, replicate, seed):
    definitions = design["calibration_corpus"]["cohorts"]
    sizes = [n] * len(definitions) if isinstance(n, int) else list(n)
    if len(sizes) != len(definitions) or any(size < 2 for size in sizes):
        raise ValueError("Each cohort needs a sample size of at least two")
    size_seed = [n] if isinstance(n, int) else sizes
    rng = np.random.default_rng(np.random.SeedSequence(
        [seed, *size_seed, replicate, truth == "perturbed"]
    ))
    cohorts = []
    for cohort, size in zip(definitions, sizes, strict=True):
        theta = draw_patients(design, truth, size, rng)
        states = transformed_states(
            design, theta, cohort["scenario"], cohort["day"]
        )
        statistics = []
        for specification in cohort["summaries"]:
            if specification["scale"] != "log10_1p":
                raise ValueError("small benchmark supports only log10_1p")
            value = summarize(states[:, STATE_INDEX[specification["state"]]],
                              specification)
            statistics.append(specification | {"value": value})
        cohorts.append({
            "id": cohort["id"],
            "scenario": cohort["scenario"],
            "day": cohort["day"],
            "n": size,
            "statistics": statistics,
        })
    return {"truth": truth, "n": n, "replicate": replicate, "cohorts": cohorts}


def population_functionals(design, truth, patients, seed):
    rng = np.random.default_rng(seed)
    theta = draw_patients(design, truth, patients, rng)
    return functionals_from_patients(design, theta)


def functionals_from_patients(design, theta):
    outputs = {}
    for functional in design["primary_population_functionals"]:
        scenarios = ([functional["scenario"]] if "scenario" in functional else
                     [functional["scenario_a"], functional["scenario_b"]])
        for scenario in scenarios:
            key = scenario, functional["day"]
            if key not in outputs:
                outputs[key] = transformed_states(
                    design, theta, scenario, functional["day"]
                )

    results = {}
    for functional in design["primary_population_functionals"]:
        kind = functional["functional"]
        column = STATE_INDEX[functional["state"]]
        if kind == "paired_probability":
            a = outputs[(functional["scenario_a"], functional["day"])][:, column]
            b = outputs[(functional["scenario_b"], functional["day"])][:, column]
            value = np.mean(a - b >= functional["threshold"])
        else:
            values = outputs[(functional["scenario"], functional["day"])][:, column]
            specification = {"statistic": kind, **functional}
            value = summarize(values, specification)
        results[functional["id"]] = float(value)
    return results
