"""Equal-weight summary-matching VPop baseline."""

from __future__ import annotations

import numpy as np

from small_benchmark import OUTPUT_LABELS, summarize


def calibration_statistics(outputs, cohorts):
    columns = {label: i for i, label in enumerate(OUTPUT_LABELS)}
    values = []
    for cohort in cohorts:
        for item in cohort["statistics"]:
            column = columns[(cohort["scenario"], cohort["day"], item["state"])]
            values.append(summarize(outputs[:, column], item))
    return np.asarray(values)


def exact_functionals(design, outputs):
    columns = {label: i for i, label in enumerate(OUTPUT_LABELS)}
    values = {}
    for item in design["primary_population_functionals"]:
        state = item["state"]
        if item["functional"] == "paired_probability":
            a = outputs[:, columns[(item["scenario_a"], item["day"], state)]]
            b = outputs[:, columns[(item["scenario_b"], item["day"], state)]]
            value = np.mean(a - b >= item["threshold"])
        else:
            column = columns[(item["scenario"], item["day"], state)]
            value = summarize(outputs[:, column], {"statistic": item["functional"], **item})
        values[item["id"]] = float(value)
    return values


def select_vpop(outputs, cohorts, size, seed, annealing_steps, greedy_steps,
                allow_repeats=False):
    """Select an equal-weight subset by one-for-one simulated-annealing swaps."""
    rng = np.random.default_rng(seed)
    target = np.asarray([
        item["value"] for cohort in cohorts for item in cohort["statistics"]
    ])
    selected = rng.choice(len(outputs), size=size, replace=allow_repeats)
    included = np.zeros(len(outputs), dtype=bool)
    included[selected] = True

    def candidate():
        value = rng.integers(len(outputs))
        while not allow_repeats and included[value]:
            value = rng.integers(len(outputs))
        return value

    def loss(index):
        residual = calibration_statistics(outputs[index], cohorts) - target
        return float(residual @ residual)

    current = best_loss = loss(selected)
    best = selected.copy()
    trial = selected.copy()

    deltas = []
    for _ in range(100):
        position = rng.integers(size)
        proposed_patient = candidate()
        trial[position] = proposed_patient
        deltas.append(max(loss(trial) - current, 0.0))
        trial[position] = selected[position]
    positive = np.asarray(deltas)[np.asarray(deltas) > 0]
    temperature = np.median(positive) / -np.log(0.5) if len(positive) else 1e-6
    cooling = (1e-4 ** (1 / max(annealing_steps - 1, 1)))

    for step in range(annealing_steps + greedy_steps):
        position = rng.integers(size)
        old = selected[position]
        proposed_patient = candidate()
        trial[position] = proposed_patient
        proposed = loss(trial)
        delta = proposed - current
        accept = delta < 0
        if step < annealing_steps:
            accept |= rng.random() < np.exp(-max(delta, 0.0) / temperature)
            temperature *= cooling
        if accept:
            selected[position] = proposed_patient
            if not allow_repeats:
                included[old] = False
                included[proposed_patient] = True
            current = proposed
            if current < best_loss:
                best_loss, best = current, selected.copy()
        trial[position] = selected[position]
    return best, best_loss


def weight_diagnostics(selected, candidates):
    weights = np.bincount(selected, minlength=candidates) / len(selected)
    return float(1 / np.sum(weights**2)), float(np.max(weights))
