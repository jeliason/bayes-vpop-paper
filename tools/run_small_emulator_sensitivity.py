"""Run or summarize the S2 optimizer sensitivity experiment."""

import argparse
import hashlib
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from small_benchmark import OUTPUT_LABELS, load_design
from tools.train_small_emulator import OUTPUT, network, train


SETTINGS = (
    (512, 0.002),
    (256, 0.002),
    (1024, 0.002),
    (512, 0.001),
    (512, 0.004),
)
DEFAULT_RESULTS = OUTPUT.parent / "s2_sensitivity"


def incremental_metrics(design, arrays, layers):
    functional = next(
        entry for entry in design["primary_population_functionals"]
        if entry["id"] == "adoptive_il2_incremental_response_day20"
    )
    columns = [
        OUTPUT_LABELS.index((functional[key], functional["day"], functional["state"]))
        for key in ("scenario_a", "scenario_b")
    ]
    test = arrays["test"]
    inputs = jnp.asarray((arrays["X"][test] - arrays["x_mean"]) / arrays["x_sd"])
    params = [(arrays[f"W{i}"], arrays[f"b{i}"]) for i in range(layers)]
    predicted = np.asarray(network(params, inputs)) * arrays["y_sd"] + arrays["y_mean"]
    exact = arrays["Y"][test]
    a, b = columns
    predicted_difference = predicted[:, a] - predicted[:, b]
    exact_difference = exact[:, a] - exact[:, b]
    error = predicted_difference - exact_difference
    threshold = functional["threshold"]
    predicted_response = predicted_difference >= threshold
    exact_response = exact_difference >= threshold
    return {
        "incremental_difference_rmse_log10": float(np.sqrt(np.mean(error**2))),
        "incremental_difference_absolute_error_q95_log10": float(
            np.quantile(np.abs(error), 0.95)
        ),
        "incremental_response_exact_fraction": float(exact_response.mean()),
        "incremental_response_emulated_fraction": float(predicted_response.mean()),
        "incremental_response_disagreement_fraction": float(
            np.mean(predicted_response != exact_response)
        ),
    }


def run(task, data, results):
    setting, replicate = divmod(task, 3)
    batch_size, learning_rate = SETTINGS[setting]
    design = load_design()
    recipe = design["emulator"]
    recipe.update(
        seed=recipe["seed"] + replicate,
        batch_size=batch_size,
        learning_rate=learning_rate,
    )
    destination = results / f"task-{task:02d}.json"
    if destination.exists():
        raise FileExistsError(f"Result already exists: {destination}")
    with data.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
        source.seek(0)
        with np.load(source) as archive:
            X, Y = archive["X"], archive["Y"]
            splits = {key: archive[key] for key in ("train", "validation", "test")}
    arrays, metrics = train(design, X, Y, splits)
    metrics.update(incremental_metrics(design, arrays, len(recipe["hidden_layers"]) + 1))
    metrics.update(
        task=task,
        settings=recipe,
        data_sha256=digest,
        data_source=str(data.resolve()),
        split_sizes={key: len(indices) for key, indices in splits.items()},
        optimizer_steps=metrics["epochs_run"] * (
            (len(splits["train"]) + batch_size - 1) // batch_size
        ),
    )
    results.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    temporary.replace(destination)
    print(f"Saved {destination}")


def summarize(results):
    rows = [
        json.loads((results / f"task-{task:02d}.json").read_text())
        for task in range(3 * len(SETTINGS))
    ]
    if len({row["data_sha256"] for row in rows}) != 1:
        raise ValueError("Tasks used different input archives")
    comparisons = []
    for row in rows[3:]:
        baseline = rows[row["task"] % 3]
        if row["settings"]["seed"] != baseline["settings"]["seed"]:
            raise ValueError("Task and baseline seeds do not match")
        delta = {
            metric: {output: value - baseline[metric][output]
                     for output, value in row[metric].items()}
            for metric in ("standardized_rmse", "standardized_absolute_error_q95")
        }
        delta.update({
            key: value - baseline[key]
            for key, value in row.items() if key.startswith("incremental_")
        })
        comparisons.append({"task": row["task"], "baseline_task": baseline["task"],
                            "delta": delta})
    print(json.dumps({"runs": rows, "paired_deltas": comparisons}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--task", type=int, choices=range(3 * len(SETTINGS)))
    action.add_argument("--summarize", action="store_true")
    parser.add_argument("--data", type=Path, default=OUTPUT)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()
    if args.summarize:
        summarize(args.results)
    else:
        run(args.task, args.data, args.results)


if __name__ == "__main__":
    main()
