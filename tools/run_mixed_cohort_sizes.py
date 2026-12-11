"""Prepare, run, or summarize the paired mixed-cohort-size benchmark."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

from small_benchmark import DEFAULT_CONFIG, generate_corpus, load_design, population_functionals


ROTATIONS = ((10, 30, 100), (30, 100, 10), (100, 10, 30))
CONDITIONS = ("true", "equal", "swapped")
DATASETS = len(ROTATIONS) * 10
TASKS = DATASETS * len(CONDITIONS)
CORPUS_SEED = 20261213


def prepare(work):
    destination = work / "benchmark.json"
    if destination.exists():
        raise FileExistsError(destination)
    design = load_design()
    study = design["synthetic_study"]
    data = {
        "config_sha256": hashlib.sha256(DEFAULT_CONFIG.read_bytes()).hexdigest(),
        "corpus_seed": CORPUS_SEED,
        "corpora": [
            generate_corpus(design, "reference", ROTATIONS[index % len(ROTATIONS)],
                            index // len(ROTATIONS), CORPUS_SEED)
            for index in range(DATASETS)
        ],
        "truth_functionals": {
            "reference": population_functionals(
                design, "reference", study["truth_patients"], study["truth_seed"]
            )
        },
    }
    work.mkdir(parents=True, exist_ok=True)
    with destination.open("x") as output:
        output.write(json.dumps(data, indent=2, allow_nan=False) + "\n")


def assumed_sizes(true_sizes, condition):
    if condition == "true":
        return true_sizes
    if condition == "equal":
        return [round(statistics.mean(true_sizes))] * len(true_sizes)
    small, large = min(true_sizes), max(true_sizes)
    return [{small: large, large: small}.get(size, size) for size in true_sizes]


def run_task(work, task, emulator):
    index, arm = divmod(task, len(CONDITIONS))
    condition = CONDITIONS[arm]
    benchmark = work / "benchmark.json"
    data = json.loads(benchmark.read_text())
    if data["config_sha256"] != hashlib.sha256(DEFAULT_CONFIG.read_bytes()).hexdigest():
        raise ValueError("Benchmark was prepared with a different evaluation config")
    sizes = assumed_sizes(data["corpora"][index]["n"], condition)
    directory = work / condition
    path = directory / f"finite_{index:03d}.npz"
    if not path.exists():
        subprocess.run([
            sys.executable, "-m", "tools.fit_small_benchmark", str(index),
            "--benchmark", str(benchmark), "--assumed-cohort-sizes", *map(str, sizes),
            "--emulator", str(emulator), "--output-dir", str(directory),
            "--initialization", "prior_center", "--no-progress",
        ], check=True)
    else:
        import numpy as np

        with np.load(path) as fit:
            saved = json.loads(str(fit["fit_provenance"]))["sources"]
            if (fit["assumed_cohort_sizes"].tolist() != sizes
                    or str(fit["emulator_sha256"]) != hashlib.sha256(emulator.read_bytes()).hexdigest()
                    or saved.get(str(benchmark)) != hashlib.sha256(benchmark.read_bytes()).hexdigest()):
                raise ValueError(f"Existing fit does not match the requested inputs: {path}")
    subprocess.run([
        sys.executable, "-m", "tools.summarize_small_fit", str(path),
        "--benchmark", str(benchmark), "--functionals",
    ], check=True)


def summarize(work):
    reports = {
        arm: [
            json.loads((work / arm / f"finite_{index:03d}_summary.json").read_text())
            for index in range(DATASETS)
        ]
        for arm in CONDITIONS
    }
    results = {}
    for name in reports["true"][0]["functionals"]:
        by_arm = {arm: [row["functionals"][name] for row in rows]
                  for arm, rows in reports.items()}
        squared_errors = {
            arm: [(row["mean"] - row["truth"]) ** 2 for row in rows]
            for arm, rows in by_arm.items()
        }
        results[name] = {
            arm: {
                "rmse": math.sqrt(statistics.mean(squared_errors[arm])),
                "coverage": statistics.mean(row["covered"] for row in rows),
                "mean_interval_width": statistics.mean(row["width"] for row in rows),
                "paired_squared_error_change_from_true": [
                    error - baseline for error, baseline in zip(
                        squared_errors[arm], squared_errors["true"], strict=True
                    )
                ],
            }
            for arm, rows in by_arm.items()
        }
    print(json.dumps({
        "datasets": DATASETS,
        "functionals": results,
        "diagnostics": {
            arm: [row["diagnostics"] for row in rows] for arm, rows in reports.items()
        },
    }, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--task", type=int)
    mode.add_argument("--summarize", action="store_true")
    parser.add_argument("--emulator", type=Path)
    args = parser.parse_args()
    work = args.work.resolve()
    if args.prepare:
        prepare(work)
    elif args.summarize:
        summarize(work)
    else:
        if args.emulator is None or not 0 <= args.task < TASKS:
            parser.error(f"Provide --emulator and a task from 0 through {TASKS - 1}")
        run_task(work, args.task, args.emulator.resolve())


if __name__ == "__main__":
    main()
