"""Run incomplete small-model fits in parallel."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from small_benchmark import ARTIFACT_DIR, FIT_DIR, load_design


ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ARTIFACT_DIR / "benchmark.json"


def complete(path, draws):
    try:
        with np.load(path) as fit:
            return len(fit["diagnostic_num_steps"]) == draws
    except (FileNotFoundError, KeyError, ValueError):
        return False


def summary_complete(path, settings, functionals):
    try:
        report = json.loads(path.read_text())
        return (report["evaluation"] == settings and
                set(report["functionals"]) == set(functionals))
    except (FileNotFoundError, KeyError, ValueError):
        return False


def fit(index, center, draws, settings, functionals, initialization):
    path = FIT_DIR / f"{center}_{index:03d}.npz"
    if not complete(path, draws):
        subprocess.run([
            sys.executable, "-m", "tools.fit_small_benchmark", str(index),
            "--center", center, "--initialization", initialization,
        ], cwd=ROOT, check=True)
    if settings is not None:
        subprocess.run([
            sys.executable, "-m", "tools.summarize_small_fit", str(path),
            "--functionals",
        ], cwd=ROOT, check=True)
    return center, index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--center", choices=("finite", "population"), action="append")
    parser.add_argument("--task", type=int, help="zero-based job-array task")
    parser.add_argument("--functionals", action="store_true")
    parser.add_argument("--initialization", choices=("default", "prior_center"),
                        default="default")
    args = parser.parse_args()

    design = load_design()
    draws = design["fitting"]["posterior_samples"]
    settings = design["posterior_evaluation"] if args.functionals else None
    functionals = [item["id"] for item in design["primary_population_functionals"]]
    count = len(json.loads(BENCHMARK.read_text())["corpora"])
    all_jobs = [(index, center) for center in ("finite", "population")
                for index in range(count)]
    if args.task is not None:
        if args.center:
            parser.error("--center cannot be combined with --task")
        if not 0 <= args.task < len(all_jobs):
            parser.error(f"--task must be between 0 and {len(all_jobs) - 1}")
        candidates = [all_jobs[args.task]]
    else:
        centers = args.center or ["finite", "population"]
        candidates = [job for job in all_jobs if job[1] in centers]

    jobs = []
    for index, center in candidates:
        path = FIT_DIR / f"{center}_{index:03d}.npz"
        summary = path.with_name(f"{path.stem}_summary.json")
        if (not complete(path, draws) or
                (settings is not None and
                 not summary_complete(summary, settings, functionals))):
            jobs.append((index, center, draws, settings, functionals,
                         args.initialization))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fit, *job) for job in jobs]
        for future in as_completed(futures):
            center, index = future.result()
            print(center, index, "complete", flush=True)


if __name__ == "__main__":
    main()
