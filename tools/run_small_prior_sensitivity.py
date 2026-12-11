"""Refit the archived n=30 benchmark under three matched population priors."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from small_benchmark import standardized_population_parameters
from small_inference import POPULATION_PRIORS
from small_model import PARAMETER_NAMES


TRUTHS = ("reference", "perturbed")
PRIORS = tuple(POPULATION_PRIORS)
BENCHMARK_SHA256 = "93e76dd224822d6ff08452c245d5ebea2c7efdced53dfb0e28941ef04f5afc25"
EMULATOR_SHA256 = "dea2b8c5de98d0b02dd2fe59158741c1ec601f8e85ecca176141b19d3778ae2d"


def study_indices(corpora):
    reference, perturbed = [
        [i for i, corpus in enumerate(corpora) if corpus["n"] == 30 and corpus["truth"] == truth]
        for truth in TRUTHS
    ]
    if (len(reference), len(perturbed)) != (30, 20):
        raise ValueError("Expected 30 reference and 20 perturbed n=30 datasets")
    # First six tasks cover the same three priors for one dataset per truth.
    return [reference[0], perturbed[0], *reference[1:], *perturbed[1:]]


def fit_path(work, prior, index):
    return work / prior / f"finite_{index:03d}.npz"


def check_fit(path, prior, index):
    with np.load(path) as fit:
        if (fit["population_prior"].item() != prior or int(fit["corpus_index"]) != index
                or fit["emulator_sha256"].item() != EMULATOR_SHA256):
            raise ValueError(f"Fit does not match the study inputs: {path}")
        provenance = json.loads(fit["fit_provenance"].item())
        if BENCHMARK_SHA256 not in provenance["sources"].values():
            raise ValueError(f"Fit used a different benchmark: {path}")
        return standardized_population_parameters(fit["z_mu"], fit["z_w"])


def run_task(work, benchmark, emulator, index, prior):
    path = fit_path(work, prior, index)
    if not path.exists():
        subprocess.run([
            sys.executable, "-m", "tools.fit_small_benchmark", str(index),
            "--benchmark", str(benchmark), "--emulator", str(emulator),
            "--output-dir", str(path.parent), "--prior", prior,
            "--initialization", "prior_center",
        ], check=True)
    check_fit(path, prior, index)
    subprocess.run([
        sys.executable, "-m", "tools.summarize_small_fit", str(path),
        "--benchmark", str(benchmark), "--functionals",
    ], check=True)


def read_results(work, indices, corpora):
    records = []
    for index in indices:
        comparisons = {}
        for prior in PRIORS:
            path = fit_path(work, prior, index)
            centers, widths = check_fit(path, prior, index)
            report = json.loads(path.with_name(f"{path.stem}_summary.json").read_text())
            if report["source_fit_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
                raise ValueError(f"Summary does not match its fit: {path}")
            comparisons[prior] = {
                "mean_log_centers": dict(zip(PARAMETER_NAMES, centers.mean(0).tolist())),
                "mean_widths": dict(zip(PARAMETER_NAMES, widths.mean(0).tolist())),
                "functionals": {
                    name: {k: v for k, v in item.items() if k != "draws"}
                    for name, item in report["functionals"].items()
                },
                "diagnostics": report["diagnostics"],
            }
        baseline = comparisons["baseline"]["functionals"]
        for prior in PRIORS[1:]:
            for name, item in comparisons[prior]["functionals"].items():
                item["mean_shift"] = item["mean"] - baseline[name]["mean"]
                item["shift_over_baseline_interval_width"] = (
                    item["mean_shift"] / baseline[name]["width"] if baseline[name]["width"] else None
                )
        records.append({"corpus_index": index, "truth": corpora[index]["truth"], "fits": comparisons})
    print(json.dumps(records, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--emulator", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--task", type=int)
    mode.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    raw = args.benchmark.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BENCHMARK_SHA256:
        parser.error("--benchmark must be the archived small-model corpus")
    corpora = json.loads(raw)["corpora"]
    indices = study_indices(corpora)
    if args.summarize:
        read_results(args.work, indices, corpora)
        return
    if not 0 <= args.task < len(indices) * len(PRIORS):
        parser.error("--task must be between 0 and 149")
    if args.emulator is None or hashlib.sha256(args.emulator.read_bytes()).hexdigest() != EMULATOR_SHA256:
        parser.error("--emulator must be the released primary small-model emulator")
    dataset, prior = divmod(args.task, len(PRIORS))
    run_task(args.work.resolve(), args.benchmark.resolve(), args.emulator.resolve(),
             indices[dataset], PRIORS[prior])


if __name__ == "__main__":
    main()
