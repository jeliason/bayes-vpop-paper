"""Fit one equal-weight summary-matching VPop baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from small_benchmark import ARTIFACT_DIR, load_design
from small_emulator import load, predict
from small_inference import load_corpus
from small_vpop import (
    calibration_statistics,
    exact_functionals,
    select_vpop,
    weight_diagnostics,
)


BENCHMARK = ARTIFACT_DIR / "benchmark.json"
EMULATOR = ARTIFACT_DIR / "emulator.npz"
OUTPUT = ARTIFACT_DIR / "vpop_fits"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int)
    parser.add_argument("--seed-index", type=int, default=0)
    parser.add_argument("--fit-outputs", choices=("emulator", "exact"),
                        default="emulator")
    parser.add_argument("--weighting", choices=("equal", "prevalence"),
                        default="equal")
    parser.add_argument("--annealing-steps", type=int)
    parser.add_argument("--greedy-steps", type=int)
    parser.add_argument("--emulator", type=Path, default=EMULATOR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()

    design = load_design()
    settings = design["selection_vpop"]
    corpus = load_corpus(BENCHMARK, args.index)
    seed = settings["optimizer_seeds"][args.seed_index]
    prefix = "vpop_weighted" if args.weighting == "prevalence" else "vpop"
    if args.fit_outputs == "exact":
        prefix += "_exact"
    path = args.output_dir / f"{prefix}_{args.index:03d}_{args.seed_index}.npz"
    if path.exists() or path.with_suffix(".json").exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    with np.load(args.emulator) as artifact:
        log_parameters = artifact["X"][:settings["candidate_count"]]
        exact_outputs = artifact["Y"][:settings["candidate_count"]]
    fitted_outputs = (exact_outputs if args.fit_outputs == "exact" else
                      np.asarray(predict(load(args.emulator), log_parameters)))

    started = time.perf_counter()
    selected, loss = select_vpop(
        fitted_outputs,
        corpus["cohorts"],
        (settings["selected_patients"] if args.weighting == "equal" else
         settings["prevalence_weight_units"]),
        seed,
        args.annealing_steps or settings["annealing_steps"],
        args.greedy_steps if args.greedy_steps is not None else settings["greedy_steps"],
        allow_repeats=args.weighting == "prevalence",
    )
    effective_size, largest_weight = weight_diagnostics(selected, len(exact_outputs))
    fitted = calibration_statistics(fitted_outputs[selected], corpus["cohorts"])
    exact = calibration_statistics(exact_outputs[selected], corpus["cohorts"])
    target = np.asarray([
        item["value"] for cohort in corpus["cohorts"] for item in cohort["statistics"]
    ])
    result = {
        "corpus_index": args.index,
        "truth": corpus["truth"],
        "n": corpus["n"],
        "replicate": corpus["replicate"],
        "seed_index": args.seed_index,
        "optimizer_seed": seed,
        "fit_outputs": args.fit_outputs,
        "weighting": args.weighting,
        "selected_patients": settings["selected_patients"],
        "effective_size": effective_size,
        "largest_weight": largest_weight,
        "loss": loss,
        "target": target.tolist(),
        "fitted_calibration": fitted.tolist(),
        "exact_calibration": exact.tolist(),
        "exact_functionals": exact_functionals(design, exact_outputs[selected]),
        "wall_seconds": time.perf_counter() - started,
        "annealing_steps": args.annealing_steps or settings["annealing_steps"],
        "greedy_steps": (args.greedy_steps if args.greedy_steps is not None
                         else settings["greedy_steps"]),
        "source_sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (args.emulator, BENCHMARK, Path("config/evaluation.json"),
                      Path(__file__), Path("small_vpop.py"),
                      Path("small_benchmark.py"), Path("small_emulator.py"))
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, selected=selected)
    path.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
