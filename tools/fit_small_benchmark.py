"""Fit one locked small-model corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import importlib.metadata
from pathlib import Path
import time

import jax.random as jrandom
import numpy as np

from tools.provenance import model_sources
from numpyro.infer import MCMC, NUTS
from numpyro.infer.initialization import init_to_value

from small_benchmark import ARTIFACT_DIR, FIT_DIR, load_design
from small_emulator import DEFAULT_PATH, load
from small_inference import (
    POPULATION_PRIORS,
    frozen_randomness,
    load_corpus,
    make_reduction,
    make_model,
    prepare_corpus,
)


BENCHMARK = ARTIFACT_DIR / "benchmark.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int)
    parser.add_argument("--benchmark", type=Path, default=BENCHMARK)
    parser.add_argument("--prior", choices=POPULATION_PRIORS, default="baseline")
    parser.add_argument("--assumed-cohort-sizes", nargs="+", type=int)
    parser.add_argument("--center", choices=("finite", "population"), default="finite")
    parser.add_argument("--patients", type=int)
    parser.add_argument("--bootstraps", type=int)
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--samples", type=int)
    parser.add_argument("--reduced-fraction", type=float)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--tag")
    parser.add_argument("--emulator", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--output-dir", type=Path,
                        help="Separate release directory; existing archives are never overwritten")
    parser.add_argument("--initialization", choices=("default", "prior_center"),
                        default="default")
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()
    if args.reduced_fraction is not None and args.center != "finite":
        parser.error("reduced inference is implemented for finite centering only")
    if args.prior != "baseline" and (args.reduced_fraction is not None or args.output_dir is None):
        parser.error("Alternative priors require a full-dimensional fit and a separate --output-dir")
    directory = args.output_dir or (FIT_DIR if args.tag is None else FIT_DIR / "computational")
    suffix = "" if args.tag is None else f"_{args.tag}"
    output = directory / f"{args.center}_{args.index:03d}{suffix}.npz"
    if output.exists():
        parser.error("Fit archive already exists; use a new --output-dir or --tag")

    design = load_design()
    settings = design["fitting"]
    corpus = load_corpus(args.benchmark, args.index)
    if args.assumed_cohort_sizes is not None:
        if args.output_dir is None:
            parser.error("Cohort-size overrides require a separate --output-dir")
        if (len(args.assumed_cohort_sizes) != len(corpus["cohorts"]) or
                min(args.assumed_cohort_sizes) < 2):
            parser.error("Provide one assumed size of at least two per cohort")
        for cohort, size in zip(corpus["cohorts"], args.assumed_cohort_sizes):
            cohort["n"] = size
    cohorts = prepare_corpus(corpus)
    patients = args.patients or settings["population_patients"]
    bootstraps = args.bootstraps or settings["bootstrap_cohorts"]
    noise, indices = frozen_randomness(
        cohorts, patients, bootstraps,
        settings["patient_seed"] + args.seed_offset,
        settings["bootstrap_seed"] + args.seed_offset,
    )
    emulator = load(args.emulator)
    reduction = None
    if args.reduced_fraction is not None:
        reduction = make_reduction(
            emulator, cohorts, indices, noise, args.reduced_fraction
        )
        print("basis", reduction["K_mu"], "+", reduction["K_w"], flush=True)
    model = make_model(
        emulator, cohorts, indices, noise, args.center, reduction=reduction, prior=args.prior
    )
    kernel_options = {
        "target_accept_prob": settings["target_accept_probability"],
        "dense_mass": settings["dense_mass"],
    }
    if args.initialization == "prior_center":
        names = (("z_mu", "z_w") if reduction is None else ("c_mu", "c_w"))
        sizes = ((8, 8) if reduction is None else
                 (reduction["K_mu"], reduction["K_w"]))
        kernel_options["init_strategy"] = init_to_value(values={
            name: np.zeros(size) for name, size in zip(names, sizes)
        })
    kernel = NUTS(model, **kernel_options)
    mcmc = MCMC(
        kernel,
        num_warmup=args.warmup or settings["warmup"],
        num_samples=args.samples or settings["posterior_samples"],
        progress_bar=not args.no_progress,
    )
    key = jrandom.PRNGKey(settings["mcmc_seed"] + args.index + args.seed_offset)
    started = time.perf_counter()
    mcmc.run(key, extra_fields=("accept_prob", "diverging", "num_steps"))
    arrays = {
        **{name: np.asarray(value) for name, value in mcmc.get_samples().items()},
        **{f"diagnostic_{name}": np.asarray(value)
           for name, value in mcmc.get_extra_fields().items()},
        "corpus_index": args.index,
        "truth": corpus["truth"],
        "n": corpus["n"],
        "replicate": corpus["replicate"],
        "center": args.center,
        "patients": patients,
        "bootstraps": bootstraps,
        "seed_offset": args.seed_offset,
        "reduced_fraction": args.reduced_fraction or 0.0,
        "initialization": args.initialization,
        "population_prior": args.prior,
        "emulator_sha256": hashlib.sha256(args.emulator.read_bytes()).hexdigest(),
        "patient_seed": settings["patient_seed"] + args.seed_offset,
        "bootstrap_seed": settings["bootstrap_seed"] + args.seed_offset,
        "warmup": args.warmup or settings["warmup"],
        "mcmc_seed": settings["mcmc_seed"] + args.index + args.seed_offset,
        "fit_provenance": json.dumps({
            "model_sources": model_sources(),
            "sources": {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in (Path(__file__), Path("small_inference.py"),
                                     Path("small_benchmark.py"), Path("small_model.py"),
                                     Path("small_emulator.py"), Path("config/evaluation.json"),
                                     args.benchmark, args.emulator)},
            "packages": {name: importlib.metadata.version(name)
                         for name in ("jax", "jaxlib", "numpyro", "numpy", "scipy")},
        }, sort_keys=True),
    }
    if args.assumed_cohort_sizes is not None:
        arrays["assumed_cohort_sizes"] = np.asarray(args.assumed_cohort_sizes)
    if reduction is not None:
        arrays.update({
            "reduced_center_coordinates": reduction["K_mu"],
            "reduced_width_coordinates": reduction["K_w"],
            **{f"reduction_{key}": np.asarray(reduction[key])
               for key in ("B_mu", "B_w", "J", "V_omit")},
        })
    arrays["wall_seconds"] = time.perf_counter() - started
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)
    print("saved", output)


if __name__ == "__main__":
    main()
