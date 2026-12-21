"""Check all three fitted methods against replicated finite cohorts, without refitting."""

import argparse
import hashlib
import json
import os
from functools import partial
from pathlib import Path

import jax
import numpy as np

from bayes_vpop import likelihood
from small_benchmark import standardized_population_parameters
from small_emulator import load, predict
from small_inference import prepare_corpus
from tools.analyze_extended_vpop import select_starts


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/small_model"
MATCHED = BASE / "vpop_extended_comparison_matched.json"
OUTPUT = ROOT / "manuscript/generated/small_posterior_predictive.json"
POSTERIOR_DRAWS = 256
COHORTS_PER_DRAW = 16
SEED = 20261219
SELECTION_METHODS = {"equal": "vpop", "weighted": "vpop_weighted"}
SELECTION_DIRECTORIES = {
    "reference": "vpop_fits",
    "reference_middle": "vpop_reference_middle",
    "perturbed": "vpop_perturbed",
}


def summarize_cohorts(emulator, specification, size):
    indices = np.arange(POSTERIOR_DRAWS * COHORTS_PER_DRAW * size).reshape(-1, size)

    @jax.jit
    def summarize(parameters):
        return likelihood.sample_statistics(predict(emulator, parameters), indices, specification)

    return summarize


def interval_counts(simulated, observed, rows, tail):
    if not np.isfinite(simulated).all():
        raise ValueError("Nonfinite predictive summaries")
    lower, upper = np.quantile(simulated, [tail, 1 - tail], axis=0)
    for row, value, low, high in zip(rows, observed, lower, upper, strict=True):
        category = "below" if value < low else "above" if value > high else "inside"
        row[category] += 1
    return upper - lower


def totals(comparisons):
    counts = {key: sum(row[key] for row in comparisons)
              for key in ("below", "inside", "above")}
    return counts | {"total": sum(counts.values())}


def analyze():
    sources = {}

    def source(path):
        with path.open("rb") as stream:
            sources[os.path.relpath(path, ROOT)] = hashlib.file_digest(stream, "sha256").hexdigest()
        return path

    def read(path):
        return json.loads(source(path).read_text())

    release = json.loads((ROOT / "manuscript/release.json").read_text())
    emulator_path = source(ROOT / release["primary_emulator"]["path"])
    if sources[release["primary_emulator"]["path"]] != release["primary_emulator"]["sha256"]:
        raise ValueError("Emulator differs from the primary manuscript release")
    emulator = load(emulator_path)
    config = read(ROOT / "config/evaluation.json")
    probability = config["reporting"]["interval_probability"]
    selection = config["small_model"]["selection_vpop"]
    seeds = range(len(selection["optimizer_seeds"]))
    with np.load(emulator_path, allow_pickle=False) as data:
        pool = np.asarray(predict(emulator, data["X"][:selection["candidate_count"]]))
    tail = (1 - probability) / 2
    corpora = read(BASE / "benchmark.json")["corpora"]
    for path in (
        Path(__file__), ROOT / "small_benchmark.py", ROOT / "small_model.py",
        ROOT / "small_emulator.py", ROOT / "small_inference.py", Path(likelihood.__file__),
        ROOT / "tools/analyze_extended_vpop.py",
    ):
        source(path)

    matched = read(MATCHED)

    def matched_source(path):
        source(path)
        key = str(path.relative_to(ROOT))
        if sources[key] != matched["source_sha256"][key]:
            raise ValueError(f"Selection input differs from the matched comparison: {key}")
        return path

    groups = {}
    for name, group in matched["groups"].items():
        indices = group["indices"]
        if not indices or len(set(indices)) != len(indices):
            raise ValueError(f"Missing or duplicated dataset indices for {name}")
        template = corpora[indices[0]]
        design = [
            (cohort["id"], cohort["scenario"], cohort["day"], cohort["n"],
             [{k: v for k, v in stat.items() if k != "value"} for stat in cohort["statistics"]])
            for cohort in template["cohorts"]
        ]
        prepared = prepare_corpus(template)
        evaluators = [summarize_cohorts(emulator, cohort["statistics"], cohort["n"])
                      for cohort in prepared]
        selected_evaluators = [
            jax.jit(partial(likelihood.sample_statistics, specifications=cohort["statistics"]))
            for cohort in prepared
        ]
        comparisons = [
            {"cohort": cohort_id, "scenario": scenario, "day": day, "n": size, **stat,
             "below": 0, "inside": 0, "above": 0}
            for cohort_id, scenario, day, size, stats in design for stat in stats
        ]
        selection_rows = {method: [row.copy() for row in comparisons]
                          for method in SELECTION_METHODS}
        selection_ratios = {method: [] for method in SELECTION_METHODS}
        directory = BASE / SELECTION_DIRECTORIES[name]
        best = {}
        for method, prefix in SELECTION_METHODS.items():
            reports = [json.loads(matched_source(directory / f"{prefix}_{i:03d}_{seed}.json").read_text())
                       for i in indices for seed in seeds]
            best[method] = select_starts(reports, indices, seeds)
        for index in indices:
            corpus = corpora[index]
            if corpus["n"] != group["n"] or corpus["truth"] != group["truth"]:
                raise ValueError(f"Dataset {index} does not match {name}")
            rng = np.random.default_rng(np.random.SeedSequence([SEED, index]))
            selected_rng = {
                method: np.random.default_rng(np.random.SeedSequence([SEED, index, stream]))
                for stream, method in enumerate(SELECTION_METHODS, 1)
            }
            selected_outputs = {}
            for method, prefix in SELECTION_METHODS.items():
                seed = best[method][index]["seed_index"]
                path = matched_source(directory / f"{prefix}_{index:03d}_{seed}.npz")
                with np.load(path, allow_pickle=False) as fit:
                    selected_outputs[method] = pool[fit["selected"]]
            fit_path = source(BASE / "fits" / f"finite_{index:03d}.npz")
            with np.load(fit_path, allow_pickle=False) as fit:
                if len(fit["z_mu"]) < POSTERIOR_DRAWS:
                    raise ValueError(f"Too few posterior draws in {fit_path}")
                draws = np.linspace(0, len(fit["z_mu"]) - 1, POSTERIOR_DRAWS, dtype=int)
                centers, widths = standardized_population_parameters(
                    fit["z_mu"][draws], fit["z_w"][draws]
                )
            offset = 0
            for cohort, specification, evaluate, evaluate_selected in zip(
                corpus["cohorts"], design, evaluators, selected_evaluators, strict=True
            ):
                cohort_id, scenario, day, size, stats = specification
                actual = [{k: v for k, v in stat.items() if k != "value"}
                          for stat in cohort["statistics"]]
                if (cohort["id"], cohort["scenario"], cohort["day"], cohort["n"], actual) != (
                    cohort_id, scenario, day, size, stats
                ):
                    raise ValueError(f"Unexpected cohort specification in dataset {index}")
                noise = rng.standard_normal(
                    (POSTERIOR_DRAWS, COHORTS_PER_DRAW * size, centers.shape[-1]),
                    dtype=np.float32,
                )
                parameters = centers[:, None, :] + widths[:, None, :] * noise
                simulated = np.asarray(evaluate(parameters.reshape(-1, centers.shape[-1])))
                rows = slice(offset, offset + len(stats))
                observed = [item["value"] for item in cohort["statistics"]]
                bayes_width = interval_counts(simulated, observed, comparisons[rows], tail)
                if np.any(bayes_width <= 0):
                    raise ValueError(f"Cannot normalize by a zero Bayesian interval width in dataset {index}")
                for method, outputs in selected_outputs.items():
                    # Uniform draws over entries preserve repeated selections as weights.
                    sampled = selected_rng[method].integers(len(outputs), size=(len(simulated), size))
                    replicated = np.asarray(evaluate_selected(outputs, sampled))
                    width = interval_counts(replicated, observed, selection_rows[method][rows], tail)
                    selection_ratios[method].extend(width / bayes_width)
                offset += len(stats)
        methods = {
            method: {"comparisons": rows, **totals(rows),
                     "median_width_ratio_to_bayes": float(np.median(selection_ratios[method]))}
            for method, rows in selection_rows.items()
        }
        groups[name] = {"indices": indices, "n": group["n"], "comparisons": comparisons,
                        **totals(comparisons), "selection": methods}
        for method, result in {"bayes": groups[name], **methods}.items():
            print(f"{name} {method}: {result['inside']}/{result['total']} inside", flush=True)

    return {
        "posterior_draws": POSTERIOR_DRAWS, "cohorts_per_draw": COHORTS_PER_DRAW,
        "seed": SEED, "interval_probability": probability,
        "groups": groups, "source_sha256": sources,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    report = analyze()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
