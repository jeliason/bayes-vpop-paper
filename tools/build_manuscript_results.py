"""Build manuscript numbers and LaTeX macros directly from analysis artifacts.

The release explicitly chooses the analyses; 'latest' never means whichever
emulator happens to occupy emulator.npz. --check is read-only and fails on stale
records, figures, macros, missing inputs, or changed numerical literals.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import contextlib
import io
from itertools import combinations
import json
from pathlib import Path
import re
import os

import bayes_vpop
from bayes_vpop import likelihood as population_likelihood
from scipy.stats import norm

import numpy as np

from small_model import FIXED_PARAMETERS, PARAMETER_NAMES, REFERENCE_PARAMETERS
from tools.analyze_small_benchmark import recovery

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "manuscript"
SMALL = ROOT / "artifacts/small_model"
FUNCTIONALS = {
    "Median": "untreated_tumor_day20_median",
    "IQR": "untreated_tumor_day20_iqr",
    "Upper": "adoptive_il2_tumor_day20_q90",
    "Benefit": "adoptive_il2_incremental_response_day20",
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def render(value, fmt):
    if fmt in ("words", "Words"):
        words = ("zero", "one", "two", "three", "four", "five", "six", "seven",
                 "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
                 "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty")
        require(float(value).is_integer() and 0 <= value < len(words), "Unsupported word-format count")
        return words[int(value)].capitalize() if fmt == "Words" else words[int(value)]
    if fmt == "int":
        require(float(value).is_integer(), f"Noninteger count: {value}")
        return str(int(value))
    if fmt == "comma":
        return f"{int(value):,}".replace(",", "{,}")
    if fmt == "pct":
        return f"{100 * value:.0f}"
    if fmt == "sci":
        mantissa, exponent = f"{value:.8e}".split("e")
        mantissa = f"{float(mantissa):g}"
        return ("" if mantissa == "1" else mantissa + r"\times") + "10^{" + str(int(exponent)) + "}"
    return format(value, fmt)


class Record:
    def __init__(self):
        self.sources = {}
        self.numbers = {}

    def source(self, path):
        path = Path(path)
        if not path.is_absolute():
            path = ROOT / path
        key = os.path.relpath(path, ROOT)
        self.sources[key] = sha256(path)
        return key

    def json(self, path):
        key = self.source(path)
        return json.loads((ROOT / key).read_text())

    def npz(self, path):
        key = self.source(path)
        with np.load(ROOT / key, allow_pickle=False) as data:
            return {name: data[name] for name in data.files}

    def add(self, name, value, fmt, sources, calculation):
        require(re.fullmatch("[A-Za-z]+", name), f"Invalid macro: {name}")
        require(name not in self.numbers, f"Duplicate macro: {name}")
        require(np.isfinite(value), f"Nonfinite result: {name}")
        if isinstance(value, np.generic):
            value = value.item()
        self.numbers[name] = {
            "value": value, "formatted": render(value, fmt), "format": fmt,
            "sources": sorted({self.source(p) for p in sources}),
            "calculation": calculation,
        }


def build():
    record = Record()
    release = record.json("manuscript/release.json")
    cfg_path = "config/evaluation.json"
    config = record.json(cfg_path)
    design = config["small_model"]
    emulator_path = release["primary_emulator"]["path"]
    require(sha256(ROOT / emulator_path) == release["primary_emulator"]["sha256"],
            "Primary emulator differs from the declared manuscript release")
    emulator = record.npz(emulator_path)
    add = record.add

    def setting(name, value, fmt="int", pointer="small_model"):
        add(name, value, fmt, [cfg_path], pointer)

    settings = {
        "Patients": (design["fitting"]["population_patients"], "comma", "fitting.population_patients"),
        "Bootstraps": (design["fitting"]["bootstrap_cohorts"], "comma", "fitting.bootstrap_cohorts"),
        "Warmup": (design["fitting"]["warmup"], "comma", "fitting.warmup"),
        "Draws": (design["fitting"]["posterior_samples"], "comma", "fitting.posterior_samples"),
        "TargetAcceptance": (design["fitting"]["target_accept_probability"], ".2f", "fitting.target_accept_probability"),
        "PredictionDraws": (design["posterior_evaluation"]["posterior_draws"], "int", "posterior_evaluation.posterior_draws"),
        "PredictionPatients": (design["posterior_evaluation"]["patients_per_draw"], "int", "posterior_evaluation.patients_per_draw"),
        "Cohorts": (len(design["calibration_corpus"]["cohorts"]), "int", "len(calibration_corpus.cohorts)"),
        "Summaries": (sum(len(c["summaries"]) for c in design["calibration_corpus"]["cohorts"]), "int", "sum(len(cohort.summaries))"),
        "Functionals": (len(design["primary_population_functionals"]), "int", "len(primary_population_functionals)"),
        "PriorPopulations": (design["prior_predictive_check"]["populations"], "int", "prior_predictive_check.populations"),
        "PriorPatients": (design["prior_predictive_check"]["patients_per_population"], "int", "prior_predictive_check.patients_per_population"),
        "ExtinctionFraction": (design["prior_predictive_check"]["maximum_extinction_fraction_day20"], ".3f", "prior_predictive_check.maximum_extinction_fraction_day20"),
        "CapacityFraction": (design["prior_predictive_check"]["maximum_capacity_fraction_day20"], ".3f", "prior_predictive_check.maximum_capacity_fraction_day20"),
        "Interval": (config["reporting"]["interval_probability"], "pct", "reporting.interval_probability"),
        "RelativeTolerance": (design["solver"]["relative_tolerance"], "sci", "solver.relative_tolerance"),
        "AbsoluteTolerance": (design["solver"]["absolute_tolerance"], "sci", "solver.absolute_tolerance"),
        "EarlyDay": (design["readout_days"][0], "int", "readout_days[0]"),
        "LateDay": (design["readout_days"][1], "int", "readout_days[1]"),
        "BenefitThreshold": (design["primary_population_functionals"][3]["threshold"], ".1f", "primary_population_functionals[3].threshold"),
        "UpperQuantile": (design["primary_population_functionals"][2]["q"], ".2f", "primary_population_functionals[2].q"),
    }
    prior_check_path = "data/benchmark_prior_predictive_check.json"
    prior_check = record.json(prior_check_path)
    for scenario, label in (("untreated", "Untreated"), ("adoptive", "Adoptive"),
                            ("adoptive_il2", "Combination")):
        for metric, suffix in (("extinction_fraction_day20", "Extinction"),
                               ("capacity_fraction_day20", "Capacity")):
            add("Prior" + label + suffix, prior_check["scenarios"][scenario][metric],
                ".3f", [prior_check_path], f"scenarios.{scenario}.{metric}")
    for name, (value, fmt, pointer) in settings.items():
        setting(name, value, fmt, pointer)
    setting("IntervalPenalty", 2 / (1 - config["reporting"]["interval_probability"]), ".0f", "2/(1-reporting.interval_probability)")
    setting("InitialIL", design["initial_state"]["il2"], "int", "initial_state.il2")
    setting("NoCellTreatment", design["scenarios"]["untreated"]["s1"], "int", "scenarios.untreated.s1")
    setting("NoILTreatment", design["scenarios"]["untreated"]["s2"], "int", "scenarios.untreated.s2")
    def code_number(name, path, pattern, fmt, transform=lambda x: x):
        matches = re.findall(pattern, (ROOT / path).read_text())
        require(len(matches) == 1, f"Expected unique source expression for {name}")
        add(name, transform(float(matches[0])), fmt, [path], "source expression: " + pattern)
    code_number("Jitter", os.path.relpath(population_likelihood.__file__, ROOT), r"covariance \+= ([\de.-]+) \* scale", "sci")
    code_number("WilsonConfidence", "tools/analyze_small_benchmark.py", r"def wilson\(covered, total, z=([\d.]+)\)", "pct", lambda z: 2 * norm.cdf(z) - 1)
    code_number("EmulatorTailQuantile", "tools/train_small_emulator.py", r"np.quantile\(np.abs\(error\), ([\d.]+), axis=0\)", "pct")
    code_number("CapacityThreshold", "tools/check_small_model_prior.py", r"np.mean\(t20 > ([\de.]+)\)", "sci")
    code_number("ExtinctionThreshold", "tools/check_small_model_prior.py", r"np.mean\(t20 < ([\de.]+)\)", "int")
    code_number("ResamplingSlope", "tools/check_weighted_resampling.py", r"weights = logistic\(([\d.]+) \*", ".1f")
    code_number("ResamplingOffset", "tools/check_weighted_resampling.py", r"weights = logistic\([\d.]+ \* \(candidates - ([\d.]+)\)\)", ".1f")
    for name, pattern, fmt in (
        ("EligSlope", r"return jax.nn.sigmoid\((\d+) \*", "int"),
        ("EligReference", r"return jax.nn.sigmoid.*np.log\(([\d.]+)\)", ".2f"),
        ("EligScale", r"return jax.nn.sigmoid.* / ([\d.]+) -", ".2f"),
        ("EligOffset", r"return jax.nn.sigmoid.* / [\d.]+ - ([\d.]+)\)", ".1f")):
        code_number(name, "tools/check_small_eligibility.py", pattern, fmt)
    check_code = "tools/check_weighted_resampling.py"
    quantiles = re.search(r"np.quantile\(x, \(([^)]+)\)\)", (ROOT / check_code).read_text()).group(1)
    for name, value in zip(("ResamplingLowerQuantile", "ResamplingMedianQuantile", "ResamplingUpperQuantile"), ast.literal_eval("(" + quantiles + ")")):
        add(name, value, ".2f", [check_code], "summaries: quantile probabilities")
    for name, key in (("InitialEffector", "effector_cells"), ("InitialTumor", "tumor_cells")):
        setting(name, design["initial_state"][key], "sci", f"initial_state.{key}")
    for name, key in (("CellTreatment", "s1"), ("ILTreatment", "s2")):
        setting(name, design["scenarios"]["adoptive_il2"][key], "comma" if key == "s1" else "sci", f"scenarios.adoptive_il2.{key}")
    for name, key in (("PoolPatients", "candidate_count"), ("SelectedPatients", "selected_patients"),
                      ("Annealing", "annealing_steps"), ("Greedy", "greedy_steps")):
        setting(name, design["selection_vpop"][key], "comma", f"selection_vpop.{key}")
    setting("OptimizerStarts", len(design["selection_vpop"]["optimizer_seeds"]), pointer="len(selection_vpop.optimizer_seeds)")
    setting("WeightIncrement", 1 / design["selection_vpop"]["prevalence_weight_units"], ".3f", "1/selection_vpop.prevalence_weight_units")
    for name, key, fmt in (("LearningRate", "learning_rate", ".3f"), ("BatchSize", "batch_size", "int"),
                           ("TrainingPerPopulation", "patients_per_population", "int")):
        setting(name, design["emulator"][key], fmt, f"emulator.{key}")
    for name, key in (("Training", "train"), ("Validation", "validation"), ("Test", "test")):
        add(name + "Patients", len(emulator[key]), "comma", [emulator_path], f"len({key})")
        add(name + "Fraction", len(emulator[key]) / len(emulator["X"]), "pct", [emulator_path], f"len({key})/len(X)")
    add("EmulatorData", len(emulator["X"]), "comma", [emulator_path], "len(X)")
    add("HiddenUnits", emulator["W0"].shape[1], "int", [emulator_path], "W0.shape[1]")
    add("HiddenLayers", sum(bool(re.fullmatch(r"W\d+", k)) for k in emulator) - 1, "int", [emulator_path], "number of weight matrices minus output layer")
    add("Outputs", emulator["Y"].shape[1], "int", [emulator_path], "Y.shape[1]")
    add("Parameters", len(PARAMETER_NAMES), "int", ["small_model.py"], "len(PARAMETER_NAMES)")
    add("Coordinates", 2 * len(PARAMETER_NAMES), "int", ["small_model.py"], "2*len(PARAMETER_NAMES)")
    from small_benchmark import standardized_population_parameters
    mu_zero, width_zero = standardized_population_parameters(np.zeros(8), np.zeros(8))
    mu_one, width_one = standardized_population_parameters(np.ones(8), np.ones(8))
    for name, value, fmt, calculation in (
        ("PriorCenterSD", (mu_one-mu_zero)[0], ".1f", "mu(z_mu=1)-mu(z_mu=0)"),
        ("PriorWidth", width_zero[0], ".2f", "omega(z_w=0)"),
        ("PriorWidthSD", np.log(width_one/width_zero)[0], ".2f", "log(omega(z_w=1)/omega(z_w=0))")):
        add(name, value, fmt, ["small_benchmark.py"], calculation)
    for name, key, fmt in (("RefC", "c", ".2f"), ("RefA", "a", "int"), ("RefGrowth", "r2", ".2f"),
                           ("RefMu", "mu2", ".2f"), ("RefPOne", "p1", ".4f"), ("RefPTwo", "p2", "int"),
                           ("RefGTwo", "g2", "sci"), ("RefGThree", "g3", "sci")):
        add(name, REFERENCE_PARAMETERS[key], fmt, ["small_model.py"], f"REFERENCE_PARAMETERS.{key}")
    for name, key, fmt in (("FixedG", "g1", "sci"), ("FixedB", "b", "sci"), ("FixedMu", "mu3", "int")):
        add(name, FIXED_PARAMETERS[key], fmt, ["small_model.py"], f"FIXED_PARAMETERS.{key}")

    metrics_path = release["primary_emulator"]["metrics"]
    metrics = record.json(metrics_path)
    for name, key in (("EmulatorRMSE", "standardized_rmse"), ("EmulatorTail", "standardized_absolute_error_q95")):
        for suffix, op in (("Min", min), ("Max", max)):
            add(name + suffix, op(metrics[key].values()), ".3f", [metrics_path], f"{suffix}({key}.values)")
    summary_metrics = SMALL / "emulator_summary_metrics.json"
    add("EmulatorSummaryError", record.json(summary_metrics)["maximum_absolute_error"], ".3f", [summary_metrics], "maximum_absolute_error (historical original-emulator check)")

    paths = sorted((SMALL / "fits").glob("finite_*_summary.json"))
    reports = [record.json(p) for p in paths]
    for path, report in zip(paths, reports):
        fit_path = path.with_name(path.name.replace("_summary.json", ".npz"))
        posterior = record.npz(fit_path)
        require(len(posterior["z_mu"]) == design["fitting"]["posterior_samples"],
                f"Configuration draw count differs from archived fit: {fit_path}")
        for field, key in (("patients", "population_patients"), ("bootstraps", "bootstrap_cohorts")):
            require(int(posterior[field]) == design["fitting"][key], f"Configuration {key} differs from {fit_path}")
        if "emulator_sha256" in posterior:
            require(str(posterior["emulator_sha256"]) == release["primary_emulator"]["sha256"],
                    f"Primary fit used another emulator: {fit_path}")
        if "source_fit_sha256" in report:
            require(report["source_fit_sha256"] == sha256(fit_path), f"Stale summary: {path}")
        require(report["evaluation"] == design["posterior_evaluation"], f"Prediction settings differ: {path}")
    expected_groups = design["synthetic_study"]["groups"]
    require(len(reports) == sum(g["replicates"] for g in expected_groups), "Incomplete primary recovery study")
    require(len({r["fit"]["corpus_index"] for r in reports}) == len(reports), "Duplicate primary corpora")
    setting("Datasets", len(reports), pointer="synthetic_study.groups: validated completed corpus count")
    recovery_rows = recovery(reports)
    for group in expected_groups:
        truth, n = group["truth"], group["n"]
        prefix = ("Reference" + {10: "Small", 30: "Middle", 100: "Large"}[n] if truth == "reference" else "Perturbed")
        selected = [(p, r) for p, r in zip(paths, reports) if r["fit"]["truth"] == truth and r["fit"]["n"] == n]
        require(len(selected) == group["replicates"], f"Incomplete group {truth}/{n}")
        sources = [p for p, _ in selected]
        add(prefix + "Count", len(selected), "int", sources, "number of independent corpora")
        setting(prefix + "Cohort", n, pointer=f"synthetic_study.groups truth={truth}, n={n}")
        for short, functional in FUNCTIONALS.items():
            row = next(x for x in recovery_rows if x["truth"] == truth and x["n"] == n and x["functional"] == functional)
            for label, field, fmt in (("RMSE", "rmse", ".3f"), ("Bias", "bias", ".3f"),
                                      ("Width", "mean_interval_width", ".3f"), ("Score", "mean_interval_score", ".3f"),
                                      ("Coverage", "coverage", ".2f"), ("CoveragePct", "coverage", "pct")):
                add(prefix + short + label, row[field], fmt, sources,
                    f"tools.analyze_small_benchmark.recovery: {truth}, n={n}, {functional}, {field}")
        diagnostics = [r["diagnostics"] for _, r in selected]
        for label, key, op, fmt in (("Divergences", "divergences", sum, "int"), ("MinESS", "minimum_ess", min, ".0f"),
                                    ("MaxRhat", "maximum_split_rhat", max, ".3f"), ("MedianMinutes", "wall_seconds", lambda x: np.median(x) / 60, ".1f")):
            add(prefix + label, op([d[key] for d in diagnostics]), fmt, sources, f"{label} of diagnostics.{key}")
        add(prefix + "DivergentFits", sum(d["divergences"] > 0 for d in diagnostics), "int", sources, "count(diagnostics.divergences>0)")
        add(prefix + "PriorInitializations", sum(r["fit"].get("initialization", "default") == "prior_center" for _, r in selected), "int", sources, "count(fit.initialization=prior_center)")
    population_paths = sorted((SMALL / "fits").glob("population_*_summary.json"))
    population_reports = [record.json(p) for p in population_paths]
    for n, size in ((10, "Small"), (30, "Middle")):
        selected = [(p, r) for p, r in zip(population_paths, population_reports)
                    if r["fit"]["truth"] == "reference" and r["fit"]["n"] == n]
        primary_ids = {r["fit"]["corpus_index"] for r in reports
                       if r["fit"]["truth"] == "reference" and r["fit"]["n"] == n}
        require(len(selected) == len(primary_ids) and
                {r["fit"]["corpus_index"] for _, r in selected} == primary_ids,
                f"Unmatched likelihood-centering comparison at n={n}")
        rows = recovery([r for _, r in selected])
        for short, functional in FUNCTIONALS.items():
            row = next(r for r in rows if r["functional"] == functional)
            add("PopulationCenter" + size + short + "RMSE", row["rmse"], ".3f",
                [p for p, _ in selected],
                f"tools.analyze_small_benchmark.recovery: population, reference, n={n}, {functional}, rmse")

    ref_rows = [r for r in recovery_rows if r["truth"] == "reference"]
    for suffix, op in (("Min", min), ("Max", max)):
        add("ReferenceCoverage" + suffix, op(r["coverage"] for r in ref_rows), ".2f", paths, f"{suffix} reference recovery coverage")
        add("ReferenceMedianBias" + suffix, op(r["bias"] for r in ref_rows if r["functional"] == FUNCTIONALS["Median"]), ".3f", paths, f"{suffix} reference median bias")
    for label, kind, parameter, truth in (("PerturbedGrowthWidthBias", "z_w", "r2", 1), ("PerturbedACenterBias", "z_mu", "a", -1)):
        sources, means = [], []
        for report in reports:
            if report["fit"]["truth"] != "perturbed":
                continue
            path = SMALL / "fits" / f"finite_{report['fit']['corpus_index']:03d}.npz"
            data = record.npz(path)
            sources.append(path)
            means.append(data[kind][:, PARAMETER_NAMES.index(parameter)].mean() - truth)
        add(label, np.mean(means), ".3f", sources, f"mean posterior {kind}.{parameter} minus generating value {truth}")

    # Select exactly the same lowest-loss starts as the comparator analysis.
    from tools.analyze_small_vpop import choose, calibration_rmse
    vpaths = sorted((SMALL / "vpop_fits").glob("vpop_*.json"))
    vreports = [record.json(p) for p in vpaths]
    seeds = range(len(design["selection_vpop"]["optimizer_seeds"]))
    chosen = {}
    by_fit = None
    for label, outputs, weighting in (("Equal", "emulator", "equal"), ("Weighted", "emulator", "prevalence"), ("Exact", "exact", "equal")):
        selected = [r for r in vreports if r.get("fit_outputs", "emulator") == outputs and r.get("weighting", "equal") == weighting]
        require(len(selected) == 30 * len(seeds), f"Incomplete {label} selection comparison")
        by, chosen[label] = choose(selected, seeds)
        if label == "Equal":
            by_fit = by
    bayes = {r["fit"]["corpus_index"]: r for r in reports if r["fit"]["truth"] == "reference" and r["fit"]["n"] == 10}
    rmses = {}
    ranges = []
    for short, functional in FUNCTIONALS.items():
        truth = bayes[0]["functionals"][functional]["truth"]
        bvalues = np.array([bayes[i]["functionals"][functional]["mean"] for i in range(30)])
        evalues = np.array([chosen["Equal"][i]["exact_functionals"][functional] for i in range(30)])
        add("BayesWins" + short, np.sum(abs(bvalues - truth) < abs(evalues - truth)), "int", paths + vpaths, f"count(abs(Bayes error)<abs(equal selection error)), {functional}")
        for label, selected in chosen.items():
            rmse = np.sqrt(np.mean([(selected[i]["exact_functionals"][functional] - truth)**2 for i in range(30)]))
            rmses[label, short] = rmse
            add(label + short + "RMSE", rmse, ".3f", vpaths, f"RMSE of lowest-loss {label} starts, {functional}")
        ranges.append(np.mean([np.ptp([by_fit[i, s]["exact_functionals"][functional] for s in seeds]) for i in range(30)]))
    for name, label, scale in (("SelectionEmulatedCalibration", "Equal", "fitted_calibration"),
                                ("SelectionExactCalibration", "Equal", "exact_calibration"),
                                ("ExactSelectionCalibration", "Exact", "exact_calibration")):
        add(name, np.mean([calibration_rmse(r, scale) for r in chosen[label].values()]), ".3f", vpaths, f"mean calibration RMSE: {label}, {scale}")
    add("WeightRMSEDifference", max(abs(rmses["Equal", s] - rmses["Weighted", s]) for s in FUNCTIONALS), ".3f", vpaths, "maximum absolute equal/weighted functional RMSE difference")
    for name, key, op, fmt in (("EffectiveMean", "effective_size", np.mean, ".0f"), ("EffectiveMin", "effective_size", min, ".0f"), ("LargestWeight", "largest_weight", max, ".3f")):
        add(name, op([r[key] for r in chosen["Weighted"].values()]), fmt, vpaths, f"{name} of selected prevalence-weighted fits")
    for name, op in (("StartRangeMin", min), ("StartRangeMax", max)):
        add(name, op(ranges), ".3f", vpaths, f"{name} of mean across-start functional ranges")
    overlaps, selected_paths = [], []
    for i in range(30):
        sets = []
        for seed in seeds:
            path = SMALL / "vpop_fits" / f"vpop_{i:03d}_{seed}.npz"
            sets.append(set(record.npz(path)["selected"]))
            selected_paths.append(path)
        overlaps.extend(len(a & b) / len(a | b) for a, b in combinations(sets, 2))
    add("Jaccard", np.mean(overlaps), ".3f", selected_paths, "mean pairwise Jaccard overlap of selected indices")

    primary_path = SMALL / "fits/finite_030_summary.json"
    primary = record.json(primary_path)
    computational = {"Primary": primary_path, "Reduced": ROOT / release["reduced_summary"],
                     "MC": SMALL / "fits/computational/finite_030_mc2x_summary.json"}
    diag_all = []
    for label, path in computational.items():
        result = record.json(path)
        fit_path = path.with_name(path.name.replace("_summary.json", ".npz"))
        fit = record.npz(fit_path)
        if label == "Reduced":
            require(result.get("reconstruction", {}).get("method") == "conditional_local_gaussian", "Reduced predictions were not reconstructed")
            require(result["source_fit_sha256"] == sha256(fit_path), "Reconstructed summary is stale")
            require(str(fit["emulator_sha256"]) == release["primary_emulator"]["sha256"], "Reconstruction used a different emulator")
            for source, expected in result["reconstruction"]["sources"].items():
                resolved = ROOT / release.get("reconstruction_source_paths", {}).get(source, source)
                require(sha256(resolved) == expected, f"Reconstruction source changed: {source}")
                record.source(resolved)
            add("ReducedCenters", int(fit["reduced_center_coordinates"]), "int", [fit_path], "reduced_center_coordinates")
            add("ReducedWidths", int(fit["reduced_width_coordinates"]), "int", [fit_path], "reduced_width_coordinates")
            add("ReductionFraction", float(fit["reduced_fraction"]), "pct", [fit_path], "reduced_fraction")
        for suffix, value, fmt, calculation in (
            ("Minutes", result["diagnostics"]["wall_seconds"] / 60, ".1f", "diagnostics.wall_seconds/60 (sampling only)"),
            ("Leapfrogs", int(fit["diagnostic_num_steps"].sum()), "comma", "sum(diagnostic_num_steps)"),
            ("Patients", int(fit["patients"]), "comma", "patients"),
            ("Bootstraps", int(fit["bootstraps"]), "comma", "bootstraps")):
            add(label + suffix, value, fmt, [path, fit_path], calculation)
        diag_all.append(result["diagnostics"])
        if label != "Primary":
            scaled = []
            for short, functional in FUNCTIONALS.items():
                baseline = primary["functionals"][functional]
                shift = result["functionals"][functional]["mean"] - baseline["mean"]
                scaled.append(abs(shift) / np.std(baseline["draws"], ddof=1))
                add(label + short + "Shift", shift, ".3f", [primary_path, path], f"posterior mean difference: {functional}")
            add(label + "MaxShiftSD", max(scaled), ".2f", [primary_path, path], "max(abs(mean difference)/primary posterior SD)")
    add("WallReduction", 1 - diag_all[1]["wall_seconds"] / diag_all[0]["wall_seconds"], "pct", list(computational.values()), "1-reduced/primary sampling wall time")
    add("ComputationalMinESS", min(d["minimum_ess"] for d in diag_all), ".0f", list(computational.values()), "minimum diagnostics.minimum_ess")
    add("ComputationalMaxRhat", max(d["maximum_split_rhat"] for d in diag_all), ".3f", list(computational.values()), "maximum diagnostics.maximum_split_rhat")
    add("ComputationalDivergences", sum(d["divergences"] for d in diag_all), "int", list(computational.values()), "sum diagnostics.divergences")

    sampler_path = ROOT / "artifacts/sampler_comparison.json"
    sampler = record.json(sampler_path)
    from tools.compare_small_samplers import comparison
    require(sampler == comparison(), "Sampler comparison is stale: run tools.compare_small_samplers")
    record.source(SMALL / "fits/computational/finite_030_aies.npz")
    record.source(SMALL / "fits/computational/finite_030_aies_summary.json")
    for name, value, fmt, pointer in (
        ("AIESMaxShift", sampler["maximum_absolute_mean_difference_primary_sd"], ".2f", "maximum_absolute_mean_difference_primary_sd"),
        ("AIESHalfShift", sampler["maximum_absolute_half_mean_difference_posterior_sd"], ".2f", "maximum_absolute_half_mean_difference_posterior_sd"),
        ("AIESAcceptance", sampler["aies_diagnostics"]["mean_acceptance"], ".3f", "aies_diagnostics.mean_acceptance"),
        ("AIESDraws", sampler["aies_diagnostics"]["draws"], "comma", "aies_diagnostics.draws"),
        ("AIESWalkers", sampler["aies_diagnostics"]["walkers"], "int", "aies_diagnostics.walkers")):
        add(name, value, fmt, [sampler_path], pointer)
    for name, key in (("AIESParameterShift", "maximum_absolute_mean_difference_pooled_sd"), ("AIESSDRatioMin", "minimum_sd_ratio"), ("AIESSDRatioMax", "maximum_sd_ratio")):
        add(name, sampler["population_coordinates"][key], ".2f", [sampler_path], f"population_coordinates.{key}")
    sampler_code = ROOT / "tools/check_small_aies.py"
    for node in ast.walk(ast.parse(sampler_code.read_text())):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument" and node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == "--warmup":
            default = next(k.value.value for k in node.keywords if k.arg == "default")
            add("AIESWarmup", default, "comma", [sampler_code], "--warmup default (historical run protocol)")
    check_path = ROOT / "artifacts/weighted_resampling_check.json"
    check = record.json(check_path)
    for name, key, op, fmt in (("ResamplingErrorMin", "mean_absolute_error", min, ".3f"),
                              ("ResamplingErrorMax", "mean_absolute_error", max, ".3f"),
                              ("ResamplingWorstError", "maximum_absolute_error", max, ".3f"),
                              ("ResamplingBanks", "replicates", lambda x: x, "int"),
                              ("ResamplingCandidates", "candidate_patients", lambda x: x, "comma"),
                              ("ResamplingDraws", "resampled_patients", lambda x: x, "comma")):
        add(name, op(check[key]), fmt, [check_path], f"{name}: {key}")

    eligibility_path = release["eligibility"]["configuration"]
    eligibility = record.json(eligibility_path)
    for name, key in (("EligEnsembles", "ensembles"), ("EligWalkers", "walkers"), ("EligWarmup", "warmup"), ("EligDraws", "samples"), ("EligPatients", "patients"), ("EligBootstraps", "bootstraps")):
        add(name, eligibility[key], "comma", [eligibility_path], key)
    add("EligDatasets", len(eligibility["replicate_ids"]), "int", [eligibility_path], "len(replicate_ids)")
    add("EligCohort", eligibility["n"], "int", [eligibility_path], "n")
    elig_emulator_path = release["eligibility"]["emulator"]["path"]
    require(sha256(ROOT / elig_emulator_path) == release["eligibility"]["emulator"]["sha256"],
            "Eligibility emulator differs from the manuscript release")
    study_manifest = record.json(release["eligibility"]["manifest"])
    require(study_manifest["config"] == eligibility, "Eligibility config differs from the staged study")
    require(study_manifest["files"]["artifacts/small_model/emulator.npz"] == sha256(ROOT / elig_emulator_path),
            "Eligibility emulator differs from the staged study")
    elig_emulator = record.npz(elig_emulator_path)
    add("EligTraining", len(elig_emulator["train"]), "comma", [elig_emulator_path], "len(train)")
    add("EligHidden", elig_emulator["W0"].shape[1], "int", [elig_emulator_path], "W0.shape[1]")
    if release["eligibility"]["status"] == "ready":
        add_eligibility_results(record, release, eligibility, elig_emulator_path)
    add_extended_vpop_results(record)
    from tools.audit_vpop_timings import analyze as timing_analysis
    timings = timing_analysis()
    for source in timings['source_sha256']:
        record.source(source)
    from tools.compare_vpop_paired import analyze as paired_analysis, CONFIG as paired_config
    paired = paired_analysis()
    for source in paired['source_sha256']:
        record.source(source)
    for name, value, fmt in (
        ('PairedBootstrapReplicates', paired['settings']['bootstrap_replicates'], 'comma'),
        ('PairedInterval', paired['settings']['interval_level'], 'pct'),
        ('PairedAlpha', paired['settings']['alpha'], '.2f'),
        ('PairedComparisons', paired['comparisons'], 'int'),
    ):
        add(name, value, fmt, [paired_config, 'tools/compare_vpop_paired.py'], 'paired comparison analysis setting: ' + name)
    add_pdac_results(record)
    from tools.pdac_prior_predictive import analyze as prior_predictive_analysis
    prior_predictive = prior_predictive_analysis()
    for source in prior_predictive['source_sha256']:
        record.source(source)
    record.source('tools/plot_pdac_combined.py')
    require(len(set(prior_predictive['bootstrap_cohorts'])) == 1,
            'PDAC prior cohort replicate counts differ')
    for name, value, fmt in (
        ('PDACPriorPopulations', prior_predictive['settings']['populations'], 'comma'),
        ('PDACPriorPatients', prior_predictive['patient_bank'], 'comma'),
        ('PDACPriorCohortReplicates', prior_predictive['bootstrap_cohorts'][0], 'comma'),
        ('PDACPriorPredictiveDraws', prior_predictive['settings']['predictive_draws_per_population'], 'comma'),
        ('PDACPriorEndpointShiftPct', prior_predictive['maximum_half_endpoint_shift_fraction'], 'pct'),
    ):
        add(name, value, fmt, list(prior_predictive['source_sha256']), 'PDAC prior predictive analysis: ' + name)
    from tools.compare_emulator_candidates import analyze as candidate_analysis
    candidates = candidate_analysis()
    for source in candidates['source_sha256']:
        record.source(source)
    require(candidates['test_patients'] == record.numbers['TestPatients']['value'],
            'Candidate comparison test count differs from the released benchmark')
    demo_path = ROOT / 'config/cohort_variability.json'
    demo = record.json(demo_path)
    for name, value in (
        ('Patients', demo['patients']), ('Replicates', demo['replicates']),
        ('ShownPatients', demo['shown_patients']), ('Day', demo['day']),
        ('SmallCohort', demo['cohort_sizes'][0]),
        ('LargeCohort', demo['cohort_sizes'][1]),
    ):
        add('Demo' + name, value, 'comma', [demo_path], 'simulation illustration setting: ' + name)
    record.source('tools/preview_cohort_variability.py')
    record.source('tools/plot_prior_populations.py')
    record.source('tools/plot_emulator_accuracy.py')
    record.source('small_emulator.py')
    record.source('tools/check_small_model_prior.py')
    record.source('small_benchmark.py')
    record.source("tools/plot_manuscript_comparisons.py")
    record.source("tools/plot_vpop_errors.py")
    record.source("tools/plot_style.py")
    for path in ("tools/build_manuscript_results.py", "tools/analyze_small_benchmark.py", "tools/analyze_small_vpop.py", "tools/compare_small_computational.py", "tools/compare_small_samplers.py", "small_model.py", "uv.lock"):
        record.source(path)
    for path in sorted(Path(bayes_vpop.__file__).parent.glob("*.py")):
        record.source(path)
    record.source("pyproject.toml")
    record.source("config/pdac_bundle.json")
    record.source("config/review_artifacts.json")
    for name in ("Cohorts", "Functionals", "Parameters", "HiddenLayers", "OptimizerStarts", "ReducedCenters", "ReducedWidths", "ReferenceLargePriorInitializations", "PerturbedCount", "EligEnsembles"):
        item = record.numbers[name]
        for suffix, fmt in (("Text", "words"), ("TextCap", "Words")):
            add(name + suffix, item["value"], fmt, item["sources"], item["calculation"])
    return {"schema_version": 1, "release": release, "numbers": record.numbers,
            "paired_comparisons": paired,
            "emulator_candidates": candidates,
            "vpop_timings": timings,
            "pdac_prior_predictive": prior_predictive,
            "source_sha256": dict(sorted(record.sources.items()))}


def add_pdac_results(record):
    from tools.plot_pdac_application import application_data
    rows, observed, low, high, center, sd, inside, outputs, archives = application_data()
    sources = ["data/calibration_targets.csv", "tools/plot_pdac_application.py",
               "calibration_data.py", *archives]
    for name, value, calculation in (
        ("PDACCohorts", len({r["cohort_id"] for r in rows}), "distinct calibration cohort IDs"),
        ("PDACOutside", int((~inside).sum()), "observations outside archived synthetic predictive intervals"),
        ("PDACOutputQuantities", outputs.shape[-1], "number of evaluated output quantiles"),
    ):
        record.add(name, value, "int", sources, calculation)
    settings = "manuscript/pdac_fitting.json"
    selection = record.json(settings)
    manifest = record.json(selection["run_manifest"])
    require(manifest["tag"] == selection["fit_tag"], "PDAC fit tag differs from run manifest")
    for key in ("ensembles", "walkers", "warmup"):
        require(selection[key] == manifest[key], f"PDAC {key} differs from run manifest")
    summary = selection["analysis"]
    analysis = record.json(summary)
    require(analysis["long"]["stored_iterations"] == manifest["retained_iterations"],
            "PDAC diagnostics use a different retained run length")
    for filename, expected in analysis["sources"].items():
        path = str(Path(summary).parent / filename)
        require(sha256(ROOT / path) == expected, f"PDAC analysis archive changed: {path}")
    data = analysis["long"]
    for name, key, fmt in (
        ("PDACAcceptance", "mean_acceptance", ".3f"),
        ("PDACParameterRhat", "parameter_maximum_rhat", ".3f"),
        ("PDACEffectiveIterations", "parameter_minimum_effective_ensemble_iterations", ".0f"),
        ("PDACDraws", "stored_iterations", "comma"),
        ("PDACOutputRhat", "output_maximum_rhat", ".3f"),
        ("PDACOutputRange", "output_maximum_run_mean_range_sd", ".2f"),
        ("PDACOutputMCSE", "output_maximum_mean_mcse_sd", ".3f"),
        ("PDACOutputOverlap", "output_minimum_pairwise_interval_overlap", ".3f"),
        ("PDACStatistics", "ppc_statistics", "int"),
        ("PDACInside", "ppc_inside", "int"),
    ):
        record.add(name, data[key], fmt, [summary], "long." + key)
    record.add("PDACOutputDraws", analysis["output_draws_per_ensemble"], "int",
               [summary], "output_draws_per_ensemble")
    basis_path = "artifacts/reduction_basis.npz"
    basis = record.npz(basis_path)
    for name, value, calculation in (
        ("PDACParameters", basis["B_mu"].shape[0], "B_mu.shape[0]"),
        ("PDACCenters", basis["B_mu"].shape[1], "B_mu.shape[1]"),
        ("PDACWidths", basis["B_w"].shape[1], "B_w.shape[1]"),
    ):
        record.add(name, value, "int", [basis_path], calculation)
    settings = "manuscript/pdac_fitting.json"
    data = record.json(settings)
    for name, key, fmt in (("PDACWarmup", "warmup", "comma"),
                            ("PDACEnsembles", "ensembles", "int"),
                            ("PDACWalkers", "walkers", "int")):
        record.add(name, data[key], fmt, [settings, *data["sources"]], key)


def add_eligibility_results(record, release, config, emulator_path):
    selection = release["eligibility"]
    require(bool(selection.get("diagnostics_review")), "Eligibility release needs a diagnostic review decision")
    path = ROOT / selection["results"]
    result = record.json(path)
    require(result["config"] == config, "Eligibility results use different settings")
    require(result["functional_names"] == list(FUNCTIONALS.values()), "Eligibility functional order differs")
    expected = {(r, v) for r in config["replicate_ids"] for v in ("weighted", "unweighted")}
    require(len(result["rows"]) == len(expected) and
            {(r["replicate"], r["variant"]) for r in result["rows"]} == expected,
            "Eligibility aggregate is missing or duplicates replicates")
    source_paths = [path]
    manifest = None
    for replicate in config["replicate_ids"]:
        completion_path = path.parent / f"replicate_{replicate:03d}/complete.json"
        completion = record.json(completion_path)
        source_paths.append(completion_path)
        this_manifest = completion["manifest"]
        if manifest is None:
            manifest = this_manifest
        require(this_manifest == manifest, "Eligibility replicate manifests differ")
    require(manifest["config"] == config, "Eligibility completion config differs")
    require(manifest["files"]["artifacts/small_model/emulator.npz"] == sha256(ROOT / emulator_path),
            "Eligibility fits use another emulator")
    for variant, prefix in (("weighted", "EligWeighted"), ("unweighted", "EligUnweighted")):
        selected = [r for r in result["rows"] if r["variant"] == variant]
        report = result["summary"][variant]
        flagged = [r["replicate"] for r in selected if r["flagged"]]
        require(report["flagged_replicates"] == flagged, "Eligibility diagnostic flags differ")
        record.add(prefix + "Flagged", len(flagged), "int", source_paths, "number of flagged replicates (retained in aggregate)")
        record.add(prefix + "MaxRhat", max(r["diagnostics"]["maximum_ensemble_summary_rhat"] for r in selected), ".3f", source_paths, "maximum independent-ensemble summary Rhat")
        record.add(prefix + "UnreliableTau", sum(not r['diagnostics']['autocorrelation_estimate_reliable'] for r in selected), "int", source_paths, "count of unreliable autocorrelation estimates")
        for target, target_prefix, names in (("eligible", "Selected", FUNCTIONALS), ("full_population", "Full", FUNCTIONALS),
                                            ("parameter_centers", "Center", dict(zip(("C", "A", "Growth", "Mu", "POne", "PTwo", "GTwo", "GThree"), result["parameter_names"]))),
                                            ("parameter_widths", "Width", dict(zip(("C", "A", "Growth", "Mu", "POne", "PTwo", "GTwo", "GThree"), result["parameter_names"])))):
            errors = np.asarray([r[target]["error"] for r in selected])
            coverage = np.asarray([r[target]["covered" if target == "eligible" else "contains_truth"] for r in selected]).mean(0)
            for label, key, expected_values in (("Bias", "bias", errors.mean(0)), ("RMSE", "rmse", np.sqrt((errors**2).mean(0))), ("Coverage", "coverage", coverage)):
                np.testing.assert_allclose(report[target][key], expected_values, atol=1e-12)
                for index, short in enumerate(names):
                    record.add(prefix + target_prefix + short + label, expected_values[index], ".2f" if key == "coverage" else ".3f", source_paths,
                               f"summary.{variant}.{target}.{key}[{index}]; recomputed from all replicate rows")
                    if key == 'coverage':
                        record.add(prefix + target_prefix + short + 'CoveragePct', expected_values[index], 'pct', source_paths,
                                   f"summary.{variant}.{target}.coverage[{index}], percent")
    record.add('EligFits', len(result['rows']), 'int', source_paths, 'number of fitted datasets x variants')
    record.add('EligRhatFlagged', sum(r['diagnostics']['maximum_ensemble_summary_rhat'] > config['maximum_rhat_for_flag'] for r in result['rows']), 'int', source_paths, 'count of ensemble-summary Rhat flags')
    record.add('EligRhatThreshold', config['maximum_rhat_for_flag'], '.2f', [selection['configuration']], 'maximum_rhat_for_flag')
    record.add('EligUnreliableTau', sum(not r['diagnostics']['autocorrelation_estimate_reliable'] for r in result['rows']), 'int', source_paths, 'count of unreliable autocorrelation estimates')
    for name, key in (('EligPredictionDraws', 'prediction_draws'), ('EligPredictionPatients', 'prediction_patients'), ('EligTruthPatients', 'truth_patients')):
        record.add(name, config[key], 'comma', [selection['configuration']], key)
    record.add('EligHalfPredictionDraws', config['prediction_draws'] / 2, 'int', [selection['configuration']], 'prediction_draws/2')
    stability_path = ROOT / selection['stability_results']
    stability = record.json(stability_path)
    require(stability['replicates'] == len(config['replicate_ids']), 'Stability study replicate count differs')
    require(stability['functional_names'] == result['functional_names'], 'Stability functionals differ')
    stability_reports = []
    for source, expected_hash in stability['sources'].items():
        require(sha256(ROOT / source) == expected_hash, f'Stale stability input: {source}')
        item = record.json(source)
        # The remote fit paths are immutable provenance identifiers, not local paths.
        # Tie the downloaded reports to the released local per-dataset JSON inputs.
        for filename in ('settings.json', 'transfer.json', 'complete.json'):
            local = path.parent / f"replicate_{item['replicate']:03d}" / filename
            hashes = [value for key, value in item['provenance'].items() if key.endswith(f"/replicate_{item['replicate']:03d}/{filename}")]
            require(hashes == [sha256(local)], f'Stability analysis used different {filename}')
            record.source(local)
        stability_reports.append(item)
    require(sorted(r['replicate'] for r in stability_reports) == config['replicate_ids'], 'Stability reports missing or duplicated')
    stability_sources = [stability_path, *stability['sources']]
    for variant, prefix in (('weighted', 'EligWeighted'), ('unweighted', 'EligUnweighted')):
        for target, target_prefix in (('full_population', 'Full'), ('eligible', 'Selected')):
            for subset, subset_prefix in (('first_half', 'First'), ('second_half', 'Second')):
                entries = [r['results'][variant][target]['subsets'][subset] for r in stability_reports]
                errors = np.array([e['error'] for e in entries])
                rmses = np.sqrt(np.mean(errors**2, axis=0))
                np.testing.assert_allclose(rmses, stability['summary'][variant][target]['subsets'][subset]['rmse'])
                for index, name in enumerate(FUNCTIONALS):
                    record.add(prefix + target_prefix + subset_prefix + name + 'RMSE', rmses[index], '.3f', stability_sources,
                               f'{variant}.{target}.{subset}: RMSE across all datasets')
        # Require the stability baseline to reproduce the release's main metrics.
        for target in ('full_population', 'eligible'):
            for key in ('rmse', 'bias', 'coverage'):
                np.testing.assert_allclose(stability['summary'][variant][target]['subsets']['all'][key],
                                           result['summary'][variant][target][key], rtol=2e-5, atol=2e-5)
    full_mean, full_endpoint, growth_endpoint = [], [], []
    for item in stability_reports:
        for variant in ('weighted', 'unweighted'):
            for target, destination in (('full_population', full_endpoint), ('growth_parameters', growth_endpoint)):
                t = item['results'][variant][target]
                subsets, scale = t['subsets'], np.array(t['posterior_sd'])
                destination.extend((abs(np.subtract(subsets['first_half'][k], subsets['second_half'][k])) / scale).max()
                                   for k in ('lower', 'upper'))
            full_mean.extend(item['results'][variant]['full_population']['pooled_half_mean_shift_sd'])
    record.add('EligStabilityMaxMeanShift', max(full_mean), '.2f', stability_sources, 'maximum pooled-half full-population mean shift / posterior SD')
    record.add('EligStabilityMaxEndpointShift', max(full_endpoint), '.2f', stability_sources, 'maximum pooled-half full-population interval endpoint shift / posterior SD')
    record.add('EligStabilityMaxGrowthEndpointShift', max(growth_endpoint), '.3f', stability_sources, 'maximum pooled-half growth-parameter endpoint shift / posterior SD')


def macros(result):
    lines = ["% Generated by tools.build_manuscript_results; do not edit."]
    for name, item in sorted(result["numbers"].items()):
        lines.append(r"\newcommand{\Result" + name + "}{" + item["formatted"] + "}")
    return "\n".join(lines) + "\n"


FIGURES = (
    "small_model_recovery_finite.png", "small_model_parameter_contraction_finite.png",
    "small_model_vpop_comparison_n10.png", "small_model_computational_checks.png",
    "small_model_vpop_comparison_all.png", "small_model_interval_scores.png",
    "small_model_eligibility_comparison.png", "pdac_inference_uncertainty.png",
    "cohort_variability_demo.png", "prior_population_trajectories.png",
    "emulator_accuracy_day15.png", "emulator_accuracy_day20.png",
)
FIGURES += tuple(str(Path(name).with_suffix('.pdf')) for name in FIGURES)


def add_extended_vpop_results(record):
    record.source("config/vpop_matched_artifacts.json")
    path = SMALL / "vpop_extended_comparison_matched.json"
    report = record.json(path)
    for source, expected in report["source_sha256"].items():
        # This comparison predates mixed cohort sizes. Verify the archived
        # generator rather than changing the checksum of the completed analysis.
        if source == "small_benchmark.py":
            source = PAPER / "provenance" / f"{expected}.txt"
        key = record.source(source)
        require(record.sources[key] == expected,
                f"Extended VPop comparison has stale input: {source}")
    for truth, label in (("reference", "Reference"),
                         ("reference_middle", "ReferenceMiddle"),
                         ("perturbed", "Perturbed")):
        group = report["groups"][truth]
        for method, method_label in (("bayes", "Bayes"), ("equal", "Equal"),
                                     ("weighted", "Weighted")):
            record.add(label + method_label + "CalibrationRMSE",
                       group["calibration"][method]["mean_rmse"], ".3f", [path],
                       f"groups.{truth}.calibration.{method}.mean_rmse")
            if truth in ("perturbed", "reference_middle") and method != "bayes":
                for short, name in FUNCTIONALS.items():
                    record.add(label + method_label + short + "RMSE",
                               group["recovery"][name][method]["rmse"], ".3f", [path],
                               f"groups.{truth}.recovery.{name}.{method}.rmse")
        record.add(label + "CalibrationBankDifference",
                   group["maximum_bayes_bank_rmse_difference"], ".3f", [path],
                   f"groups.{truth}.maximum_bayes_bank_rmse_difference")
    settings = report["groups"]["reference"]["calibration_settings"]
    for name, value in (("CalibrationDraws", settings["posterior_draws"]),
                        ("CalibrationPatients", settings["patients_per_bank"]),
                        ("CalibrationBanks", len(settings["patient_seeds"]))):
        record.add(name, value, "comma", [path], f"calibration_settings.{name}")

    predictive_path = PAPER / "generated/small_posterior_predictive.json"
    predictive = record.json(predictive_path)
    for source, expected in predictive["source_sha256"].items():
        key = record.source(source)
        require(record.sources[key] == expected,
                f"Benchmark posterior predictive check has stale input: {source}")
    require(predictive["interval_probability"] == record.numbers["Interval"]["value"],
            "Benchmark predictive intervals differ from the manuscript interval level")
    for group, label in (("reference", "Reference"),
                         ("reference_middle", "ReferenceMiddle"),
                         ("perturbed", "Perturbed")):
        checked = predictive["groups"][group]
        require(checked["indices"] == report["groups"][group]["indices"],
                f"Predictive check and VPop comparison use different datasets: {group}")
        for field in ("inside", "below", "above", "total"):
            record.add(label + "Predictive" + field.capitalize(), checked[field],
                       "int", [predictive_path], f"groups.{group}.{field}")
        for method, method_label in (("equal", "Equal"), ("weighted", "Weighted")):
            selected = checked["selection"][method]
            require(selected["total"] == checked["total"],
                    f"Predictive summaries do not pair with Bayes: {group}, {method}")
            for field in ("below", "inside", "above", "median_width_ratio_to_bayes"):
                is_ratio = field == "median_width_ratio_to_bayes"
                suffix = "WidthRatio" if is_ratio else field.capitalize()
                record.add(label + method_label + "Predictive" + suffix, selected[field],
                           ".2f" if is_ratio else "int", [predictive_path],
                           f"groups.{group}.selection.{method}.{field}")
    for key, label in (("posterior_draws", "Draws"), ("cohorts_per_draw", "Cohorts")):
        record.add("BenchmarkPredictive" + label, predictive[key], "int", [predictive_path], key)


def generate_figures():
    from tools.plot_emulator_accuracy import main as emulator_accuracy
    from tools.plot_prior_populations import main as prior_populations
    from tools.preview_cohort_variability import main as cohort_variability
    from tools.analyze_small_benchmark import parameter_summary
    from tools.plot_manuscript_comparisons import recovery_panels, contraction_panels, vpop_panels, eligibility_panels
    from tools.analyze_small_vpop import main as vpop
    from tools.compare_small_computational import main as computational
    from tools.plot_pdac_application import plot_inference
    reports = [json.loads(p.read_text()) for p in sorted((SMALL / "fits").glob("finite_*_summary.json"))]
    rows = recovery(reports)
    recovery_panels(rows)
    parameters = parameter_summary(reports)
    contraction_panels(parameters)
    vpop_panels()
    eligibility_panels()
    plot_inference()
    cohort_variability(ROOT / 'output')
    prior_populations(ROOT / 'output')
    emulator_accuracy(ROOT / 'output')
    with contextlib.redirect_stdout(io.StringIO()):
        vpop()
        computational()


def check_literal_numbers(text, allowed, source="manuscript/main.tex"):
    """Exact-line exceptions only for mathematical notation and front matter.

    An added or altered hard-coded numeric claim cannot inherit an exception.
    Macro names, citation keys, and figure/layout commands carry no result values.
    """
    for number, line in enumerate(text.splitlines(), 1):
        stripped = re.sub(r"\\(?:cite|ref|label|url|includegraphics)(?:\[[^\]]*\])?\{[^}]*\}", "", line)
        stripped = re.sub(r"(?:IL-|interleukin-)2|q90", "", stripped)
        if re.search(r"\d", stripped):
            require(line.strip() in allowed, f"Untracked numerical literal at {source}:{number}: {line.strip()}")


def check_macros(text, numbers):
    used = set(re.findall(r"\\Result([A-Za-z]+)", text))
    require(used <= numbers.keys(), f"Undefined result macros: {sorted(used - numbers.keys())}")


def check_documents(numbers, allowed, *, ready=False):
    for name in ("main.tex", "supporting.tex"):
        manuscript = (PAPER / name).read_text()
        if ready:
            require(not re.search(r"pending|in progress|running study|will be added", manuscript, re.I),
                    f"Provisional study text remains in {name}")
        check_macros(manuscript, numbers)
        check_literal_numbers(manuscript, allowed, source=f"manuscript/{name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--figures", action="store_true", help="Regenerate all manuscript figures before recording their provenance")
    parser.add_argument("--ready", action="store_true", help="Require completed, reviewed eligibility results and no provisional study text")
    args = parser.parse_args()
    require(not (args.check and args.figures), "--check must be read-only")
    result = build()
    figure_path = PAPER / "generated/figure_manifest.json"
    if args.figures:
        generate_figures()
    figures = {"source_sha256": result["source_sha256"],
               "figure_sha256": {name: sha256(ROOT / "output" / name) for name in FIGURES}}
    if args.figures:
        figure_path.parent.mkdir(parents=True, exist_ok=True)
        figure_path.write_text(json.dumps(figures, indent=2, sort_keys=True) + "\n")
    else:
        require(figure_path.exists() and json.loads(figure_path.read_text()) == figures,
                "Figures are stale or unmanifested; run with --figures")
    result["figure_sha256"] = figures["figure_sha256"]
    if args.ready:
        require(result["release"]["eligibility"]["status"] == "ready", "Eligibility validation is not released yet")
    allowed = json.loads((PAPER / "literal_allowlist.json").read_text())
    check_documents(result["numbers"], allowed, ready=args.ready)
    outputs = {
        PAPER / "generated/numbers.json": json.dumps(result, indent=2, sort_keys=True) + "\n",
        PAPER / "generated/results_macros.tex": macros(result),
    }
    from tools.compare_vpop_paired import render_table as paired_table
    outputs[PAPER / 'generated/vpop_paired_comparisons.json'] = json.dumps(result['paired_comparisons'], indent=2, sort_keys=True)+'\n'
    outputs[PAPER / 'generated/vpop_paired_table.tex'] = paired_table(result['paired_comparisons'])
    from tools.compare_emulator_candidates import render_table as candidate_table
    outputs[PAPER / 'generated/emulator_candidates.json'] = json.dumps(result['emulator_candidates'], indent=2, sort_keys=True)+'\n'
    outputs[PAPER / 'generated/emulator_candidates_table.tex'] = candidate_table(result['emulator_candidates'])
    from tools.audit_vpop_timings import render_table as timing_table
    outputs[PAPER / 'generated/vpop_timings.json'] = json.dumps(result['vpop_timings'], indent=2, sort_keys=True)+'\n'
    outputs[PAPER / 'generated/vpop_timings_table.tex'] = timing_table(result['vpop_timings'])
    outputs[PAPER / 'generated/pdac_prior_predictive.json'] = json.dumps(result['pdac_prior_predictive'], indent=2, sort_keys=True)+'\n'
    for path, content in outputs.items():
        if args.check:
            require(path.exists() and path.read_text() == content, f"Stale manuscript record: {path.relative_to(ROOT)}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
    print(f"{'Verified' if args.check else 'Generated'} {len(result['numbers'])} data-sourced manuscript macros")


if __name__ == "__main__":
    main()
