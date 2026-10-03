"""Summarize the n=10 Bayesian and selection-VPop comparison."""

from __future__ import annotations

import csv
import json
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
from tools.plot_style import apply_style, save_figure, SLATE, OCHRE, PLUM, RUST, PALE, CONTRACTION

apply_style()
import numpy as np

from small_benchmark import ARTIFACT_DIR, FIT_DIR, load_design


ROOT = Path(__file__).resolve().parents[1]
VPOP_DIR = ARTIFACT_DIR / "vpop_fits"
LABELS = {
    "untreated_tumor_day20_median": "Untreated median",
    "untreated_tumor_day20_iqr": "Untreated IQR",
    "adoptive_il2_tumor_day20_q90": "Combination q90",
    "adoptive_il2_incremental_response_day20": "Incremental benefit",
}


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def metrics(values, truth):
    error = np.asarray(values) - truth
    return float(np.mean(error)), float(np.sqrt(np.mean(error**2)))


def choose(reports, seeds):
    by_fit = {(x["corpus_index"], x["seed_index"]): x for x in reports}
    chosen = {i: min((by_fit[i, seed] for seed in seeds), key=lambda x: x["loss"])
              for i in range(30)}
    return by_fit, chosen


def calibration_rmse(report, scale):
    error = np.asarray(report[scale]) - report["target"]
    return np.sqrt(np.mean(error**2))


def plot_diagnostics(chosen, exact_chosen, weighted_chosen, output):
    groups = (
        ("Equal\nemulator", chosen, "fitted_calibration", "C2"),
        ("Equal\nexact eval.", chosen, "exact_calibration", "C2"),
        ("Equal\nexact fit", exact_chosen, "exact_calibration", "C3"),
        ("Weighted\nemulator", weighted_chosen, "fitted_calibration", "C4"),
        ("Weighted\nexact eval.", weighted_chosen, "exact_calibration", "C4"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    rng = np.random.default_rng(2)
    for x, (label, reports, scale, color) in enumerate(groups):
        values = np.array([calibration_rmse(reports[i], scale) for i in range(30)])
        axes[0].scatter(x + rng.uniform(-.12, .12, len(values)), values,
                        s=14, alpha=.55, color=color)
        axes[0].plot((x - .2, x + .2), (np.median(values),) * 2,
                     color="black", lw=2)
    axes[0].set_xticks(range(len(groups)), [x[0] for x in groups])
    axes[0].set_ylabel("Calibration RMSE")
    axes[0].set_title("Calibration agreement")
    axes[0].grid(axis="y", alpha=.2)

    effective = np.array([weighted_chosen[i]["effective_size"] for i in range(30)])
    largest = 100 * np.array([weighted_chosen[i]["largest_weight"]
                              for i in range(30)])
    axes[1].scatter(effective, largest, color="C4", s=22, alpha=.7)
    axes[1].axvline(1000, color="0.5", ls="--", lw=1)
    axes[1].set_xlabel("Effective population size")
    axes[1].set_ylabel("Largest patient weight (%)")
    axes[1].set_title("Weight concentration")
    axes[1].grid(alpha=.2)
    fig.tight_layout()
    save_figure(fig, output, dpi=180)
    plt.close(fig)


def main():
    design = load_design()
    seeds = range(len(design["selection_vpop"]["optimizer_seeds"]))
    all_reports = [json.loads(path.read_text()) for path in sorted(
        VPOP_DIR.glob("vpop_*.json")
    )]
    all_reports = [x for x in all_reports
                   if x["truth"] == "reference" and x["n"] == 10]
    reports = [x for x in all_reports
               if x.get("fit_outputs", "emulator") == "emulator"
               and x.get("weighting", "equal") == "equal"]
    exact_reports = [x for x in all_reports if x.get("fit_outputs") == "exact"
                     and x.get("weighting", "equal") == "equal"]
    weighted_reports = [x for x in all_reports
                        if x.get("fit_outputs", "emulator") == "emulator"
                        and x.get("weighting") == "prevalence"]
    if any(len(x) != 90 for x in (reports, exact_reports, weighted_reports)):
        raise SystemExit("expected 90 fits for each VPop comparison")
    by_fit, chosen = choose(reports, seeds)
    _, exact_chosen = choose(exact_reports, seeds)
    _, weighted_chosen = choose(weighted_reports, seeds)
    truths = json.loads((ARTIFACT_DIR / "benchmark.json").read_text())[
        "truth_functionals"
    ]["reference"]
    bayes = {}
    for path in sorted(FIT_DIR.glob("finite_*_summary.json")):
        report = json.loads(path.read_text())
        if report["fit"]["truth"] == "reference" and report["fit"]["n"] == 10:
            bayes[report["fit"]["corpus_index"]] = report

    recovery_rows = []
    plotted = {}
    for name, truth in truths.items():
        bayes_values = [bayes[i]["functionals"][name]["mean"] for i in range(30)]
        vpop_values = [chosen[i]["exact_functionals"][name] for i in range(30)]
        exact_values = [exact_chosen[i]["exact_functionals"][name]
                        for i in range(30)]
        weighted_values = [weighted_chosen[i]["exact_functionals"][name]
                           for i in range(30)]
        plotted[name] = bayes_values, vpop_values, weighted_values, truth
        for method, values in (("finite_cohort_bayes", bayes_values),
                               ("selection_vpop", vpop_values),
                               ("selection_vpop_exact", exact_values),
                               ("prevalence_weighted_vpop", weighted_values)):
            bias, rmse = metrics(values, truth)
            recovery_rows.append({
                "method": method, "functional": name, "replicates": 30,
                "bias": bias, "rmse": rmse,
            })

    calibration_rows = []
    comparisons = (("selection_vpop", chosen, "fitted_calibration"),
                   ("selection_vpop", chosen, "exact_calibration"),
                   ("selection_vpop_exact", exact_chosen, "exact_calibration"),
                   ("prevalence_weighted_vpop", weighted_chosen,
                    "fitted_calibration"),
                   ("prevalence_weighted_vpop", weighted_chosen,
                    "exact_calibration"))
    for method, selected, scale in comparisons:
        values = [np.sqrt(np.mean((np.asarray(selected[i][scale])
                                  - selected[i]["target"]) ** 2)) for i in range(30)]
        calibration_rows.append({
            "method": method, "evaluation": scale, "replicates": len(values),
            "mean_rmse": np.mean(values), "median_rmse": np.median(values),
            "q90_rmse": np.quantile(values, .9),
        })

    stability_rows = []
    for name in truths:
        ranges = [np.ptp([by_fit[i, seed]["exact_functionals"][name]
                          for seed in seeds]) for i in range(30)]
        stability_rows.append({
            "quantity": name, "mean_seed_range": np.mean(ranges),
            "maximum_seed_range": np.max(ranges),
        })
    overlaps = []
    for i in range(30):
        sets = [set(np.load(VPOP_DIR / f"vpop_{i:03d}_{seed}.npz")["selected"])
                for seed in seeds]
        overlaps.extend(len(a & b) / len(a | b) for a, b in combinations(sets, 2))
    stability_rows.append({
        "quantity": "selected_patient_jaccard",
        "mean_seed_range": np.mean(overlaps),
        "maximum_seed_range": np.max(overlaps),
    })
    stability_rows.append({
        "quantity": "total_wall_seconds_three_starts",
        "mean_seed_range": np.median([
            sum(by_fit[i, seed]["wall_seconds"] for seed in seeds) for i in range(30)
        ]),
        "maximum_seed_range": np.max([
            sum(by_fit[i, seed]["wall_seconds"] for seed in seeds) for i in range(30)
        ]),
    })

    write_csv(ARTIFACT_DIR / "vpop_recovery_metrics_n10.csv", recovery_rows)
    write_csv(ARTIFACT_DIR / "vpop_calibration_metrics_n10.csv", calibration_rows)
    write_csv(ARTIFACT_DIR / "vpop_stability_metrics_n10.csv", stability_rows)
    weight_rows = [{
        "corpus_index": i,
        "effective_size": weighted_chosen[i]["effective_size"],
        "largest_weight": weighted_chosen[i]["largest_weight"],
    } for i in range(30)]
    write_csv(ARTIFACT_DIR / "vpop_weight_metrics_n10.csv", weight_rows)

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
    rng = np.random.default_rng(1)
    for ax, (name, values) in zip(axes, plotted.items()):
        bayes_values, vpop_values, weighted_values, truth = values
        groups = ((0, bayes_values, SLATE), (1, vpop_values, OCHRE),
                  (2, weighted_values, PLUM))
        for x, estimates, color in groups:
            ax.scatter(x + rng.uniform(-.08, .08, len(estimates)),
                       np.asarray(estimates) - truth, s=12, alpha=.55, color=color)
        ax.axhline(0, color="0.4", lw=1)
        ax.set_title(LABELS[name])
        ax.set_xticks((0, 1, 2), ("Bayes", "Equal\nselection",
                                 "Weighted\nselection"), rotation=15)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Point-estimate error")
    fig.tight_layout()
    output = ROOT / "output/small_model_vpop_comparison_n10.png"
    output.parent.mkdir(exist_ok=True)
    save_figure(fig, output, dpi=180)
    plt.close(fig)
    plot_diagnostics(
        chosen, exact_chosen, weighted_chosen,
        ROOT / "output/small_model_vpop_diagnostics_n10.png",
    )
    print(json.dumps({
        "recovery": recovery_rows,
        "calibration": calibration_rows,
        "stability": stability_rows,
        "weights": weight_rows,
    }, indent=2))


if __name__ == "__main__":
    main()
