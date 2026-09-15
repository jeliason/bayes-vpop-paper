"""Aggregate and plot the locked small-model study."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from small_benchmark import ARTIFACT_DIR, FIT_DIR, load_design
from small_model import PARAMETER_NAMES


OUTPUT = Path(__file__).resolve().parents[1] / "output"
LABELS = {
    "untreated_tumor_day20_median": "Untreated median",
    "untreated_tumor_day20_iqr": "Untreated IQR",
    "adoptive_il2_tumor_day20_q90": "Combination q90",
    "adoptive_il2_incremental_response_day20": "Incremental benefit",
}
METHODS = {"finite": "Finite cohort", "population": "Population centered"}
COLORS = {"finite": "C0", "population": "C1"}
FUNCTIONAL_COLORS = {name: f"C{i}" for i, name in enumerate(LABELS)}


def wilson(covered, total, z=1.959964):
    p = covered / total
    denominator = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denominator
    half = z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denominator
    return center - half, center + half


def interval_score(truth, lower, upper, alpha=.1):
    """Proper score for a central (1 - alpha) interval; smaller is better."""
    return (
        upper - lower
        + 2 / alpha * max(lower - truth, 0)
        + 2 / alpha * max(truth - upper, 0)
    )


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    fields.extend(key for row in rows for key in row if key not in fields)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_reports():
    return [json.loads(path.read_text())
            for path in sorted(FIT_DIR.glob("*_summary.json"))]


def recovery(reports):
    groups = defaultdict(list)
    for report in reports:
        fit = report["fit"]
        for name, result in report["functionals"].items():
            groups[fit["center"], fit["truth"], fit["n"], name].append(result)

    rows = []
    for (method, truth, n, name), values in sorted(groups.items()):
        error = np.array([value["mean"] - value["truth"] for value in values])
        covered = sum(value["covered"] for value in values)
        low, high = wilson(covered, len(values))
        rows.append({
            "method": method, "truth": truth, "n": n, "functional": name,
            "replicates": len(values), "bias": np.mean(error),
            "rmse": np.sqrt(np.mean(error**2)),
            "coverage": covered / len(values),
            "coverage_lower": low, "coverage_upper": high,
            "mean_interval_width": np.mean([value["width"] for value in values]),
            "mean_interval_score": np.mean([
                interval_score(
                    value["truth"], value["lower"], value["upper"]
                )
                for value in values
            ]),
        })
    return rows


def parameter_summary(reports):
    groups = defaultdict(list)
    design = load_design()["population_truths"]
    tail = .05
    for report in reports:
        fit = report["fit"]
        path = FIT_DIR / f'{fit["center"]}_{fit["corpus_index"]:03d}.npz'
        with np.load(path) as posterior:
            for kind, key in (("center", "z_mu"), ("log_width", "z_w")):
                truth = design[fit["truth"]][f"{kind}_z"]
                for j, name in enumerate(PARAMETER_NAMES):
                    draws = posterior[key][:, j]
                    lower, upper = np.quantile(draws, (tail, 1 - tail))
                    generating_value = truth.get(name, 0.0)
                    groups[
                        fit["center"], fit["truth"], fit["n"], kind, name,
                        generating_value,
                    ].append({
                        "mean": np.mean(draws),
                        "contraction": 1 - np.var(draws, ddof=1),
                        "lower": lower, "upper": upper,
                        "covered": lower <= generating_value <= upper,
                    })

    rows = []
    for key, values in sorted(groups.items()):
        method, truth, n, kind, name, generating_value = key
        error = np.array([value["mean"] - generating_value for value in values])
        covered = sum(value["covered"] for value in values)
        low, high = wilson(covered, len(values))
        rows.append({
            "method": method, "truth": truth, "n": n, "coordinate": kind,
            "parameter": name, "generating_value": generating_value,
            "replicates": len(values),
            "bias": np.mean(error), "rmse": np.sqrt(np.mean(error**2)),
            "coverage": covered / len(values),
            "coverage_lower": low, "coverage_upper": high,
            "mean_interval_width": np.mean(
                [value["upper"] - value["lower"] for value in values]
            ),
            "mean_interval_score": np.mean([
                interval_score(
                    generating_value, value["lower"], value["upper"]
                )
                for value in values
            ]),
            "mean_contraction": np.mean(
                [value["contraction"] for value in values]
            ),
        })
    return rows


def diagnostics(reports):
    rows = []
    for report in reports:
        fit, values = report["fit"], report["diagnostics"]
        path = FIT_DIR / f'{fit["center"]}_{fit["corpus_index"]:03d}.npz'
        with np.load(path) as posterior:
            retained_steps = int(posterior["diagnostic_num_steps"].sum())
        rows.append({**fit, **values,
                     "retained_leapfrog_steps": retained_steps})
    return rows


def plot_recovery(rows, output):
    reference = [row for row in rows if row["truth"] == "reference"]
    selected = reference or rows
    names = list(LABELS)
    sizes = sorted({row["n"] for row in selected})
    methods = [method for method in METHODS
               if any(row["method"] == method for row in selected)]
    fields = (
        ("rmse", "RMSE"),
        ("mean_interval_width", "Mean interval width"),
        ("mean_interval_score", "90% interval score"),
        ("coverage", "90% coverage"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), sharex=len(sizes) > 1)
    for ax, (field, label) in zip(axes.flat, fields):
        for i, name in enumerate(names):
            for k, method in enumerate(methods):
                values = sorted(
                    (row for row in selected
                     if row["functional"] == name and row["method"] == method),
                    key=lambda row: row["n"],
                )
                x = [i + .15 * (k - (len(methods) - 1) / 2)] \
                    if len(sizes) == 1 else [row["n"] for row in values]
                style = "-" if k == 0 else "--"
                ax.plot(
                    x, [row[field] for row in values], marker="o", ls=style,
                    color=FUNCTIONAL_COLORS[name],
                )
                if field == "coverage":
                    y = np.array([row["coverage"] for row in values])
                    low = np.array([row["coverage_lower"] for row in values])
                    high = np.array([row["coverage_upper"] for row in values])
                    ax.errorbar(
                        x, y, yerr=(y - low, high - y), fmt="none",
                        color=FUNCTIONAL_COLORS[name], alpha=.45,
                    )
        if field == "coverage":
            ax.axhline(.9, color="0.5", ls="--", lw=1)
            ax.set_ylim(0, 1.02)
        ax.set_title(label)
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
        if len(sizes) == 1:
            ax.set_xticks(range(len(names)), [LABELS[name] for name in names],
                          rotation=25, ha="right")
        else:
            ax.set_xscale("log")
            ax.set_xticks(sizes, [str(size) for size in sizes])
            ax.set_xticks([], minor=True)
            ax.set_xlabel("Cohort size")
    handles = [
        Line2D([0], [0], color=FUNCTIONAL_COLORS[name], marker="o",
               label=LABELS[name])
        for name in names
    ]
    if len(methods) > 1:
        handles += [
            Line2D([0], [0], color="0.35", ls="-" if k == 0 else "--",
                   label=METHODS[method])
            for k, method in enumerate(methods)
        ]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .86 if len(methods) > 1 else .91))
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_parameters(rows, output):
    reference = [row for row in rows if row["truth"] == "reference"]
    rows = reference or rows
    sizes = sorted({row["n"] for row in rows})
    methods = [method for method in METHODS
               if any(row["method"] == method for row in rows)]
    if len(sizes) == 1:
        fields = (("bias", "Bias"), ("coverage", "90% coverage"),
                  ("mean_contraction", "Mean contraction"))
        fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True)
        for i, kind in enumerate(("center", "log_width")):
            for j, (field, label) in enumerate(fields):
                ax = axes[i, j]
                for method in methods:
                    color = COLORS[method]
                    values = [row for row in rows
                              if row["coordinate"] == kind
                              and row["method"] == method]
                    values.sort(key=lambda row: PARAMETER_NAMES.index(row["parameter"]))
                    x = np.arange(8)
                    ax.plot(x, [row[field] for row in values], "o-",
                            color=color, label=METHODS[method])
                    if field == "coverage":
                        ax.vlines(
                            x, [row["coverage_lower"] for row in values],
                            [row["coverage_upper"] for row in values],
                            color=color, alpha=.5,
                        )
                if field == "coverage":
                    ax.axhline(.9, color="0.5", ls="--", lw=1)
                    ax.set_ylim(0, 1.02)
                else:
                    ax.axhline(0, color="0.5", lw=1)
                if i == 0:
                    ax.set_title(label)
                if j == 0:
                    ax.set_ylabel(kind.replace("_", " "))
                ax.set_xticks(range(8), PARAMETER_NAMES, rotation=45)
                ax.grid(axis="y", alpha=.2)
        axes[0, -1].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(output, dpi=180)
        plt.close(fig)
        return

    fig, axes = plt.subplots(
        2, len(sizes), figsize=(3.7 * len(sizes), 6),
        sharex=True, sharey=True, squeeze=False,
    )
    for i, kind in enumerate(("center", "log_width")):
        for j, n in enumerate(sizes):
            ax = axes[i, j]
            for method in methods:
                color = COLORS[method]
                values = [row for row in rows
                          if row["coordinate"] == kind and row["n"] == n
                          and row["method"] == method]
                values.sort(key=lambda row: PARAMETER_NAMES.index(row["parameter"]))
                ax.plot(range(8), [row["mean_contraction"] for row in values],
                        "o-", color=color, label=METHODS[method])
            ax.axhline(0, color="0.5", lw=1)
            ax.set_title(f"n = {n}")
            ax.grid(axis="y", alpha=.2)
            if j == 0:
                ax.set_ylabel(f"{kind.replace('_', ' ')}\nMean contraction")
            if i == 1:
                ax.set_xticks(range(8), PARAMETER_NAMES, rotation=45)
    axes[0, -1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, help="analyze one cohort size")
    parser.add_argument("--max-n", type=int, help="analyze cohort sizes up to this value")
    parser.add_argument("--truth", choices=("reference", "perturbed"),
                        default="reference")
    parser.add_argument("--center", choices=tuple(METHODS), action="append")
    args = parser.parse_args()

    reports = load_reports()
    design = load_design()
    centers = args.center or list(METHODS)
    reports = [report for report in reports
               if report["fit"]["truth"] == args.truth
               and report["fit"]["center"] in centers
               and (args.n is None or report["fit"]["n"] == args.n)]
    if args.max_n is not None:
        reports = [report for report in reports
                   if report["fit"]["n"] <= args.max_n]
    expected = len(centers) * sum(
        group["replicates"] for group in design["synthetic_study"]["groups"]
        if group["truth"] == args.truth
        and (args.n is None or group["n"] == args.n)
        and (args.max_n is None or group["n"] <= args.max_n)
    )
    tag = "" if args.truth == "reference" else f"_{args.truth}"
    if args.n is not None:
        tag += f"_n{args.n}"
    if args.max_n is not None:
        tag += f"_through_n{args.max_n}"
    if len(centers) == 1:
        tag += f"_{centers[0]}"
    if len(reports) != expected:
        raise SystemExit(f"found {len(reports)} of {expected} summaries")

    recovery_rows = recovery(reports)
    parameter_rows = parameter_summary(reports)
    write_csv(ARTIFACT_DIR / f"recovery_metrics{tag}.csv", recovery_rows)
    write_csv(ARTIFACT_DIR / f"parameter_metrics{tag}.csv", parameter_rows)
    write_csv(ARTIFACT_DIR / f"diagnostics{tag}.csv", diagnostics(reports))
    OUTPUT.mkdir(exist_ok=True)
    plot_recovery(recovery_rows, OUTPUT / f"small_model_recovery{tag}.png")
    name = "parameter_recovery" if args.n is not None else "parameter_contraction"
    plot_parameters(parameter_rows, OUTPUT / f"small_model_{name}{tag}.png")
    print(f"analyzed {len(reports)} fits")


if __name__ == "__main__":
    main()
