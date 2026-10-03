"""Compare small-model computational checks with the primary fit."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from tools.plot_style import apply_style, save_figure, SLATE, OCHRE, PLUM, RUST, PALE, CONTRACTION

apply_style()
import numpy as np

from small_benchmark import ARTIFACT_DIR, FIT_DIR


PRIMARY = FIT_DIR / "finite_030_summary.json"
VARIANTS = {
    "reduced_99": FIT_DIR / "computational/finite_030_reduced99_reconstructed_summary.json",
    "mc_2x_independent": FIT_DIR / "computational/finite_030_mc2x_summary.json",
}
AIES = FIT_DIR / "computational/finite_030_aies_summary.json"
OUTPUT = Path(__file__).resolve().parents[1] / "output"
LABELS = {
    "untreated_tumor_day20_median": "Untreated median",
    "untreated_tumor_day20_iqr": "Untreated IQR",
    "adoptive_il2_tumor_day20_q90": "Combination q90",
    "adoptive_il2_incremental_response_day20": "Incremental benefit",
}


def plot_functionals(reports, path):
    primary = reports["Primary"]
    methods = (
        ("Primary", "C0", "o"),
        ("99% reduced basis", "C1", "s"),
        ("Doubled independent MC", "C2", "^"),
        ("AIES", "C3", "D"),
    )
    y = np.arange(len(LABELS))
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for offset, (method, color, marker) in zip(np.linspace(-.3, .3, 4), methods):
        means, lower, upper = [], [], []
        for functional in LABELS:
            baseline = primary["functionals"][functional]
            result = reports[method]["functionals"][functional]
            scale = np.std(baseline["draws"], ddof=1)
            means.append((result["mean"] - baseline["mean"]) / scale)
            lower.append((result["lower"] - baseline["mean"]) / scale)
            upper.append((result["upper"] - baseline["mean"]) / scale)
        means, lower, upper = map(np.asarray, (means, lower, upper))
        ax.errorbar(
            means, y + offset, xerr=(means - lower, upper - means),
            fmt=marker, color=color, capsize=3, label=("Larger MC samples + new random numbers"
                             if method == "Doubled independent MC" else method),
        )
    ax.axvline(0, color="0.5", ls="--", lw=1)
    ax.set_yticks(y, LABELS.values())
    ax.invert_yaxis()
    ax.set_xlabel("Difference from primary posterior mean (primary posterior SD)")
    ax.set_title("Posterior means and credible intervals")
    ax.grid(axis="x", alpha=.2)
    ax.legend(frameon=False, ncol=2, loc="upper center",
              bbox_to_anchor=(.5, -.16))
    fig.tight_layout()
    save_figure(fig, path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    primary = json.loads(PRIMARY.read_text())
    reports = {
        "Primary": primary,
        "99% reduced basis": json.loads(VARIANTS["reduced_99"].read_text()),
        "Doubled independent MC": json.loads(
            VARIANTS["mc_2x_independent"].read_text()
        ),
        "AIES": json.loads(AIES.read_text()),
    }
    rows, diagnostics = [], []
    for name, path in VARIANTS.items():
        variant = json.loads(path.read_text())
        for functional, result in primary["functionals"].items():
            comparison = variant["functionals"][functional]
            scale = np.std(result["draws"], ddof=1)
            rows.append({
                "comparison": name,
                "functional": functional,
                "mean_difference": comparison["mean"] - result["mean"],
                "mean_difference_sd": abs(comparison["mean"] - result["mean"]) / scale,
                "lower_difference_sd": (comparison["lower"] - result["lower"]) / scale,
                "upper_difference_sd": (comparison["upper"] - result["upper"]) / scale,
            })
    for name, path in {"primary": PRIMARY, **VARIANTS}.items():
        report = json.loads(path.read_text())
        fit_path = path.with_name(path.name.replace("_summary.json", ".npz"))
        with np.load(fit_path) as fit:
            diagnostics.append({
                "comparison": name,
                **report["diagnostics"],
                "retained_leapfrog_steps": int(fit["diagnostic_num_steps"].sum()),
                "patients": int(fit["patients"]),
                "bootstraps": int(fit["bootstraps"]),
                "reduced_center_coordinates": int(
                    fit["reduced_center_coordinates"]
                ) if "reduced_center_coordinates" in fit else 8,
                "reduced_width_coordinates": int(
                    fit["reduced_width_coordinates"]
                ) if "reduced_width_coordinates" in fit else 8,
            })

    output = ARTIFACT_DIR / "computational_comparison.csv"
    diagnostic_output = ARTIFACT_DIR / "computational_diagnostics.csv"
    for path, values in ((output, rows), (diagnostic_output, diagnostics)):
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=values[0])
            writer.writeheader()
            writer.writerows(values)
    OUTPUT.mkdir(exist_ok=True)
    plot_functionals(reports, OUTPUT / "small_model_computational_checks.png")
    print("saved", output, "and", diagnostic_output)


if __name__ == "__main__":
    main()
