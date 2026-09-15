"""Load the calibration-target CSV into the structure expected by model.py."""

import csv
import math
from pathlib import Path


DEFAULT_CSV = Path(__file__).parent / "data/calibration_targets.csv"


def transform(value, name):
    if name == "identity":
        return value
    if name == "log":
        return math.log(value)
    if name == "asinh":
        return math.asinh(value)
    value = min(max(value, 1e-6), 1 - 1e-6)
    return math.log(value / (1 - value))


def load_calibration_data(path=DEFAULT_CSV):
    cohorts = {}
    with open(path, newline="") as file:
        for row in csv.DictReader(file):
            cohort = cohorts.setdefault(
                row["cohort_id"],
                {
                    "scenario": row["scenario"],
                    "cohort_id": row["cohort_id"],
                    "n": int(row["n"]),
                    "statistics": [],
                    "observed_stats_transformed": [],
                },
            )
            statistic = {
                "observable": int(row["observable"]),
                "type": row["type"],
                "transform": row["transform"],
            }
            if row["q"]:
                statistic["q"] = float(row["q"])

            cohort["statistics"].append(statistic)
            cohort["observed_stats_transformed"].append(
                transform(float(row["value"]), row["transform"])
            )

    return list(cohorts.values())
