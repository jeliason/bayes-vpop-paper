"""Validate and summarize the locked calibration-target table."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TABLE = ROOT / "data/calibration_targets.csv"
DEFAULT_CONFIG = ROOT / "config/evaluation.json"

STATISTIC_TYPES = {
    "mean", "mean_log", "sd", "sd_log", "se", "median", "quantile", "iqr"
}
TRANSFORMS = {"identity", "log", "logit", "asinh"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def validate_rows(rows: list[dict[str, str]]) -> dict:
    if not rows:
        raise ValueError("calibration table is empty")

    errors = []
    statistic_rows = set()
    target_signatures: dict[str, tuple[str, str]] = {}
    cohorts: dict[str, tuple[str, int]] = {}

    for line, row in enumerate(rows, start=2):
        prefix = f"line {line}"
        target_id = row.get("target_id", "").strip()
        cohort_id = row.get("cohort_id", "").strip()
        scenario = row.get("scenario", "").strip()
        statistic = row.get("type", "").strip()
        transform = row.get("transform", "").strip()

        if not target_id:
            errors.append(f"{prefix}: missing target_id")

        if not cohort_id:
            errors.append(f"{prefix}: missing cohort_id")
        if not scenario:
            errors.append(f"{prefix}: missing scenario")
        if statistic not in STATISTIC_TYPES:
            errors.append(f"{prefix}: unknown statistic type {statistic!r}")
        if transform not in TRANSFORMS:
            errors.append(f"{prefix}: unknown transform {transform!r}")

        try:
            n = int(row.get("n", ""))
            if n < 2:
                raise ValueError
        except ValueError:
            errors.append(f"{prefix}: n must be an integer of at least 2")
            n = -1

        if cohort_id:
            signature = (scenario, n)
            previous = cohorts.setdefault(cohort_id, signature)
            if previous != signature:
                errors.append(
                    f"{prefix}: cohort {cohort_id!r} changes scenario or n "
                    f"from {previous} to {signature}"
                )

        try:
            observable = int(row.get("observable", ""))
            if observable < 0:
                raise ValueError
        except ValueError:
            errors.append(f"{prefix}: observable must be a nonnegative integer")

        q_text = row.get("q", "").strip()
        if statistic == "quantile":
            try:
                q = float(q_text)
                if not 0.0 < q < 1.0:
                    raise ValueError
            except ValueError:
                errors.append(f"{prefix}: quantile requires q strictly between 0 and 1")
        elif q_text:
            errors.append(f"{prefix}: q is only permitted for quantile rows")

        row_key = (cohort_id, target_id, statistic, q_text)
        if row_key in statistic_rows:
            errors.append(f"{prefix}: duplicate statistic row {row_key!r}")
        statistic_rows.add(row_key)

        if target_id:
            signature = (row.get("observable", "").strip(), scenario)
            previous = target_signatures.setdefault(target_id, signature)
            if previous != signature:
                errors.append(
                    f"{prefix}: target {target_id!r} changes observable or "
                    f"scenario from {previous} to {signature}"
                )

        try:
            value = float(row.get("value", ""))
            if transform == "log" and value <= 0.0:
                errors.append(f"{prefix}: log-transformed value must be positive")
            if transform == "logit" and not 0.0 < value < 1.0:
                errors.append(f"{prefix}: logit-transformed value must lie in (0, 1)")
            if statistic in {"sd", "sd_log", "se", "iqr"} and value < 0.0:
                errors.append(f"{prefix}: spread statistic cannot be negative")
        except ValueError:
            errors.append(f"{prefix}: value must be numeric")

    if errors:
        raise ValueError("invalid calibration table:\n  " + "\n  ".join(errors))

    return {
        "statistics": len(rows),
        "cohorts": len(cohorts),
        "scenarios": dict(sorted(Counter(r["scenario"] for r in rows).items())),
        "statistic_types": dict(sorted(Counter(r["type"] for r in rows).items())),
        "transforms": dict(sorted(Counter(r["transform"] for r in rows).items())),
        "cohort_sizes": {key: value[1] for key, value in sorted(cohorts.items())},
    }


def validate_table(path: Path = DEFAULT_TABLE, config_path: Path | None = DEFAULT_CONFIG) -> dict:
    summary = validate_rows(read_rows(path))
    summary["path"] = str(path.resolve())
    summary["sha256"] = sha256(path)

    if config_path is not None:
        config = json.loads(config_path.read_text())
        expected = config["calibration"]
        for key, summary_key in (("expected_cohorts", "cohorts"),
                                 ("expected_statistics", "statistics")):
            if summary[summary_key] != expected[key]:
                raise ValueError(
                    f"{summary_key}: expected {expected[key]}, found {summary[summary_key]}"
                )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    summary = validate_table(args.table, args.config)
    rendered = json.dumps(summary, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
