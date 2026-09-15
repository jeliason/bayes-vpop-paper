"""Generate the locked Kirschner--Panetta synthetic benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from small_benchmark import (
    ARTIFACT_DIR,
    DEFAULT_CONFIG,
    generate_corpus,
    load_design,
    population_functionals,
)


DEFAULT_OUTPUT = ARTIFACT_DIR / "benchmark.json"


def generate(config):
    design = load_design(config)
    study = design["synthetic_study"]
    corpora = []
    for group in study["groups"]:
        for replicate in range(group["replicates"]):
            corpora.append(generate_corpus(
                design, group["truth"], group["n"], replicate,
                study["corpus_seed"],
            ))
        print(group["truth"], f"n={group['n']}", group["replicates"], flush=True)

    truths = {
        truth: population_functionals(
            design, truth, study["truth_patients"], study["truth_seed"] + i
        )
        for i, truth in enumerate(("reference", "perturbed"))
    }
    return {
        "schema_version": 1,
        "config_sha256": hashlib.sha256(Path(config).read_bytes()).hexdigest(),
        "truth_patients": study["truth_patients"],
        "truth_functionals": truths,
        "corpora": corpora,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    payload = generate(args.config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print("saved", args.output, len(payload["corpora"]), "corpora")


if __name__ == "__main__":
    main()
