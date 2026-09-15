"""Emit a reproducibility manifest for the evaluation analysis."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess

from .validate_calibration import ROOT, sha256, validate_table
from .pdac_bundle import MANIFEST as PDAC_BUNDLE, verify as verify_pdac_bundle


CONFIG = ROOT / "config/evaluation.json"
REPOSITORIES = {
    "bayes-vpop-paper": ROOT,
    "bayes-vpop": ROOT.parent / "bayes-vpop",
}
ARTIFACTS = {
    "prior": ROOT / "artifacts/prior.npz",
    "emulator": ROOT / "artifacts/emulator.npz",
    "reduction_basis": ROOT / "artifacts/reduction_basis.npz",
    "small_model_benchmark": ROOT / "artifacts/small_model/benchmark.json",
    "small_model_emulator": ROOT / "artifacts/small_model/emulator.npz",
    "small_model_emulator_metrics": ROOT / "artifacts/small_model/emulator_metrics.json",
    "small_model_emulator_summary_metrics": (
        ROOT / "artifacts/small_model/emulator_summary_metrics.json"
    ),
    "weighted_resampling_check": ROOT / "artifacts/weighted_resampling_check.json",
    "sampler_comparison": ROOT / "artifacts/sampler_comparison.json",
}
PACKAGES = ("arviz", "jax", "jaxlib", "matplotlib", "numpy", "numpyro", "pandas", "scipy")


def git(path: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(path), *args], text=True, stderr=subprocess.DEVNULL
    ).strip()


def repository_state(path: Path) -> dict:
    return {
        "path": str(path.resolve()),
        "commit": git(path, "rev-parse", "HEAD"),
        "dirty": bool(git(path, "status", "--porcelain")),
    }


def package_versions() -> dict[str, str | None]:
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def build_manifest(config_path: Path = CONFIG) -> dict:
    config = json.loads(config_path.read_text())
    pdac_bundle = verify_pdac_bundle()
    lockfile = ROOT / "uv.lock"
    artifacts = {
        name: {"path": str(path.resolve()), "sha256": sha256(path)}
        for name, path in ARTIFACTS.items() if path.exists()
    }
    return {
        "pdac_bundle": {"release": pdac_bundle["release"], "manifest_sha256": sha256(PDAC_BUNDLE)},
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "path": str(config_path.resolve()),
            "sha256": sha256(config_path),
            "population": config["population"],
            "diagnosis": config["diagnosis"],
            "small_model": config["small_model"],
            "reporting": config["reporting"],
            "seeds": config["seeds"],
        },
        "repositories": {
            name: repository_state(path) for name, path in REPOSITORIES.items()
        },
        "calibration": validate_table(
            ROOT / config["calibration"]["table"], config_path
        ),
        "artifacts": artifacts,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": package_versions(),
            "lockfile": (
                {"path": str(lockfile.resolve()), "sha256": sha256(lockfile)}
                if lockfile.exists() else None
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    rendered = json.dumps(build_manifest(args.config), indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
