"""Load saved ensemble positions for a new reduced-population fit."""

import hashlib
from pathlib import Path
import warnings

import numpy as np


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sampling_seed(seed, chain, *, from_fit=False):
    """Offset an explicit base seed by ensemble index; preserve legacy defaults."""
    if chain < 0:
        raise ValueError("Ensemble index must be nonnegative")
    if seed is None:
        if from_fit:
            raise ValueError("Set VPOP_SEED explicitly when using VPOP_INIT_FIT")
        return chain
    base = int(seed)
    if base < 0 or base + chain > np.iinfo(np.uint32).max:
        raise ValueError("VPOP_SEED plus ensemble index must fit in uint32")
    return base + chain


def load_fit_positions(path, *, walkers, centers, widths, basis_path, seed, chain):
    """Take all walkers at the last saved iteration, without restoring MCMC state.

    Legacy archives have no basis fingerprint. Their dimensions are checked,
    but the caller must retain the original reduction basis.
    """
    path = Path(path).resolve()
    basis_hash = file_sha256(basis_path)
    with np.load(path, allow_pickle=False) as fit:
        positions = {}
        iterations = []
        for name, dimension in (("c_mu", centers), ("c_w", widths)):
            key = "walker_" + name
            if key not in fit:
                raise ValueError(f"Missing {key} in initialization archive")
            values = fit[key]
            if (values.ndim != 3 or values.shape[0] != walkers
                    or values.shape[2] != dimension or values.shape[1] == 0):
                raise ValueError(f"{key} must have shape ({walkers}, iterations, {dimension})")
            positions[name] = values[:, -1, :].copy()
            if not np.isfinite(positions[name]).all():
                raise ValueError(f"Nonfinite final walker positions in {key}")
            iterations.append(values.shape[1])
        if iterations[0] != iterations[1]:
            raise ValueError("Center and width arrays have different iteration counts")
        if "ensemble_index" in fit and int(fit["ensemble_index"]) != chain:
            raise ValueError("Initialization archive belongs to a different ensemble")
        previous_seed = int(fit["sampling_seed"]) if "sampling_seed" in fit else chain
        if seed == previous_seed:
            raise ValueError("Choose a fresh VPOP_SEED; this repeats the source sampling seed")
        verified = "basis_sha256" in fit
        if verified and str(fit["basis_sha256"].item()) != basis_hash:
            raise ValueError("Initialization archive uses a different reduction basis")
        if not verified:
            warnings.warn("Legacy initialization archive has no basis fingerprint; "
                          "only dimensions can be verified. Use its original basis.",
                          UserWarning, stacklevel=2)
    return positions, {
        "initialization": "saved_positions",
        "initial_fit_path": str(path),
        "initial_fit_sha256": file_sha256(path),
        "initial_saved_iteration": iterations[0] - 1,
        "initial_basis_verified": verified,
    }
