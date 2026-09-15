"""Reconstruct a reduced benchmark fit without rerunning its MCMC.

Always writes a separate archive; the retained-only fit remains untouched.
Legacy fits require explicit emulator selection and projection parity checks.
"""

import argparse
import hashlib
import json
from pathlib import Path

import jax
import numpy as np
from scipy.linalg import block_diag

from small_benchmark import ARTIFACT_DIR, DEFAULT_CONFIG, load_design
from small_emulator import load
from small_inference import (frozen_randomness, load_corpus, make_reduction,
                             population_moments, prepare_corpus)
from bayes_vpop.reconstruction import complement, reconstruct_draw
from tools.provenance import model_sources


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("--emulator", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260910)
    parser.add_argument("--legacy-emulator-sha256",
                        help="Explicit historical emulator hash for unmanifested fits")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; choose a new path")
    with np.load(args.fit, allow_pickle=False) as fit:
        arrays = {key: fit[key] for key in fit.files}
    expected_hash = str(arrays.get("emulator_sha256", args.legacy_emulator_sha256))
    if expected_hash != digest(args.emulator):
        parser.error("Emulator hash missing or does not match the fitted emulator")
    if "reconstruction_seed" in arrays or float(arrays["reduced_fraction"]) <= 0:
        parser.error("Input must be an unreconstructed reduced fit")
    design = load_design()
    corpus_path = ARTIFACT_DIR / "benchmark.json"
    corpus = load_corpus(corpus_path, int(arrays["corpus_index"]))
    cohorts = prepare_corpus(corpus)
    offset = int(arrays["seed_offset"])
    noise, indices = frozen_randomness(
        cohorts, int(arrays["patients"]), int(arrays["bootstraps"]),
        int(arrays.get("patient_seed", design["fitting"]["patient_seed"] + offset)),
        int(arrays.get("bootstrap_seed", design["fitting"]["bootstrap_seed"] + offset)),
    )
    emulator = load(args.emulator)
    keys = ("B_mu", "B_w", "J", "V_omit")
    if all(f"reduction_{key}" in arrays for key in keys):
        reduction = {key: arrays[f"reduction_{key}"] for key in keys}
    else:
        reduction = make_reduction(emulator, cohorts, indices, noise,
                                   float(arrays["reduced_fraction"]))
    # SVD signs/rotations can differ across linear algebra backends. Recover
    # the historical orientation from c and z, then require projector parity.
    for key, c, z in (("B_mu", "c_mu", "z_mu"), ("B_w", "c_w", "z_w")):
        historical = np.linalg.lstsq(arrays[c], arrays[z], rcond=None)[0].T
        rebuilt = np.asarray(reduction[key])
        np.testing.assert_allclose(historical @ historical.T, rebuilt @ rebuilt.T,
                                   rtol=2e-4, atol=2e-5)
        np.testing.assert_allclose(arrays[c] @ historical.T, arrays[z],
                                   rtol=2e-5, atol=2e-5)
        np.testing.assert_allclose(historical.T @ historical,
                                   np.eye(historical.shape[1]), atol=2e-5)
        reduction[key] = historical
    basis = complement(reduction["B_mu"], reduction["B_w"])
    moments = jax.jit(population_moments(emulator, cohorts, indices, noise))
    observed = np.concatenate([c["observed"] for c in cohorts])
    retained = np.concatenate([arrays["z_mu"], arrays["z_w"]], axis=1)
    rng = np.random.default_rng(args.seed)
    reconstructed = []
    for i, q in enumerate(retained):
        blocks = moments(q)
        m = np.concatenate([m for m, _ in blocks])
        v = block_diag(*[v for _, v in blocks])
        reconstructed.append(reconstruct_draw(
            q, observed, m, v, reduction["J"], basis,
            rng.normal(size=basis.shape[1]), reduction["V_omit"],
        ))
        if (i + 1) % 100 == 0:
            print(f"Reconstructed {i + 1}/{len(retained)}", flush=True)
    reconstructed = np.asarray(reconstructed)
    arrays["retained_z_mu"], arrays["retained_z_w"] = arrays["z_mu"], arrays["z_w"]
    arrays["z_mu"], arrays["z_w"] = reconstructed[:, :8], reconstructed[:, 8:]
    arrays.update({f"reduction_{key}": np.asarray(reduction[key]) for key in keys})
    arrays.update(reconstruction_seed=args.seed, emulator_sha256=expected_hash)
    provenance = {
        "model_sources": model_sources(),
        "method": "conditional_local_gaussian", "seed": args.seed,
        "legacy_fit": "emulator_sha256" not in arrays or args.legacy_emulator_sha256 is not None,
        "sources": {str(p): digest(p) for p in (
            args.fit, args.emulator, corpus_path, DEFAULT_CONFIG,
            Path(__file__), Path("small_inference.py"))},
        "draws": len(retained), "omitted_dimensions": basis.shape[1],
        "jax_version": jax.__version__, "numpy_version": np.__version__,
    }
    arrays["reconstruction_provenance"] = json.dumps(provenance, sort_keys=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)
    args.output.with_suffix(".provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n")
    print("saved", args.output)


if __name__ == "__main__":
    main()
