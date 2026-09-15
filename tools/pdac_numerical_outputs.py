"""Numerical PDAC outputs, copied verbatim from existing plotting/diagnostic helpers."""

import numpy as np
from itertools import combinations

from tools import pdac_numpy as post

EPS = post.patient_residuals()

UNIFORMS = (np.arange(post.N_PATIENTS) + 0.5) / post.N_PATIENTS

CHAINS = 4

QUANTILES = (0.1, 0.5, 0.9)

BASELINE = (
    ("CD8/Treg balance", 8),
    ("Terminally exhausted CD8", 6),
    ("Progenitor-exhausted CD8", 7),
    ("M1/M2 ratio", 14),
    ("APC maturation ratio", 1),
    ("Collagen fraction", 12),
    ("iCAF fraction of CAFs", 13),
    ("Diameter growth (cm/year)", 24),
)

def population_summaries(z_mu, z_w):
    candidates, indices = post.outputs_from_z(z_mu, z_w, EPS, UNIFORMS)
    y = candidates[indices]
    baseline = np.stack([y[:, index] for _, index in BASELINE], axis=1)

    cd8_g, exh_g, treg_g = y[:, 26], y[:, 27], y[:, 30]
    cd8_n, exh_n, treg_n = y[:, 32], y[:, 33], y[:, 37]
    delta_n = np.log2((cd8_n / treg_n) / (cd8_g / treg_g))
    treatment = np.stack(
        [cd8_g, cd8_n, treg_g, treg_n, exh_g, exh_n, delta_n], axis=1
    )
    return (
        np.quantile(baseline, QUANTILES, axis=0),
        np.quantile(treatment, QUANTILES, axis=0),
    )

TREATMENT = (
    "GVAX tumor CD8 fraction",
    "GVAX + nivolumab tumor CD8 fraction",
    "GVAX tumor Treg fraction",
    "GVAX + nivolumab tumor Treg fraction",
    "GVAX exhausted CD8 fraction",
    "GVAX + nivolumab exhausted CD8 fraction",
    "Nivolumab effect on CD8/Treg balance",
)

def labels():
    baseline = [f"{name} {q}" for q in ("q10", "median", "q90") for name, _ in BASELINE]
    treatment = [f"{name} {q}" for q in ("q10", "median", "q90") for name in TREATMENT]
    return baseline + treatment

def minimum_pairwise_overlap(values):
    low, high = np.quantile(values, (0.05, 0.95), axis=1)
    overlap = []
    for a, b in combinations(range(CHAINS), 2):
        shared = np.maximum(0, np.minimum(high[a], high[b])
                            - np.maximum(low[a], low[b]))
        overlap.append(shared / np.minimum(high[a] - low[a], high[b] - low[b]))
    return np.min(overlap, axis=0)
