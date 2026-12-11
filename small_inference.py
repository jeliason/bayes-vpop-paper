"""Synthetic likelihood for the Kirschner--Panetta benchmark."""

from __future__ import annotations

import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
import numpyro
import numpyro.distributions as dist
from jax.scipy.linalg import block_diag

from bayes_vpop.likelihood import (quantile, sample_statistics, population_statistics,
                                   log_likelihood, joint_log_likelihood)
from bayes_vpop.reduction import rank_for_fraction, make_reduction as reduce_moments
from bayes_vpop import make_model as population_model

from small_benchmark import OUTPUT_LABELS
from small_emulator import predict
from small_model import PARAMETER_NAMES, REFERENCE_PARAMETERS


ORDER_STATISTICS = {"median", "quantile", "iqr"}
POPULATION_PRIORS = {
    "baseline": (0.0, 1.0),
    "broader-centers": (0.0, 0.50 / 0.40),
    "lower-widths": (math.log(0.25 / 0.30) / 0.35, 1.0),
}


def load_corpus(path, index):
    return json.loads(Path(path).read_text())["corpora"][index]


def prepare_corpus(corpus):
    columns = {label: i for i, label in enumerate(OUTPUT_LABELS)}
    prepared = []
    for cohort in corpus["cohorts"]:
        statistics = []
        for item in cohort["statistics"]:
            statistics.append({
                "column": columns[(cohort["scenario"], cohort["day"], item["state"])],
                "kind": item["statistic"],
                "q": item.get("q"),
            })
        prepared.append({
            "n": cohort["n"],
            "statistics": statistics,
            "observed": jnp.asarray([x["value"] for x in cohort["statistics"]]),
        })
    return prepared


def population_moments(emulator, cohorts, resample_indices, patient_noise):
    """The finite-cohort mean and regularized covariance used by reduced fits."""
    reference = jnp.log(jnp.asarray([
        REFERENCE_PARAMETERS[name] for name in PARAMETER_NAMES
    ]))

    def moments(q):
        mu = reference + .4 * q[:8]
        width = jnp.exp(jnp.log(.30) + .35 * q[8:])
        y = predict(emulator, mu + width * patient_noise)
        blocks = []
        for cohort, index in zip(cohorts, resample_indices):
            simulated = sample_statistics(y, index, cohort["statistics"])
            covariance = jnp.atleast_2d(jnp.cov(simulated, rowvar=False))
            scale = jnp.maximum(jnp.mean(jnp.diag(covariance)), 1.0)
            blocks.append((
                jnp.mean(simulated, axis=0),
                covariance + 1e-6 * scale * jnp.eye(covariance.shape[0]),
            ))
        return blocks

    return moments


def frozen_randomness(cohorts, patients, bootstraps, patient_seed, bootstrap_seed):
    noise = jrandom.normal(jrandom.PRNGKey(patient_seed), (patients, 8))
    keys = jrandom.split(jrandom.PRNGKey(bootstrap_seed), len(cohorts))
    indices = [
        jrandom.randint(key, (bootstraps, cohort["n"]), 0, patients)
        for key, cohort in zip(keys, cohorts)
    ]
    return noise, indices

def make_reduction(emulator, cohorts, resample_indices, patient_noise, fraction):
    return reduce_moments(
        population_moments(emulator, cohorts, resample_indices, patient_noise),
        len(PARAMETER_NAMES), fraction,
    )


def make_model(emulator, cohorts, resample_indices, patient_noise, center, reduction=None,
               *, prior="baseline"):
    reference = jnp.log(jnp.asarray([REFERENCE_PARAMETERS[name] for name in PARAMETER_NAMES]))

    def likelihood(z_mu, z_w):
        mu = reference + .4 * z_mu
        width = jnp.exp(jnp.log(.30) + .35 * z_w)
        y = predict(emulator, mu + width * patient_noise)
        return (log_likelihood(y, cohorts, resample_indices, center)
                if reduction is None else joint_log_likelihood(
                    y, cohorts, resample_indices, reduction["V_omit"]))

    if prior == "baseline":
        return population_model(likelihood, len(PARAMETER_NAMES), reduction)
    if reduction is not None:
        raise ValueError("Alternative priors require full-dimensional inference")
    width_location, center_scale = POPULATION_PRIORS[prior]

    def model():
        # Keep z_mu and z_w on the original analysis scale for posterior scoring.
        shape = (len(PARAMETER_NAMES),)
        z_mu = numpyro.sample("z_mu", dist.Normal(0, center_scale).expand(shape).to_event(1))
        z_w = numpyro.sample("z_w", dist.Normal(width_location, 1).expand(shape).to_event(1))
        numpyro.factor("likelihood", likelihood(z_mu, z_w))

    return model
