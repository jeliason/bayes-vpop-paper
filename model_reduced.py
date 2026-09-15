from bayes_vpop.cohorts import (weighted_resample_indices, sorted_quantile, presort_population, apply_statistics, transform_statistics, bootstrap_moments, joint_log_likelihood)
from bayes_vpop import make_model as population_model
import jax.numpy as jnp
import jax.random as jrandom
from jax.nn import sigmoid
import numpy as np
import os
import json
from tools.provenance import model_sources
from pathlib import Path
from jax.scipy.linalg import block_diag

import numpyro
import numpyro.distributions as dist
from numpyro.infer import AIES, ESS, MCMC

from calibration_data import load_calibration_data
from eligibility import eligibility_probability
from emulator import emulator
from fit_initialization import file_sha256, load_fit_positions, sampling_seed
from prior_data import (
    R,
    param_scales,
    held_parameter_indices,
    population_parameters,
)

CHAIN = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
INIT_FIT = os.environ.get("VPOP_INIT_FIT", "")
SEED = sampling_seed(os.environ.get("VPOP_SEED"), CHAIN, from_fit=bool(INIT_FIT))
rng_key = jrandom.PRNGKey(SEED)
ARTIFACTS = Path(__file__).parent / "artifacts"
FIT_TAG = os.environ.get("VPOP_FIT_TAG", "reduced")
NUM_WARMUP = int(os.environ.get("VPOP_NUM_WARMUP", 500))
NUM_SAMPLES = int(os.environ.get("VPOP_NUM_SAMPLES", 250))
INIT_SCALE = float(os.environ.get("VPOP_INIT_SCALE", 0.5))
AIES_MOVE = os.environ.get("VPOP_AIES_MOVE", "stretch")
SAMPLER = os.environ.get("VPOP_SAMPLER", "aies")
SAVE_FULL = os.environ.get("VPOP_SAVE_FULL", "1") == "1"
POSTERIOR_PATH = ARTIFACTS / f"posterior_{FIT_TAG}_chain{CHAIN}.npz"
BASIS_PATH = ARTIFACTS / "reduction_basis.npz"
COV_JITTER = 1e-6
METRIC_PATH = ARTIFACTS / "reduction_metric.npz"

with np.load(BASIS_PATH) as basis:
    B_mu = jnp.asarray(basis["B_mu"])
    B_w = jnp.asarray(basis["B_w"])
    J = jnp.asarray(basis["J"])
    if not np.array_equal(basis.get("held_parameter_indices"),
                          held_parameter_indices):
        raise ValueError("rebuild the reduction basis with held parameters")
K_mu, K_w = B_mu.shape[1], B_w.shape[1]

P = B_mu.shape[0]
J_mu, J_w = J[:, :P], J[:, P:]

P_mu = jnp.eye(P) - B_mu @ B_mu.T
P_w = jnp.eye(P) - B_w @ B_w.T

V_omit = J_mu @ P_mu @ J_mu.T + J_w @ P_w @ J_w.T
V_omit = 0.5 * (V_omit + V_omit.T)
V_omit += COV_JITTER * jnp.eye(V_omit.shape[0])

if not INIT_FIT:
    with np.load(METRIC_PATH) as metric:
        initial_covariance = jnp.asarray(metric["inverse_mass_matrix"])
        c_map = jnp.asarray(metric["c_map"])
    if initial_covariance.shape != (K_mu + K_w, K_mu + K_w):
        raise ValueError("reduction basis and metric dimensions do not match")

N = 2000
NUM_WALKERS = int(os.environ.get("VPOP_NUM_WALKERS", 2 * (K_mu + K_w)))
if NUM_WALKERS < 2 * (K_mu + K_w) or NUM_WALKERS % 2:
    raise ValueError(
        "ensemble samplers need an even number of walkers at least twice the dimension"
    )

# Frozen standard-normal patients; their parameter values change with mu and omega.
z_patients = jrandom.normal(jrandom.PRNGKey(10), (N, P))
eps = z_patients @ jnp.linalg.cholesky(jnp.asarray(R)).T


# One dictionary per cohort. Each ``statistics`` entry contains the observable
# column, statistic type, optional quantile, and transform used below.
data = load_calibration_data()
NUM_BOOTSTRAPS = 1000
ORDER_STATS = {"median", "quantile", "iqr"}
num_cohorts = len(data)
key = jrandom.PRNGKey(11)
keys = jrandom.split(key, num_cohorts)
resample_uniforms = [jrandom.uniform(
    keys[i],
    shape=(NUM_BOOTSTRAPS, data[i]['n']),
) for i in range(num_cohorts)]


def candidate_patients(z_mu, z_w):
    """Generate the unselected candidate population."""
    mu, log_omega = population_parameters(z_mu, z_w)
    omega = jnp.exp(log_omega)
    return mu + omega * eps


def diagnosed_patients(z_mu, z_w, uniforms):
    """Sample patients in proportion to predicted diagnosis eligibility."""
    patients = candidate_patients(z_mu, z_w)
    weights = eligibility_probability(patients)
    return patients[weighted_resample_indices(weights, uniforms)]


def synthetic_moments(z_mu, z_w, data, resample_uniforms):
    vartheta = candidate_patients(z_mu, z_w)
    y = emulator(vartheta)
    weights = eligibility_probability(vartheta)
    indices = [
        weighted_resample_indices(weights, uniforms)
        for uniforms in resample_uniforms
    ]
    return bootstrap_moments(data, y, indices)


def model(data, resample_uniforms):
    def likelihood(z_mu, z_w):
        return joint_log_likelihood(data, synthetic_moments(z_mu, z_w, data, resample_uniforms), V_omit)
    population_model(likelihood, P, {"B_mu": B_mu, "B_w": B_w, "K_mu": K_mu, "K_w": K_w}, record_full=False)()


def main():
    if POSTERIOR_PATH.exists():
        raise FileExistsError(f"Output already exists; choose a new VPOP_FIT_TAG: {POSTERIOR_PATH}")
    moves = {
        "stretch": AIES.StretchMove(),
        "de": AIES.DEMove(),
    }
    if SAMPLER == "aies":
        if AIES_MOVE not in moves:
            raise ValueError(f"unknown AIES move: {AIES_MOVE}")
        kernel = AIES(
            model, randomize_split=True, moves={moves[AIES_MOVE]: 1.0}
        )
        move = AIES_MOVE
    elif SAMPLER == "ess":
        kernel, move = ESS(model, randomize_split=True), "differential"
    else:
        raise ValueError(f"unknown sampler: {SAMPLER}")
    print(
        f"fit={FIT_TAG} sampler={SAMPLER} move={move} walkers={NUM_WALKERS} "
        f"warmup={NUM_WARMUP} "
        f"samples={NUM_SAMPLES} patients={N} bootstraps={NUM_BOOTSTRAPS} "
        f"save_full={SAVE_FULL} seed={SEED} init_fit={INIT_FIT or 'reference_MAP'} "
        f"output={POSTERIOR_PATH}",
        flush=True,
    )

    init_key, sample_key = jrandom.split(rng_key)
    if INIT_FIT:
        initial_values, initialization = load_fit_positions(
            INIT_FIT.format(chain=CHAIN), walkers=NUM_WALKERS,
            centers=K_mu, widths=K_w, basis_path=BASIS_PATH, seed=SEED, chain=CHAIN,
        )
        initial_values = {k: jnp.asarray(v) for k, v in initial_values.items()}
    else:
        # The old Laplace covariance only spreads walkers; AIES uses no metric.
        eigenvalues, vectors = jnp.linalg.eigh(
            0.5 * (initial_covariance + initial_covariance.T)
        )
        factor = vectors * jnp.sqrt(jnp.maximum(eigenvalues, 1e-8))
        initial = c_map + INIT_SCALE * (
            jrandom.normal(init_key, (NUM_WALKERS, K_mu + K_w)) @ factor.T
        )
        initial_values = {"c_mu": initial[:, :K_mu], "c_w": initial[:, K_mu:]}
        initialization = {"initialization": "reference_MAP"}

    mcmc = MCMC(
        kernel,
        num_warmup=NUM_WARMUP,
        num_samples=NUM_SAMPLES,
        num_chains=NUM_WALKERS,
        chain_method="vectorized",
        progress_bar=True,
    )
    mcmc.run(
        sample_key,
        data=data,
        resample_uniforms=resample_uniforms,
        init_params=initial_values,
    )
    grouped = mcmc.get_samples(group_by_chain=True)
    arrays = {
        "walker_c_mu": grouped["c_mu"],
        "walker_c_w": grouped["c_w"],
        "diagnostic_mean_accept_prob": getattr(
            mcmc.last_state.inner_state, "mean_accept_prob", np.nan
        ),
        "num_walkers": NUM_WALKERS,
        "samples_per_walker": NUM_SAMPLES,
        "sampling_seed": SEED,
        "ensemble_index": CHAIN,
        "warmup_iterations": NUM_WARMUP,
        "basis_sha256": file_sha256(BASIS_PATH),
        "model_sources": json.dumps(model_sources(), sort_keys=True),
        **initialization,
    }
    if SAVE_FULL:
        samples = mcmc.get_samples()
        z_mu = samples["c_mu"] @ B_mu.T
        z_w = samples["c_w"] @ B_w.T
        mu, log_omega = population_parameters(z_mu, z_w)
        omega = jnp.exp(log_omega)
        logit = jnp.asarray(np.asarray(param_scales) == "logit")
        arrays.update(
            **samples,
            z_mu=z_mu,
            z_w=z_w,
            mu=mu,
            log_omega=log_omega,
            omega=omega,
            theta_median=jnp.where(logit, sigmoid(mu), jnp.exp(mu)),
        )
    with POSTERIOR_PATH.open("xb") as output:
        np.savez(output, **{k: np.asarray(v) for k, v in arrays.items()})
    print("saved", POSTERIOR_PATH)


if __name__ == "__main__":
	main()
