from bayes_vpop.cohorts import (sorted_quantile, presort_population, apply_statistics, transform_statistics, cohort_log_likelihood, bootstrap_moments as make_simulated_statistics)
from bayes_vpop import make_model as population_model
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
import os
from pathlib import Path

import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from numpyro.infer.initialization import init_to_value

from calibration_data import load_calibration_data
from emulator import emulator
from patient_kernels import N_PATIENTS as N, eps, held_vartheta
from prior_data import (
    held_parameter_indices,
    log_omega0,
    mu0,
    population_parameters,
)

CHAIN = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
rng_key = jrandom.PRNGKey(CHAIN)
ARTIFACTS = Path(__file__).parent / "artifacts"
POSTERIOR_PATH = ARTIFACTS / f"posterior_samples_chain{CHAIN}.npz"
COV_JITTER = 1e-6
METRIC_PATH = ARTIFACTS / "metric.npz"

with np.load(METRIC_PATH) as metric:
	inverse_mass_matrix = jnp.asarray(metric["inverse_mass_matrix"])
	z_map = jnp.asarray(metric["z_map"])

initial_values = {"z_mu": z_map[:len(mu0)], "z_w": z_map[len(mu0):]}

# def model(data):
#     sample parameters from priors
#     calculate model predictions
#     calculate log likelihood
#     add log likelihood

P = len(mu0)


# One dictionary per cohort. Each ``statistics`` entry contains the observable
# column, statistic type, optional quantile, and transform used below.
data = load_calibration_data()
B = 1000
ORDER_STATS = {"median", "quantile", "iqr"}
num_cohorts = len(data)
key = jrandom.PRNGKey(11)
keys = jrandom.split(key, num_cohorts)
resample_idx = [jrandom.randint(
    keys[i],
    shape=(B, data[i]['n']),
    minval=0,
    maxval=N
) for i in range(num_cohorts)]


def population_observables(z_mu, z_w):
	mu, log_omega = population_parameters(z_mu, z_w)
	omega = jnp.exp(log_omega)
	vartheta = mu + omega * eps
	vartheta = vartheta.at[:, held_parameter_indices].set(held_vartheta)
	return emulator(vartheta)


def model(data, resample_idx):
    def likelihood(z_mu, z_w):
        return cohort_log_likelihood(data, make_simulated_statistics(data, population_observables(z_mu, z_w), resample_idx))
    population_model(likelihood, P)()


def main():
	kernel = NUTS(
		model,
		inverse_mass_matrix=inverse_mass_matrix,
		adapt_mass_matrix=False,
		dense_mass=True,
		init_strategy=init_to_value(values=initial_values),
	)
	mcmc = MCMC(kernel, num_warmup=1000, num_samples=2000)
	mcmc.run(rng_key, data=data, resample_idx=resample_idx,
	         extra_fields=("accept_prob", "diverging", "num_steps"))

	arrays = {**mcmc.get_samples(),
	          **{f"diagnostic_{k}": v for k, v in mcmc.get_extra_fields().items()}}
	np.savez(POSTERIOR_PATH, **{k: np.asarray(v) for k, v in arrays.items()})
	print("saved", POSTERIOR_PATH)


if __name__ == "__main__":
	main()
