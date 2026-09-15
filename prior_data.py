"""Prior arrays used by model.py."""

from pathlib import Path

import numpy as np
import jax.numpy as jnp


with np.load(Path(__file__).parent / "artifacts/prior.npz") as prior:
    param_names = prior["names"].tolist()
    param_scales = ["logit" if x else "log" for x in prior["logit"]]
    mu0 = prior["mu_0"]
    log_omega0 = np.log(prior["omega_0"])
    L_mu = prior["L_sigma_1"]
    L_R = prior["L_R"]

held_parameter_names = ("initial_tumour_diameter",)
held_parameter_indices = np.asarray(
    [param_names.index(name) for name in held_parameter_names], dtype=int
)

# Uncertainty about the elicited between-patient widths, not the widths themselves.
tau_width_global = 0.30
tau_width_relative = 0.30

P = len(mu0)
Sigma0 = L_mu @ L_mu.T
R = L_R @ L_R.T
center = np.eye(P) - np.ones((P, P)) / P
Sigma_w0 = (tau_width_global**2 * np.ones((P, P))
            + tau_width_relative**2 * center)
L_w = np.linalg.cholesky(Sigma_w0)


def population_parameters(z_mu, z_w):
    """Map standardized coordinates to population parameters, holding assertions."""
    mu = jnp.asarray(mu0) + jnp.asarray(z_mu) @ jnp.asarray(L_mu).T
    log_omega = jnp.asarray(log_omega0) + jnp.asarray(z_w) @ jnp.asarray(L_w).T
    held = jnp.asarray(held_parameter_indices)
    mu = mu.at[..., held].set(jnp.asarray(mu0)[held])
    log_omega = log_omega.at[..., held].set(jnp.asarray(log_omega0)[held])
    return mu, log_omega
