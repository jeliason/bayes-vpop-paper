"""Build the reduced basis, MAP, and Laplace metric once."""

from pathlib import Path

import jax
import jax.numpy as jnp
from jax.scipy.linalg import block_diag
import numpy as np
import numpyro.distributions as dist
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
BASIS_PATH = ROOT / "artifacts/reduction_basis.npz"
METRIC_PATH = ROOT / "artifacts/reduction_metric.npz"
FULL_METRIC_PATH = ROOT / "artifacts/metric.npz"
SPECTRUM_FRACTION = 0.99
MAX_ITER = 500

if not FULL_METRIC_PATH.exists():
    from prior_data import mu0
    size = 2 * len(mu0)
    np.savez(FULL_METRIC_PATH, z_map=np.zeros(size),
             inverse_mass_matrix=np.eye(size))

import model as m


def moments_q(q):
    z_mu, z_w = q[:m.P], q[m.P:]
    return m.make_simulated_statistics(
        m.data, m.population_observables(z_mu, z_w), m.resample_idx
    )


def mean_vector(q):
    return jnp.concatenate([mean for mean, cov in moments_q(q)])


def rank_for_fraction(s, fraction):
    energy = np.cumsum(np.asarray(s) ** 2)
    return int(np.searchsorted(energy, fraction * energy[-1]) + 1)


def main():
    q_ref = jnp.zeros(2 * m.P)
    blocks_ref = moments_q(q_ref)
    V_ref = block_diag(*[cov for mean, cov in blocks_ref])
    J = jax.jacrev(mean_vector)(q_ref)
    J_white = jnp.linalg.solve(jnp.linalg.cholesky(V_ref), J)

    _, s_mu, Wt_mu = jnp.linalg.svd(J_white[:, :m.P], full_matrices=False)
    _, s_w, Wt_w = jnp.linalg.svd(J_white[:, m.P:], full_matrices=False)
    K_mu = rank_for_fraction(s_mu, SPECTRUM_FRACTION)
    K_w = rank_for_fraction(s_w, SPECTRUM_FRACTION)
    B_mu = Wt_mu[:K_mu].T
    B_w = Wt_w[:K_w].T
    B = block_diag(B_mu, B_w)

    np.savez(
        BASIS_PATH,
        B_mu=np.asarray(B_mu), B_w=np.asarray(B_w),
        J=np.asarray(J),
        s_mu=np.asarray(s_mu), s_w=np.asarray(s_w),
        q_ref=np.asarray(q_ref), K_mu=K_mu, K_w=K_w,
        held_parameter_indices=m.held_parameter_indices,
        spectrum_fraction=SPECTRUM_FRACTION,
    )
    print(f"basis: {2 * m.P} -> {K_mu} + {K_w} = {K_mu + K_w}", flush=True)

    P_mu = jnp.eye(m.P) - B_mu @ B_mu.T
    P_w = jnp.eye(m.P) - B_w @ B_w.T
    V_omit = (J[:, :m.P] @ P_mu @ J[:, :m.P].T
              + J[:, m.P:] @ P_w @ J[:, m.P:].T)
    V_omit = 0.5 * (V_omit + V_omit.T)
    V_omit += m.COV_JITTER * jnp.eye(V_omit.shape[0])
    observed = jnp.concatenate([
        jnp.asarray(d["observed_stats_transformed"]) for d in m.data
    ])

    def moments_c(c):
        return moments_q(B @ c)

    def joint_moments(c):
        blocks = moments_c(c)
        mean = jnp.concatenate([mn for mn, cov in blocks])
        covariance = block_diag(*[cov for mn, cov in blocks]) + V_omit
        return mean, covariance

    def objective(c):
        mean, covariance = joint_moments(c)
        loglik = dist.MultivariateNormal(
            loc=mean, covariance_matrix=covariance
        ).log_prob(observed)
        return 0.5 * c @ c - loglik

    value_and_grad = jax.jit(jax.value_and_grad(objective))

    def fun(c):
        value, grad = value_and_grad(jnp.asarray(c))
        return float(value), np.asarray(grad, dtype=float)

    c0 = np.asarray(B.T @ m.z_map)
    fit = minimize(fun, c0, jac=True, method="L-BFGS-B",
                   options={"maxiter": MAX_ITER, "ftol": 1e-10, "maxls": 30})
    c_map = jnp.asarray(fit.x)
    print("MAP", fit.fun, "iterations", fit.nit,
          "gradient norm", np.linalg.norm(fit.jac), flush=True)

    blocks = moments_c(c_map)
    derivatives = jax.jacrev(moments_c)(c_map)
    mean = np.concatenate([np.asarray(mn) for mn, cov in blocks])
    covariance = np.asarray(
        block_diag(*[cov for mn, cov in blocks]) + V_omit
    )
    dmean = np.concatenate([
        np.asarray(dmn) for dmn, dcov in derivatives
    ])
    dcov = np.zeros((len(c_map), len(mean), len(mean)))
    start = 0
    for (mn, cov), (_, block_derivative) in zip(blocks, derivatives):
        stop = start + len(mn)
        dcov[:, start:stop, start:stop] = np.moveaxis(
            np.asarray(block_derivative), -1, 0
        )
        start = stop
    precision = np.eye(len(c_map))
    precision += dmean.T @ np.linalg.solve(covariance, dmean)
    A = np.linalg.solve(covariance, dcov)
    precision += 0.5 * np.einsum("dab,eba->de", A, A)

    precision = 0.5 * (precision + precision.T)
    eigenvalues, vectors = np.linalg.eigh(precision)
    inverse_mass_matrix = (vectors / eigenvalues) @ vectors.T
    np.savez(
        METRIC_PATH,
        c_map=fit.x, inverse_mass_matrix=inverse_mass_matrix,
        eigenvalues=eigenvalues, objective=fit.fun,
        gradient=fit.jac, success=fit.success,
        K_mu=K_mu, K_w=K_w,
    )
    print("metric eigenvalues", eigenvalues.min(), np.median(eigenvalues),
          eigenvalues.max(), flush=True)
    print("saved", BASIS_PATH, "and", METRIC_PATH, flush=True)


if __name__ == "__main__":
    main()
