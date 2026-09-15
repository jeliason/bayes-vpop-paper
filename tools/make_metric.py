"""Update the MAP and fixed Laplace metric for the current emulator."""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

import model as m


MAX_ITER = 500


def moments(z):
    z_mu, z_w = z[:m.P], z[m.P:]
    y = m.population_observables(z_mu, z_w)
    return m.make_simulated_statistics(m.data, y, m.resample_idx)


def objective(z):
    return 0.5 * z @ z - m.cohort_log_likelihood(m.data, moments(z))


def main():
    value_and_grad = jax.jit(jax.value_and_grad(objective))

    def fun(z):
        value, grad = value_and_grad(jnp.asarray(z))
        return float(value), np.asarray(grad, dtype=float)

    fit = minimize(fun, np.asarray(m.z_map), jac=True, method="L-BFGS-B",
                   options={"maxiter": MAX_ITER, "ftol": 1e-10, "maxls": 30})
    z = jnp.asarray(fit.x)
    print("MAP", fit.fun, "iterations", fit.nit,
          "gradient norm", np.linalg.norm(fit.jac), flush=True)

    stats = moments(z)
    derivatives = jax.jacrev(moments)(z)
    metric = np.eye(len(z))
    for (_, cov), (dmean, dcov) in zip(stats, derivatives):
        cov, dmean = np.asarray(cov), np.asarray(dmean)
        dcov = np.moveaxis(np.asarray(dcov), -1, 0)
        metric += dmean.T @ np.linalg.solve(cov, dmean)
        A = np.linalg.solve(cov, dcov)
        metric += 0.5 * np.einsum("dab,eba->de", A, A)

    metric = 0.5 * (metric + metric.T)
    eigenvalues, vectors = np.linalg.eigh(metric)
    inverse_mass_matrix = (vectors / eigenvalues) @ vectors.T
    np.savez(m.METRIC_PATH, z_map=fit.x,
             inverse_mass_matrix=inverse_mass_matrix,
             eigenvalues=eigenvalues, objective=fit.fun,
             gradient=fit.jac, success=fit.success)
    print("metric eigenvalues", eigenvalues.min(), np.median(eigenvalues),
          eigenvalues.max())


if __name__ == "__main__":
    main()
