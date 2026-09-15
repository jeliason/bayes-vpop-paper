"""Conditional Gaussian reconstruction of omitted prior-standardized coordinates.

This is the local approximation in the manuscript appendix, not an exact
full-coordinate posterior. Numerical jitter already in the fitted likelihood
is treated as observation noise, not as an additional patient direction.
"""

import numpy as np
from scipy.linalg import block_diag, null_space


def complement(b_mu, b_w):
    return block_diag(null_space(np.asarray(b_mu).T),
                      null_space(np.asarray(b_w).T))


def conditional_omitted(residual, covariance, sensitivity):
    """Return r | d for r~N(0,I), d|r~N(A r,V), without matrix inversion."""
    a = np.asarray(sensitivity, dtype=float)
    v = np.asarray(covariance, dtype=float)
    s = v + a @ a.T
    gain = np.linalg.solve(s, a).T
    mean = gain @ np.asarray(residual)
    cov = np.eye(a.shape[1]) - gain @ a
    cov = (cov + cov.T) / 2
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    if eigenvalues.size and eigenvalues.min() < -1e-7:
        raise ValueError("Conditional covariance is not positive semidefinite")
    root = eigenvectors * np.sqrt(np.maximum(eigenvalues, 0))
    return mean, cov, root


def reconstruct_draw(q_ret, observed, mean, covariance, jacobian, basis, noise,
                     omitted_covariance=None):
    a = np.asarray(jacobian) @ basis
    v = np.asarray(covariance, dtype=float)
    if omitted_covariance is not None:
        # Preserve the exact covariance of the fitted reduced likelihood,
        # including its regularization, while drawing only genuine directions.
        v = v + np.asarray(omitted_covariance) - a @ a.T
    loc, _, root = conditional_omitted(np.asarray(observed) - mean, v, a)
    return np.asarray(q_ret) + basis @ (loc + root @ noise)
