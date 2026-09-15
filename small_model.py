"""Kirschner--Panetta tumor--immune benchmark."""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp


PARAMETER_NAMES = ("c", "a", "r2", "mu2", "p1", "p2", "g2", "g3")

REFERENCE_PARAMETERS = {
    "c": 0.01,
    "a": 1.0,
    "r2": 0.18,
    "mu2": 0.03,
    "p1": 0.1245,
    "p2": 5.0,
    "g2": 1e5,
    "g3": 1e3,
}

FIXED_PARAMETERS = {"g1": 2e7, "b": 1e-9, "mu3": 10.0}


def rhs(_time, state, parameters, s1=0.0, s2=0.0):
    """Return derivatives for effector cells, tumor cells, and IL-2."""
    E, T, I = state
    p = REFERENCE_PARAMETERS | parameters
    p = p | FIXED_PARAMETERS
    return np.array([
        p["c"] * T - p["mu2"] * E + p["p1"] * E * I / (p["g1"] + I) + s1,
        p["r2"] * T * (1.0 - p["b"] * T) - p["a"] * E * T / (p["g2"] + T),
        p["p2"] * E * T / (p["g3"] + T) - p["mu3"] * I + s2,
    ])


def simulate(parameters, initial_state, times, *, s1=0.0, s2=0.0):
    """Integrate the model and return an array with shape ``(len(times), 3)``."""
    times = np.asarray(times, dtype=float)
    solution = solve_ivp(
        rhs,
        (times[0], times[-1]),
        np.asarray(initial_state, dtype=float),
        t_eval=times,
        args=(parameters, s1, s2),
        method="LSODA",
        rtol=1e-8,
        atol=1e-10,
    )
    if not solution.success or not np.all(np.isfinite(solution.y)):
        raise RuntimeError(solution.message)
    if np.min(solution.y) < -1e-7:
        raise RuntimeError("solver produced a negative state")
    return np.maximum(solution.y.T, 0.0)
