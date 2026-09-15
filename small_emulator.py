"""Load and evaluate the Kirschner--Panetta neural emulator."""

import jax.numpy as jnp
from jax.nn import silu
import numpy as np

from small_benchmark import ARTIFACT_DIR


DEFAULT_PATH = ARTIFACT_DIR / "emulator.npz"


def load(path=DEFAULT_PATH):
    with np.load(path) as data:
        model = {
            "x_mean": jnp.asarray(data["x_mean"]),
            "x_sd": jnp.asarray(data["x_sd"]),
            "y_mean": jnp.asarray(data["y_mean"]),
            "y_sd": jnp.asarray(data["y_sd"]),
            "params": [],
        }
        i = 0
        while f"W{i}" in data:
            model["params"].append((jnp.asarray(data[f"W{i}"]),
                                    jnp.asarray(data[f"b{i}"])))
            i += 1
    return model


def predict(model, log_parameters):
    x = (log_parameters - model["x_mean"]) / model["x_sd"]
    for W, b in model["params"][:-1]:
        x = silu(x @ W + b)
    W, b = model["params"][-1]
    return (x @ W + b) * model["y_sd"] + model["y_mean"]
