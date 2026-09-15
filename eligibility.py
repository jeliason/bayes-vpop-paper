"""Calibrated probability of reaching diagnosis."""

from pathlib import Path

import jax.numpy as jnp
from jax.nn import sigmoid
import numpy as np

from emulator import load_path, predict


PATH = Path(__file__).parent / "artifacts/emulator_diagnosis_screen.npz"
network = load_path(PATH)
with np.load(PATH) as artifact:
    slope = jnp.asarray(artifact["calibration_slope"])
    intercept = jnp.asarray(artifact["calibration_intercept"])


def eligibility_probability(vartheta):
    score = predict(network, vartheta)[..., 0]
    return sigmoid(slope * score + intercept)
