"""Load and concatenate the four scenario emulators."""

from pathlib import Path

import jax.numpy as jnp
from jax.nn import sigmoid
import numpy as np


ARMS = (
    "baseline_no_treatment",
    "clinical_progression",
    "gvax_neoadjuvant_zheng2022",
    "gvax_nivo_neoadjuvant_zheng2022",
)
SHARED_PATH = Path(__file__).parent / "artifacts/emulator_shared.npz"


def load_path(path):
    with np.load(path) as data:
        x_mean, x_sd = jnp.asarray(data["x_mean"]), jnp.asarray(data["x_sd"])
        y_mean, y_sd = jnp.asarray(data["y_mean"]), jnp.asarray(data["y_sd"])
        logit = jnp.zeros(len(y_mean), dtype=bool).at[data["logit_outputs"]].set(True)
        identity_outputs = np.asarray(data["identity_outputs"], dtype=int)
        asinh_outputs = np.asarray(data["asinh_outputs"], dtype=int)
        identity = jnp.zeros(len(y_mean), dtype=bool).at[identity_outputs].set(True)
        asinh = jnp.zeros(len(y_mean), dtype=bool).at[asinh_outputs].set(True)
        asinh_scale = float(data["asinh_scale"]) if "asinh_scale" in data else 1.0
        activation = str(data["activation"]) if "activation" in data else "tanh"
        observable = np.asarray(data["observable"])
        params = []
        i = 0
        while f"W{i}" in data:
            params.append((jnp.asarray(data[f"W{i}"]), jnp.asarray(data[f"b{i}"])))
            i += 1
    return (x_mean, x_sd, y_mean, y_sd, logit, identity, asinh,
            asinh_scale, activation, params, observable)


def load(name):
    return load_path(Path(__file__).parent / f"artifacts/emulator_{name}.npz")


def predict(network, vartheta):
    (x_mean, x_sd, y_mean, y_sd, logit, identity, asinh,
     asinh_scale, activation, params, _) = network
    x = (vartheta - x_mean) / x_sd
    for W, b in params[:-1]:
        x = x @ W + b
        x = x * sigmoid(x) if activation == "silu" else jnp.tanh(x)
    W, b = params[-1]
    channel = (x @ W + b) * y_sd + y_mean
    positive = jnp.exp(jnp.where(logit | identity | asinh, 0.0, channel))
    return jnp.where(
        logit, sigmoid(channel),
        jnp.where(identity, channel,
                  jnp.where(asinh, asinh_scale * jnp.sinh(channel), positive)),
    )


def load_shared(path=SHARED_PATH):
    with np.load(path) as data:
        x_mean, x_sd = jnp.asarray(data["x_mean"]), jnp.asarray(data["x_sd"])
        growth_scale = float(data["growth_scale"])
        logit_outputs = np.asarray(data["logit_outputs"])
        identity_outputs = np.asarray(data["identity_outputs"])
        asinh_outputs = np.asarray(data["asinh_outputs"])
        trunk, heads = [], []
        i = 0
        while f"trunk_W{i}" in data:
            trunk.append((jnp.asarray(data[f"trunk_W{i}"]),
                          jnp.asarray(data[f"trunk_b{i}"])))
            i += 1
        for a in range(len(ARMS)):
            head, i = [], 0
            while f"head_W{a}_{i}" in data:
                head.append((jnp.asarray(data[f"head_W{a}_{i}"]),
                             jnp.asarray(data[f"head_b{a}_{i}"])))
                i += 1
            heads.append((head, jnp.asarray(data[f"y_mean_{a}"]),
                          jnp.asarray(data[f"y_sd_{a}"]),
                          np.asarray(data[f"observable_{a}"])))
    if not np.array_equal(np.concatenate([x[-1] for x in heads]), np.arange(38)):
        raise ValueError("shared emulator does not cover observables 0:38 in order")
    return (x_mean, x_sd, trunk, heads, growth_scale,
            logit_outputs, identity_outputs, asinh_outputs)


shared_network = load_shared()


def predict_shared(network, vartheta):
    (x_mean, x_sd, trunk, heads, growth_scale,
     logit_outputs, identity_outputs, asinh_outputs) = network
    x = (vartheta - x_mean) / x_sd
    for W, b in trunk:
        x = x @ W + b
        x = x * sigmoid(x)

    outputs = []
    for head, y_mean, y_sd, observable in heads:
        h = x
        for W, b in head[:-1]:
            h = h @ W + b
            h = h * sigmoid(h)
        W, b = head[-1]
        channel = (h @ W + b) * y_sd + y_mean
        logit = jnp.asarray(np.isin(observable, logit_outputs))
        identity = jnp.asarray(np.isin(observable, identity_outputs))
        asinh = jnp.asarray(np.isin(observable, asinh_outputs))
        positive = jnp.exp(jnp.where(logit | identity | asinh, 0.0, channel))
        outputs.append(jnp.where(
            logit, sigmoid(channel),
            jnp.where(identity, channel,
                      jnp.where(asinh, growth_scale * jnp.sinh(channel), positive)),
        ))
    return jnp.concatenate(outputs, axis=-1)


def emulator(vartheta):
    return predict_shared(shared_network, vartheta)
