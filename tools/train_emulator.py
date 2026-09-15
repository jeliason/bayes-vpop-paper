"""Train one MLP per scenario archive."""

import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .observable_definitions import ASINH_OUTPUTS, IDENTITY_OUTPUTS, LOGIT_OUTPUTS


ROOT = Path(__file__).resolve().parents[1]
HIDDEN = (512, 512, 256)
EPOCHS = 300
BATCH_SIZE = 512
PATIENCE = 25
LEARNING_RATE = 2e-3
WEIGHT_DECAY = 1e-4
DROPOUT = 0.05
SEED = 0
N_DESIGN = 131_072
ARMS = (
    "baseline_no_treatment",
    "clinical_progression",
    "gvax_neoadjuvant_zheng2022",
    "gvax_nivo_neoadjuvant_zheng2022",
)


def mlp(params, x, key=None):
    keys = iter(jax.random.split(key, len(params) - 2)) if key is not None else None
    for i, (W, b) in enumerate(params[:-1]):
        x = jax.nn.silu(x @ W + b)
        if keys is not None and i < len(params) - 2:
            keep = jax.random.bernoulli(next(keys), 1 - DROPOUT, x.shape)
            x = jnp.where(keep, x / (1 - DROPOUT), 0)
    W, b = params[-1]
    return x @ W + b


def transform_outputs(y, observable, asinh_scale=1.0):
    z = np.log(np.maximum(y, np.finfo(y.dtype).tiny))
    asinh = np.isin(observable, ASINH_OUTPUTS)
    identity = np.isin(observable, IDENTITY_OUTPUTS)
    logit = np.isin(observable, LOGIT_OUTPUTS)
    z[:, asinh] = np.arcsinh(y[:, asinh] / asinh_scale)
    z[:, identity] = y[:, identity]
    p = np.clip(y[:, logit], 1e-8, 1 - 1e-8)
    z[:, logit] = np.log(p / (1 - p))
    return z


def train(path, asinh_scale=1.0, output=None, identity=False):
    data = np.load(path)
    observable = data["observable"]
    X = data["X"]
    Y = data["Y"] if identity else transform_outputs(
        data["Y"], observable, asinh_scale
    )

    rng = np.random.default_rng(SEED)
    design = np.flatnonzero(data["sample_index"] < N_DESIGN)
    order = rng.permutation(design)
    n_train = int(0.9 * len(order))
    train, val = np.split(order, [n_train])
    test = np.flatnonzero(data["sample_index"] >= N_DESIGN)

    x_mean, x_sd = X[train].mean(0), X[train].std(0)
    y_mean, y_sd = Y[train].mean(0), Y[train].std(0)
    x_sd = np.where(x_sd > 0, x_sd, 1)
    y_sd = np.where(y_sd > 0, y_sd, 1)

    X_train = jnp.asarray((X[train] - x_mean) / x_sd)
    Y_train = jnp.asarray((Y[train] - y_mean) / y_sd)
    X_val = jnp.asarray((X[val] - x_mean) / x_sd)
    Y_val = jnp.asarray((Y[val] - y_mean) / y_sd)

    sizes = [X.shape[1], *HIDDEN, Y.shape[1]]
    keys = jax.random.split(jax.random.PRNGKey(SEED), len(sizes) - 1)
    params = [
        (jax.random.normal(key, (m, n)) / jnp.sqrt(m), jnp.zeros(n))
        for key, m, n in zip(keys, sizes[:-1], sizes[1:])
    ]
    moments = jax.tree.map(jnp.zeros_like, params)
    variances = jax.tree.map(jnp.zeros_like, params)

    def loss(params, x, y, key=None):
        return jnp.mean((mlp(params, x, key) - y) ** 2)

    def update(p, m, v, g, step):
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        m_hat = m / (1 - 0.9 ** step)
        v_hat = v / (1 - 0.999 ** step)
        p = p - LEARNING_RATE * (
            m_hat / (jnp.sqrt(v_hat) + 1e-8) + WEIGHT_DECAY * p
        )
        return p, m, v

    @jax.jit
    def train_step(params, moments, variances, x, y, key, step):
        value, grads = jax.value_and_grad(loss)(params, x, y, key)
        updated = jax.tree.map(
            lambda p, m, v, g: update(p, m, v, g, step),
            params, moments, variances, grads,
        )
        params = jax.tree.map(lambda x: x[0], updated,
                              is_leaf=lambda x: isinstance(x, tuple) and len(x) == 3)
        moments = jax.tree.map(lambda x: x[1], updated,
                               is_leaf=lambda x: isinstance(x, tuple) and len(x) == 3)
        variances = jax.tree.map(lambda x: x[2], updated,
                                 is_leaf=lambda x: isinstance(x, tuple) and len(x) == 3)
        return params, moments, variances, value

    best_loss, best_params, waited, step = float("inf"), None, 0, 0
    for epoch in range(EPOCHS):
        batch_order = rng.permutation(len(X_train))
        losses = []
        for start in range(0, len(batch_order), BATCH_SIZE):
            batch = batch_order[start:start + BATCH_SIZE]
            step += 1
            key = jax.random.fold_in(jax.random.PRNGKey(SEED), step)
            params, moments, variances, batch_loss = train_step(
                params, moments, variances,
                X_train[batch], Y_train[batch], key, step,
            )
            losses.append(float(batch_loss))

        train_loss = np.mean(losses)
        val_loss = float(loss(params, X_val, Y_val))
        if val_loss < best_loss - 1e-6:
            best_loss = val_loss
            best_params = jax.tree.map(lambda x: np.asarray(x).copy(), params)
            waited = 0
        else:
            waited += 1
        if epoch % 10 == 0:
            print(epoch, train_loss, val_loss, flush=True)
        if waited >= PATIENCE:
            print("early stop", epoch, flush=True)
            break

    empty = np.array([], dtype=int)
    arrays = {"x_mean": x_mean, "x_sd": x_sd, "y_mean": y_mean, "y_sd": y_sd,
              "train": train, "val": val, "test": test,
              "observable": observable,
              "asinh_outputs": empty if identity else np.flatnonzero(
                  np.isin(observable, ASINH_OUTPUTS)),
              "asinh_scale": np.asarray(asinh_scale),
              "identity_outputs": np.arange(Y.shape[1]) if identity else np.flatnonzero(
                  np.isin(observable, IDENTITY_OUTPUTS)),
              "logit_outputs": empty if identity else np.flatnonzero(
                  np.isin(observable, LOGIT_OUTPUTS)),
              "activation": np.asarray("silu")}
    for i, (W, b) in enumerate(best_params):
        arrays[f"W{i}"], arrays[f"b{i}"] = np.asarray(W), np.asarray(b)
    output = output or path.with_name(path.name.replace("emulator_data_", "emulator_"))
    np.savez(output, **arrays)
    print("saved", output, "validation loss", best_loss)


def main():
    paths = [ROOT / f"artifacts/emulator_data_{arm}.npz" for arm in ARMS]
    if "SLURM_ARRAY_TASK_ID" in os.environ:
        paths = [paths[int(os.environ["SLURM_ARRAY_TASK_ID"])]]
    for path in paths:
        train(path)


if __name__ == "__main__":
    main()
