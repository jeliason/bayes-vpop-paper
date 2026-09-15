"""Train one shared trunk with a balanced head for each scenario."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .observable_definitions import ASINH_OUTPUTS, IDENTITY_OUTPUTS, LOGIT_OUTPUTS
from .train_emulator import ARMS, N_DESIGN, ROOT, transform_outputs


TRUNK = (512, 512)
HEAD = 256
EPOCHS = 300
BATCH_SIZE = 512
PATIENCE = 25
LEARNING_RATE = 2e-3
WEIGHT_DECAY = 1e-4
DROPOUT = 0.05
SEED = 0
GROWTH_SCALE = 3.0
OUTPUT = ROOT / "artifacts/emulator_shared.npz"


def load_data():
    data = [np.load(ROOT / f"artifacts/emulator_data_{arm}.npz") for arm in ARMS]
    index = np.unique(np.concatenate([d["sample_index"] for d in data]))
    X = np.empty((len(index), data[0]["X"].shape[1]))
    have_x = np.zeros(len(index), bool)
    Y, masks, observables = [], [], []
    for d in data:
        rows = np.searchsorted(index, d["sample_index"])
        if have_x[rows].any() and not np.allclose(X[rows[have_x[rows]]], d["X"][have_x[rows]]):
            raise ValueError("scenario input rows disagree")
        X[rows], have_x[rows] = d["X"], True
        mask = np.zeros(len(index), bool)
        mask[rows] = True
        y = np.zeros((len(index), d["Y"].shape[1]))
        y[rows] = d["Y"]
        scale = GROWTH_SCALE if 24 in d["observable"] else 1.0
        Y.append(transform_outputs(y, d["observable"], scale))
        masks.append(mask)
        observables.append(d["observable"])
    return index, X, Y, masks, observables


def init_layer(key, m, n):
    return jax.random.normal(key, (m, n)) / jnp.sqrt(m), jnp.zeros(n)


def forward(params, x, key=None):
    trunk, heads = params
    keys = iter(jax.random.split(key, len(trunk) + len(heads))) if key is not None else None
    for W, b in trunk:
        x = jax.nn.silu(x @ W + b)
        if keys is not None:
            keep = jax.random.bernoulli(next(keys), 1 - DROPOUT, x.shape)
            x = jnp.where(keep, x / (1 - DROPOUT), 0)
    out = []
    for head in heads:
        (W0, b0), (W1, b1) = head
        h = jax.nn.silu(x @ W0 + b0)
        if keys is not None:
            keep = jax.random.bernoulli(next(keys), 1 - DROPOUT, h.shape)
            h = jnp.where(keep, h / (1 - DROPOUT), 0)
        out.append(h @ W1 + b1)
    return out


def inverse(z, observable, scale):
    out = np.exp(z)
    logit = np.isin(observable, LOGIT_OUTPUTS)
    identity = np.isin(observable, IDENTITY_OUTPUTS)
    asinh = np.isin(observable, ASINH_OUTPUTS)
    out[:, logit] = 1 / (1 + np.exp(-z[:, logit]))
    out[:, identity] = z[:, identity]
    out[:, asinh] = scale * np.sinh(z[:, asinh])
    return out


def main():
    index, X, Y, masks, observables = load_data()
    rng = np.random.default_rng(SEED)
    design = np.flatnonzero(index < N_DESIGN)
    order = rng.permutation(design)
    train, val = np.split(order, [int(0.9 * len(order))])

    x_mean, x_sd = X[train].mean(0), X[train].std(0)
    x_sd = np.where(x_sd > 0, x_sd, 1)
    y_mean, y_sd = [], []
    for y, mask in zip(Y, masks):
        rows = train[mask[train]]
        y_mean.append(y[rows].mean(0))
        sd = y[rows].std(0)
        y_sd.append(np.where(sd > 0, sd, 1))

    Xn = jnp.asarray((X - x_mean) / x_sd)
    Yn = [jnp.asarray((y - mean) / sd) for y, mean, sd in zip(Y, y_mean, y_sd)]
    Mn = [jnp.asarray(mask) for mask in masks]

    sizes = [X.shape[1], *TRUNK]
    keys = iter(jax.random.split(jax.random.PRNGKey(SEED), len(TRUNK) + 2 * len(ARMS)))
    trunk = [init_layer(next(keys), m, n) for m, n in zip(sizes[:-1], sizes[1:])]
    heads = [[init_layer(next(keys), TRUNK[-1], HEAD),
              init_layer(next(keys), HEAD, y.shape[1])] for y in Y]
    params = trunk, heads
    moments = jax.tree.map(jnp.zeros_like, params)
    variances = jax.tree.map(jnp.zeros_like, params)

    def loss(p, rows, key=None):
        predictions = forward(p, Xn[rows], key)
        losses = []
        for prediction, target, mask in zip(predictions, Yn, Mn):
            keep = mask[rows]
            error = (prediction - target[rows]) ** 2
            losses.append(jnp.sum(error * keep[:, None]) /
                          (jnp.maximum(jnp.sum(keep), 1) * error.shape[1]))
        return jnp.mean(jnp.stack(losses))

    def update(p, m, v, g, step):
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        mh, vh = m / (1 - 0.9 ** step), v / (1 - 0.999 ** step)
        return p - LEARNING_RATE * (mh / (jnp.sqrt(vh) + 1e-8) + WEIGHT_DECAY * p), m, v

    @jax.jit
    def train_step(p, m, v, rows, key, step):
        value, grads = jax.value_and_grad(loss)(p, rows, key)
        updated = jax.tree.map(lambda a, b, c, d: update(a, b, c, d, step),
                               p, m, v, grads)
        triple = lambda x: isinstance(x, tuple) and len(x) == 3
        return (jax.tree.map(lambda x: x[0], updated, is_leaf=triple),
                jax.tree.map(lambda x: x[1], updated, is_leaf=triple),
                jax.tree.map(lambda x: x[2], updated, is_leaf=triple), value)

    best_loss, best, waited, step = float("inf"), None, 0, 0
    for epoch in range(EPOCHS):
        batch_order = rng.permutation(train)
        values = []
        for start in range(0, len(batch_order), BATCH_SIZE):
            rows = batch_order[start:start + BATCH_SIZE]
            step += 1
            key = jax.random.fold_in(jax.random.PRNGKey(SEED), step)
            params, moments, variances, value = train_step(
                params, moments, variances, rows, key, step
            )
            values.append(float(value))
        val_loss = float(loss(params, jnp.asarray(val)))
        if val_loss < best_loss - 1e-6:
            best_loss = val_loss
            best = jax.tree.map(lambda x: np.asarray(x).copy(), params)
            waited = 0
        else:
            waited += 1
        if epoch % 10 == 0:
            print(epoch, np.mean(values), val_loss, flush=True)
        if waited >= PATIENCE:
            print("early stop", epoch, flush=True)
            break

    arrays = {"x_mean": x_mean, "x_sd": x_sd, "index": index,
              "train": train, "val": val, "growth_scale": GROWTH_SCALE,
              "logit_outputs": np.asarray(LOGIT_OUTPUTS),
              "identity_outputs": np.asarray(IDENTITY_OUTPUTS),
              "asinh_outputs": np.asarray(ASINH_OUTPUTS),
              "activation": np.asarray("silu")}
    for i, (W, b) in enumerate(best[0]):
        arrays[f"trunk_W{i}"], arrays[f"trunk_b{i}"] = W, b
    for a, (arm, head, mean, sd, observable) in enumerate(
        zip(ARMS, best[1], y_mean, y_sd, observables)
    ):
        arrays[f"y_mean_{a}"], arrays[f"y_sd_{a}"] = mean, sd
        arrays[f"observable_{a}"] = observable
        for i, (W, b) in enumerate(head):
            arrays[f"head_W{a}_{i}"], arrays[f"head_b{a}_{i}"] = W, b
    np.savez(OUTPUT, **arrays)
    print("saved", OUTPUT, "validation loss", best_loss, flush=True)

    transformed = forward(best, Xn)
    split = N_DESIGN + 4096
    for a, (arm, z, mean, sd, observable, mask) in enumerate(
        zip(ARMS, transformed, y_mean, y_sd, observables, masks)
    ):
        scale = GROWTH_SCALE if 24 in observable else 1.0
        fitted = np.asarray(z) * sd + mean
        prediction = inverse(fitted, observable, scale)
        observed = inverse(Y[a], observable, scale)
        print("\n" + arm)
        for name, region in (("operating", (index >= N_DESIGN) & (index < split)),
                             ("hedge", index >= split)):
            rows = region & mask
            yt, pt = Y[a][rows], fitted[rows]
            r2 = 1 - ((yt - pt) ** 2).sum(0) / ((yt - yt.mean(0)) ** 2).sum(0)
            y, p = observed[rows], prediction[rows]
            bias = np.abs(p.mean(0) - y.mean(0)) / np.maximum(y.std(0, ddof=1), 1e-12)
            ratio = p.std(0, ddof=1) / np.maximum(y.std(0, ddof=1), 1e-12)
            print(name, f"n={rows.sum()} R2={np.median(r2):.3f}/{np.min(r2):.3f}",
                  f"mean_bias={np.median(bias):.3f}/{np.max(bias):.3f}",
                  f"sd_ratio={np.median(ratio):.3f}/{np.min(ratio):.3f}-{np.max(ratio):.3f}")


if __name__ == "__main__":
    main()
