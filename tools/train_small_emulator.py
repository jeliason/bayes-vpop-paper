"""Train and evaluate the Kirschner--Panetta neural emulator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from small_benchmark import (
    ARTIFACT_DIR,
    OUTPUT_LABELS,
    emulator_training_data,
    load_design,
)
from small_model import PARAMETER_NAMES, REFERENCE_PARAMETERS


OUTPUT = ARTIFACT_DIR / "emulator.npz"
METRICS = ARTIFACT_DIR / "emulator_metrics.json"


def draw_inputs(design, rng):
    settings = design["emulator"]
    n = settings["training_patients"]
    m = settings["patients_per_population"]
    populations = int(np.ceil(n / m))
    reference = np.log(np.array([
        REFERENCE_PARAMETERS[name] for name in PARAMETER_NAMES
    ]))
    mu = reference + 0.4 * rng.normal(size=(populations, 8))
    width = np.exp(np.log(0.30) + 0.35 * rng.normal(size=(populations, 8)))
    x = mu[:, None, :] + width[:, None, :] * rng.normal(size=(populations, m, 8))
    return x.reshape(-1, 8)[:n]


def network(params, x):
    for W, b in params[:-1]:
        x = jax.nn.silu(x @ W + b)
    W, b = params[-1]
    return x @ W + b


def train(design, X, Y, splits=None):
    settings = design["emulator"]
    rng = np.random.default_rng(settings["seed"])
    order = rng.permutation(len(X))
    train_idx, val_idx, test_idx = np.split(order, [int(.8 * len(X)), int(.9 * len(X))])
    if splits is not None:
        train_idx, val_idx, test_idx = [splits[k] for k in ('train', 'validation', 'test')]
    x_mean, x_sd = X[train_idx].mean(0), X[train_idx].std(0)
    y_mean, y_sd = Y[train_idx].mean(0), Y[train_idx].std(0)
    x = jnp.asarray((X - x_mean) / x_sd)
    y = jnp.asarray((Y - y_mean) / y_sd)

    sizes = [X.shape[1], *settings["hidden_layers"], Y.shape[1]]
    keys = jax.random.split(jax.random.PRNGKey(settings["seed"]), len(sizes) - 1)
    params = [
        (jax.random.normal(key, (a, b)) / jnp.sqrt(a), jnp.zeros(b))
        for key, a, b in zip(keys, sizes[:-1], sizes[1:])
    ]
    moments = jax.tree.map(jnp.zeros_like, params)
    variances = jax.tree.map(jnp.zeros_like, params)

    def loss(p, index):
        fitted = network(p, x[index])
        return jnp.mean((fitted - y[index]) ** 2)

    @jax.jit
    def step(p, m, v, index, number):
        value, gradients = jax.value_and_grad(loss)(p, index)
        m = jax.tree.map(lambda a, g: .9 * a + .1 * g, m, gradients)
        v = jax.tree.map(lambda a, g: .999 * a + .001 * g * g, v, gradients)
        p = jax.tree.map(
            lambda a, b, c: a - settings["learning_rate"] *
            (b / (1 - .9 ** number)) / (jnp.sqrt(c / (1 - .999 ** number)) + 1e-8),
            p, m, v,
        )
        return p, m, v, value

    best, best_params, waited, number = np.inf, None, 0, 0
    for epoch in range(settings["epochs"]):
        batch_order = rng.permutation(train_idx)
        for start in range(0, len(train_idx), settings["batch_size"]):
            batch = batch_order[start:start + settings["batch_size"]]
            number += 1
            params, moments, variances, _ = step(
                params, moments, variances, jnp.asarray(batch), number
            )
        validation = float(loss(params, jnp.asarray(val_idx)))
        if validation < best - 1e-6:
            best = validation
            best_params = jax.tree.map(lambda z: np.asarray(z).copy(), params)
            waited = 0
        else:
            waited += 1
        if epoch % 10 == 0:
            print(epoch, validation, flush=True)
        if waited == settings["patience"]:
            break

    predicted = np.asarray(network(best_params, x[test_idx]))
    error = predicted - np.asarray(y[test_idx])
    metrics = {
        "best_validation_mse": best,
        "epochs_run": epoch + 1,
        "hidden_layers": settings["hidden_layers"],
        "test_patients": len(test_idx),
        "standardized_rmse": dict(zip(
            map(str, OUTPUT_LABELS), np.sqrt(np.mean(error ** 2, axis=0)).tolist()
        )),
        "standardized_absolute_error_q95": dict(zip(
            map(str, OUTPUT_LABELS), np.quantile(np.abs(error), .95, axis=0).tolist()
        )),
    }
    arrays = {
        "x_mean": x_mean, "x_sd": x_sd, "y_mean": y_mean, "y_sd": y_sd,
        "train": train_idx, "validation": val_idx, "test": test_idx,
        "X": X, "Y": Y,
    }
    for i, (W, b) in enumerate(best_params):
        arrays[f"W{i}"], arrays[f"b{i}"] = W, b
    return arrays, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-data", action="store_true")
    parser.add_argument("--data", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--hidden-layers", nargs='+', type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--add-patients", type=int, default=0,
                        help='Append new training-only patients, preserving validation/test')
    parser.add_argument("--data-seed", type=int, default=20260909)
    args = parser.parse_args()
    design = load_design()
    if args.hidden_layers:
        design['emulator']['hidden_layers'] = args.hidden_layers
    if args.epochs:
        design['emulator']['epochs'] = args.epochs
    if args.batch_size is not None:
        if args.batch_size < 1:
            parser.error('--batch-size must be positive')
        design['emulator']['batch_size'] = args.batch_size
    if args.learning_rate is not None:
        if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
            parser.error('--learning-rate must be finite and positive')
        design['emulator']['learning_rate'] = args.learning_rate
    if (args.batch_size is not None or args.learning_rate is not None) and args.output.resolve() == OUTPUT.resolve():
        parser.error('hyperparameter overrides require a separate --output')
    if args.output != OUTPUT and args.output.exists():
        parser.error('candidate output already exists')
    if args.add_patients and (not args.reuse_data or args.output == OUTPUT):
        parser.error('additional data require --reuse-data and a separate --output')
    splits = None
    if args.reuse_data:
        with np.load(args.data) as existing:
            X, Y = existing["X"], existing["Y"]
            splits = {k: existing[k] for k in ('train', 'validation', 'test')}
        if args.add_patients:
            extra_design = {**design, 'emulator': {**design['emulator'],
                            'training_patients': args.add_patients}}
            extra_x = draw_inputs(extra_design, np.random.default_rng(args.data_seed))
            chunks = []
            for start in range(0, len(extra_x), 1000):
                chunks.append(emulator_training_data(design, np.exp(extra_x[start:start + 1000])))
                print('Generated additional patients', min(start + 1000, len(extra_x)),
                      '/', len(extra_x), flush=True)
            splits['train'] = np.concatenate((splits['train'], np.arange(len(X), len(X) + len(extra_x))))
            X, Y = np.concatenate((X, extra_x)), np.concatenate((Y, np.concatenate(chunks)))
            args.output.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.output.with_name(args.output.stem + '_data.npz'),
                                X=X, Y=Y, **splits)
    else:
        rng = np.random.default_rng(design["emulator"]["seed"])
        X = draw_inputs(design, rng)
        Y = emulator_training_data(design, np.exp(X))
    arrays, metrics = train(design, X, Y, splits)
    metrics['batch_size'] = design['emulator']['batch_size']
    metrics['learning_rate'] = design['emulator']['learning_rate']
    metrics['training_patients'] = len(arrays['train'])
    metrics['validation_patients'] = len(arrays['validation'])
    metrics['data_source'] = str(args.data) if args.reuse_data else 'generated'
    metrics['additional_patients'] = args.add_patients
    metrics['data_seed'] = args.data_seed if args.add_patients else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)
    metrics_path = args.output.with_name(args.output.stem + '_metrics.json')
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    print("saved", args.output)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
