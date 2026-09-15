"""NumPy-only posterior reconstruction and emulator evaluation."""

import csv
from pathlib import Path

import numpy as np

from calibration_data import load_calibration_data


ROOT = Path(__file__).parents[1]
ARTIFACTS = ROOT / "artifacts"
N_PATIENTS = 2000

with np.load(ARTIFACTS / "prior.npz") as prior:
    PARAM_NAMES = prior["names"].tolist()
    MU0 = prior["mu_0"]
    LOG_OMEGA0 = np.log(prior["omega_0"])
    L_MU = prior["L_sigma_1"]
    L_R = prior["L_R"]
    HELD = [PARAM_NAMES.index(name) for name in prior["asserted"]]

with np.load(ARTIFACTS / "reduction_basis.npz") as basis:
    B_MU, B_W, J = basis["B_mu"], basis["B_w"], basis["J"]

with np.load(ARTIFACTS / "reduced_random_numbers.npz") as randoms:
    FIT_EPS = randoms["eps"]
    FIT_UNIFORMS = [randoms[f"cohort_{i}"] for i in range(len(randoms.files) - 1)]

P = len(MU0)
CENTER = np.eye(P) - np.ones((P, P)) / P
SIGMA_MU = L_MU @ L_MU.T
SIGMA_W = 0.30**2 * np.ones((P, P)) + 0.30**2 * CENTER
L_W = np.linalg.cholesky(SIGMA_W)
DATA = load_calibration_data()
with open(ROOT / "data/calibration_targets.csv", newline="") as file:
    ROWS = list(csv.DictReader(file))
OBSERVED = np.concatenate([d["observed_stats_transformed"] for d in DATA])
P_MU = np.eye(P) - B_MU @ B_MU.T
P_W = np.eye(P) - B_W @ B_W.T
J_MU, J_W = J[:, :P], J[:, P:]
GAIN = np.vstack((P_MU @ J_MU.T, P_W @ J_W.T))
V_OMIT = J @ np.block([
    [P_MU, np.zeros((P, P))],
    [np.zeros((P, P)), P_W],
]) @ J.T
V_OMIT = 0.5 * (V_OMIT + V_OMIT.T) + 1e-6 * np.eye(len(J))


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


def silu(x):
    return x * sigmoid(x)


def parameters_from_z(z_mu, z_w):
    mu = MU0 + z_mu @ L_MU.T
    log_omega = LOG_OMEGA0 + z_w @ L_W.T
    mu[..., HELD], log_omega[..., HELD] = MU0[HELD], LOG_OMEGA0[HELD]
    return mu, log_omega


def population_parameters(c_mu, c_w):
    return parameters_from_z(c_mu @ B_MU.T, c_w @ B_W.T)


def patient_residuals(seed=20260906):
    z = np.random.default_rng(seed).normal(size=(N_PATIENTS, P))
    return z @ L_R.T


def dense_network(path, x):
    with np.load(path) as net:
        x = ((x - net["x_mean"]) / net["x_sd"]).astype(np.float32)
        layers, i = [], 0
        while f"W{i}" in net:
            layers.append((net[f"W{i}"], net[f"b{i}"]))
            i += 1
        for W, b in layers[:-1]:
            channel = x @ W + b
            x = silu(channel) if str(net["activation"]) == "silu" else np.tanh(channel)
        channel = (x @ layers[-1][0] + layers[-1][1]) * net["y_sd"] + net["y_mean"]
        return channel, {name: net[name] for name in net.files}


def eligibility_probability(vartheta):
    score, net = dense_network(
        ARTIFACTS / "emulator_diagnosis_screen.npz", vartheta
    )
    return sigmoid(float(net["calibration_slope"]) * score[:, 0]
                   + float(net["calibration_intercept"]))


def emulator(vartheta):
    with np.load(ARTIFACTS / "emulator_shared.npz") as net:
        x = ((vartheta - net["x_mean"]) / net["x_sd"]).astype(np.float32)
        i = 0
        while f"trunk_W{i}" in net:
            x = silu(x @ net[f"trunk_W{i}"] + net[f"trunk_b{i}"])
            i += 1

        outputs = []
        for arm in range(4):
            h, i = x, 0
            while f"head_W{arm}_{i + 1}" in net:
                h = silu(h @ net[f"head_W{arm}_{i}"] + net[f"head_b{arm}_{i}"])
                i += 1
            channel = (h @ net[f"head_W{arm}_{i}"] + net[f"head_b{arm}_{i}"])
            channel = channel * net[f"y_sd_{arm}"] + net[f"y_mean_{arm}"]
            observable = net[f"observable_{arm}"]
            y = np.exp(channel)
            logit = np.isin(observable, net["logit_outputs"])
            asinh = np.isin(observable, net["asinh_outputs"])
            y[:, logit] = sigmoid(channel[:, logit])
            y[:, asinh] = float(net["growth_scale"]) * np.sinh(channel[:, asinh])
            outputs.append(y)
    return np.concatenate(outputs, axis=1)


def outputs_from_z(z_mu, z_w, eps, uniforms):
    mu, log_omega = parameters_from_z(z_mu, z_w)
    patients = mu + np.exp(log_omega) * eps
    weights = eligibility_probability(patients)
    indices = np.searchsorted(np.cumsum(weights), uniforms * weights.sum())
    return emulator(patients), np.minimum(indices, len(patients) - 1)


def transform_statistics(x, statistics):
    out = []
    for column, statistic in zip(x.T, statistics):
        transform = statistic["transform"]
        if transform == "log":
            column = np.log(column)
        elif transform == "logit":
            column = np.clip(column, 1e-6, 1 - 1e-6)
            column = np.log(column / (1 - column))
        elif transform == "asinh":
            column = np.arcsinh(column)
        out.append(column)
    return np.stack(out, axis=1)


def apply_statistics(y, indices, statistics):
    columns = []
    for statistic in statistics:
        x = y[indices, statistic["observable"]]
        kind = statistic["type"]
        if kind == "mean":
            value = x.mean(1)
        elif kind == "mean_log":
            value = np.log(x).mean(1)
        elif kind == "sd":
            value = x.std(1, ddof=1)
        elif kind == "sd_log":
            value = np.log(x).std(1, ddof=1)
        elif kind == "se":
            value = x.std(1, ddof=1) / np.sqrt(x.shape[1])
        elif kind == "median":
            value = np.quantile(x, 0.5, axis=1)
        elif kind == "quantile":
            value = np.quantile(x, statistic["q"], axis=1)
        elif kind == "iqr":
            value = np.quantile(x, 0.75, axis=1) - np.quantile(x, 0.25, axis=1)
        else:
            raise ValueError(f"unknown statistic: {kind}")
        columns.append(value)
    return transform_statistics(np.stack(columns, axis=1), statistics)


def synthetic_moments(c_mu, c_w):
    mu, log_omega = population_parameters(c_mu, c_w)
    patients = mu + np.exp(log_omega) * FIT_EPS
    y, weights = emulator(patients), eligibility_probability(patients)
    cumulative, total = np.cumsum(weights), max(weights.sum(), np.finfo(float).tiny)
    means, covariances = [], []
    for cohort, uniforms in zip(DATA, FIT_UNIFORMS):
        indices = np.searchsorted(cumulative, uniforms * total, side="right")
        values = apply_statistics(y, np.minimum(indices, len(y) - 1), cohort["statistics"])
        mean = values.mean(0)
        covariance = np.atleast_2d(np.cov(values, rowvar=False))
        scale = max(np.diag(covariance).mean(), 1.0)
        means.append(mean)
        covariances.append(covariance + 1e-6 * scale * np.eye(len(mean)))

    size = sum(len(mean) for mean in means)
    covariance, start = np.zeros((size, size)), 0
    for block in covariances:
        stop = start + len(block)
        covariance[start:stop, start:stop] = block
        start = stop
    return np.concatenate(means), covariance


def recover(c_mu, c_w, rng):
    """Draw omitted coordinates conditional on data under the linear approximation."""
    mean, covariance = synthetic_moments(c_mu, c_w)
    u = rng.normal(size=2 * P)
    omitted = np.concatenate((P_MU @ u[:P], P_W @ u[P:]))
    noise = rng.multivariate_normal(np.zeros(len(mean)), covariance)
    correction = GAIN @ np.linalg.solve(
        covariance + V_OMIT, OBSERVED - mean - J @ omitted - noise
    )
    full = np.concatenate((B_MU @ c_mu, B_W @ c_w)) + omitted + correction
    return full[:P], full[P:]
