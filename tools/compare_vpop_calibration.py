"""Evaluate posterior-mean population calibration summaries with the release emulator.

This measures descriptive agreement with observed summaries, not the Bayesian
synthetic-likelihood objective. Two independent patient banks assess sensitivity
of the reported mean summaries to prediction Monte Carlo.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from small_benchmark import standardized_population_parameters
from small_emulator import load, predict
from small_vpop import calibration_statistics

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evaluate(index, *, draws=200, patients=2000, seeds=(2026092901, 2026092902)):
    base = ROOT / 'artifacts/small_model'
    emulator_path = base / 'emulator_original.npz'
    corpus_path = base / 'benchmark.json'
    fit_path = base / 'fits' / f'finite_{index:03d}.npz'
    corpus = json.loads(corpus_path.read_text())['corpora'][index]
    with np.load(fit_path) as fit:
        count = min(draws, len(fit['z_mu']))
        indices = np.linspace(0, len(fit['z_mu']) - 1, count, dtype=int)
        centers, widths = fit['z_mu'][indices], fit['z_w'][indices]
    emulator = load(emulator_path)
    prediction = jax.jit(lambda x: predict(emulator, x))
    banks = [np.random.default_rng(seed).normal(size=(patients, centers.shape[1]))
             for seed in seeds]
    summaries = []
    for noise in banks:
        values = []
        for center, width in zip(centers, widths):
            mu, omega = standardized_population_parameters(center, width)
            outputs = np.asarray(prediction(jnp.asarray(mu + omega * noise)))
            values.append(calibration_statistics(outputs, corpus['cohorts']))
        summaries.append(np.asarray(values))
    summaries = np.asarray(summaries)
    bank_means = summaries.mean(axis=1)
    mean = bank_means.mean(axis=0)
    target = np.array([x['value'] for c in corpus['cohorts'] for x in c['statistics']])
    sources = [emulator_path, corpus_path, fit_path, Path(__file__),
               ROOT/'small_benchmark.py', ROOT/'small_emulator.py', ROOT/'small_vpop.py']
    return {
        'corpus_index': index, 'truth': corpus['truth'], 'n': corpus['n'],
        'evaluation': 'emulator posterior mean of population summaries',
        'posterior_draws': count, 'patients_per_bank': patients, 'patient_seeds': seeds,
        'target': target.tolist(), 'posterior_mean_calibration': mean.tolist(),
        'bank_mean_calibration': bank_means.tolist(),
        'rmse': float(np.sqrt(np.mean((mean-target)**2))),
        'bank_rmses': np.sqrt(np.mean((bank_means-target)**2,axis=1)).tolist(),
        'maximum_bank_mean_difference': float(np.max(np.abs(bank_means[0]-bank_means[1]))),
        'source_sha256': {str(p.relative_to(ROOT)):digest(p) for p in sources},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path,
                        default=ROOT/'artifacts/small_model/vpop_calibration')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index in [*range(30), *range(90,110)]:
        path = args.output_dir/f'bayes_{index:03d}.json'
        if path.exists():
            old=json.loads(path.read_text())
            if not all(digest(ROOT/p)==h for p,h in old['source_sha256'].items()):
                raise ValueError(f'Stale calibration report: {path}')
            continue
        result=evaluate(index)
        path.write_text(json.dumps(result,indent=2)+'\n')
        print(f'calibration {index}: RMSE {result["rmse"]:.4f}',flush=True)


if __name__ == '__main__':
    main()
