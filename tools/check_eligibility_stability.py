"""Post-fit stability of eligibility study quantities; no MCMC or ODE solves.

Reproduce the saved-transfer evaluation draws per ensemble, then compare
halves and leave-one-ensemble-out summaries. These are sensitivity checks, not
independent dataset replicates or formal MCSE estimates. Finite prediction-bank
noise remains part of the observed differences.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from small_benchmark import load_design, standardized_population_parameters
from small_emulator import DEFAULT_PATH, load
from tools.check_small_eligibility import predictions


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def describe(x, truth):
    lo, hi = np.quantile(x, [.05, .95], axis=0)
    return dict(mean=x.mean(0).tolist(), lower=lo.tolist(), upper=hi.tolist(),
                error=(x.mean(0) - truth).tolist(),
                covered=((lo <= truth) & (truth <= hi)).tolist())


def stability(ensembles, truth):
    x = np.stack(ensembles)  # ensemble, ordered evaluation draw, quantity
    half = x.shape[1] // 2
    flat = x.reshape(-1, x.shape[-1])
    scale = np.maximum(flat.std(0, ddof=1), 1e-12)
    subsets = {'all': flat, 'first_half': x[:, :half].reshape(-1, x.shape[-1]),
               'second_half': x[:, half:].reshape(-1, x.shape[-1])}
    for e in range(len(x)):
        subsets[f'omit_{e}'] = np.delete(x, e, axis=0).reshape(-1, x.shape[-1])
        subsets[f'ensemble_{e}'] = x[e]
    reports = {k: describe(v, truth) for k, v in subsets.items()}
    endpoints = np.asarray([[r['lower'], r['upper']] for k, r in reports.items()
                            if k.startswith('ensemble_')])
    return dict(subsets=reports, posterior_sd=scale.tolist(),
                ensemble_mean_range_sd=(np.ptp(x.mean(1), axis=0) / scale).tolist(),
                ensemble_endpoint_range_sd=(np.ptp(endpoints, axis=0) / scale).tolist(),
                pooled_half_mean_shift_sd=(abs(subsets['second_half'].mean(0)
                    - subsets['first_half'].mean(0)) / scale).tolist())


def analyze(folder, output):
    if output.exists():
        raise ValueError(f'Output exists: {output}')
    settings = json.loads((folder / 'settings.json').read_text())
    transfer = json.loads((folder / 'transfer.json').read_text())
    completion = json.loads((folder / 'complete.json').read_text())
    emulator_hash = digest(DEFAULT_PATH)
    if settings['emulator_sha256'] != emulator_hash or transfer['emulator_sha256'] != emulator_hash:
        raise ValueError('Emulator does not match the fitted/evaluated checkpoint')
    if completion['manifest']['files']['artifacts/small_model/emulator.npz'] != emulator_hash:
        raise ValueError('Completion manifest emulator differs')
    if transfer['settings']['exact_predictions']:
        raise ValueError('This checker reproduces emulated predictions only')
    design, emulator = load_design(), load()
    replicate = int(folder.name.split('_')[-1])
    original = next(iter(transfer['fits'].values()))
    results, sources = {}, {}
    for name in ('settings.json', 'transfer.json', 'complete.json'):
        sources[str(folder / name)] = digest(folder / name)
    for variant in ('weighted', 'unweighted'):
        full, eligible, growth = [], [], []
        paths = sorted(folder.glob(f'{replicate:03d}_{variant}_*.npz'))
        if len(paths) != settings['ensembles']:
            raise ValueError('Missing ensemble archive')
        for path in paths:
            ensemble = int(path.stem.split('_')[-1])
            sources[str(path)] = digest(path)
            with np.load(path, allow_pickle=False) as data:
                z_mu, z_w, selected = data['z_mu'], data['z_w'], data['predictions']
            ts = transfer['settings']
            rng = np.random.default_rng(ts['seed'] + 100 + ensemble)
            noise = rng.normal(size=(ts['patients'], 8))
            values = []
            for step in np.linspace(0, z_mu.shape[1] - 1, ts['draws'], dtype=int):
                walker = rng.integers(z_mu.shape[0])
                mu, width = standardized_population_parameters(z_mu[walker, step], z_w[walker, step])
                values.append(predictions(design, emulator, np.exp(mu + width * noise), False))
            values = np.asarray(values)
            baseline = original[f'{replicate:03d}_{variant}']
            np.testing.assert_allclose(values.mean(0), baseline['ensemble_prediction_means'][ensemble],
                                       rtol=2e-5, atol=2e-5)
            full.append(values)
            eligible.append(selected)
            # Every walker at every retained iteration, time-major ordering so
            # the split is temporal, never a split into walker identities.
            r2_mu = np.log(.18) + .4 * z_mu[:, :, 2]
            r2_width = .30 * np.exp(.35 * z_w[:, :, 2])
            growth.append(np.stack((r2_mu, r2_width), axis=-1).transpose(1, 0, 2).reshape(-1, 2))
            print('Evaluated', path.stem, flush=True)
        results[variant] = dict(
            full_population=stability(full, np.asarray(transfer['unselected_truth'])),
            eligible=stability(eligible, np.asarray(settings['truth_values'])),
            growth_parameters=stability(growth, np.array([transfer['mu_truth'][2], transfer['width_truth'][2]])))
        for target, key in (('full_population', 'unselected_predictions'), ('growth_parameters', 'log_parameter_center')):
            if target == 'full_population':
                baseline = original[f'{replicate:03d}_{variant}'][key]
                np.testing.assert_allclose(results[variant][target]['subsets']['all']['mean'], baseline['mean'], rtol=2e-5, atol=2e-5)
    sources[str(DEFAULT_PATH)] = emulator_hash
    for name in ('tools/check_eligibility_stability.py', 'tools/check_small_eligibility.py',
                 'small_emulator.py', 'small_benchmark.py', 'config/evaluation.json'):
        sources[name] = digest(name)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(replicate=replicate, functional_names=transfer['functional_names'],
        growth_parameter_names=['log_r2_center', 'r2_log_parameter_sd'], results=results,
        provenance=sources, caveat='Prediction sensitivity includes finite posterior-draw and patient-bank noise; not a formal MCSE.'), indent=2))


def aggregate(root, output):
    reports = [json.loads((root / f'replicate_{r:03d}.json').read_text()) for r in range(1, 21)]
    summary = {}
    for variant in ('weighted', 'unweighted'):
        summary[variant] = {}
        for target in ('eligible', 'full_population', 'growth_parameters'):
            items = [r['results'][variant][target] for r in reports]
            subsets = {}
            for name in items[0]['subsets']:
                values = [x['subsets'][name] for x in items]
                error = np.asarray([v['error'] for v in values])
                subsets[name] = dict(rmse=np.sqrt(np.mean(error**2, axis=0)).tolist(),
                    bias=error.mean(0).tolist(), coverage=np.mean([v['covered'] for v in values], axis=0).tolist())
            summary[variant][target] = dict(subsets=subsets,
                max_half_shift_sd=np.max([x['pooled_half_mean_shift_sd'] for x in items], axis=0).tolist(),
                median_half_shift_sd=np.median([x['pooled_half_mean_shift_sd'] for x in items], axis=0).tolist(),
                max_ensemble_mean_range_sd=np.max([x['ensemble_mean_range_sd'] for x in items], axis=0).tolist())
    if output.exists():
        raise ValueError(f'Output exists: {output}')
    output.write_text(json.dumps(dict(summary=summary, replicates=20,
        functional_names=reports[0]['functional_names'],
        sources={str(root / f'replicate_{r:03d}.json'): digest(root / f'replicate_{r:03d}.json') for r in range(1, 21)}), indent=2))
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--task', type=int, choices=range(4))
    parser.add_argument('--aggregate', action='store_true')
    args = parser.parse_args()
    if args.aggregate:
        aggregate(args.output, args.output / 'summary.json')
    elif args.task is not None:
        for r in range(1 + args.task * 5, 6 + args.task * 5):
            analyze(args.study / f'replicate_{r:03d}', args.output / f'replicate_{r:03d}.json')
    else:
        parser.error('Specify --task or --aggregate')


if __name__ == '__main__':
    main()
