"""Analyze saved eligibility pilots without refitting.

Reports latent log-parameter recovery and transfer to the unselected population.
For the unweighted fit, transfer means using its fitted Gaussian as an estimate
of the pre-selection population. This explicitly tests that interpretation;
the original fit only saw eligible-cohort summaries.
Reference predictions use independent ODE patients; posterior predictions use
the emulator unless --exact-predictions is set. Also reports an emulator
reference on the same truth patients.
CPU/GPU runs of the same corpus are computational checks, not data replicates.
"""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

import numpy as np

from small_benchmark import (draw_patients, load_design, population_parameters,
                             standardized_population_parameters)
from small_emulator import DEFAULT_PATH, load
from small_model import PARAMETER_NAMES
from tools.check_small_eligibility import predictions


def exact_prediction(task):
    from small_benchmark import functionals_from_patients
    design, mu, width, noise = task
    return list(functionals_from_patients(design, np.exp(mu + width * noise)).values())


def describe(values, truth):
    lo, hi = np.quantile(values, [.05, .95], axis=0)
    mean = values.mean(axis=0)
    return dict(mean=mean.tolist(), lower90=lo.tolist(), upper90=hi.tolist(),
                error=(mean - truth).tolist(),
                contains_truth=((lo <= truth) & (truth <= hi)).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fits', nargs='+', type=Path)
    parser.add_argument('--draws', type=int, default=200)
    parser.add_argument('--patients', type=int, default=4000)
    parser.add_argument('--truth-patients', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=73192)
    parser.add_argument('--exact-predictions', action='store_true',
                        help='Use ODE solves for saved posterior draws; does not refit')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--emulator', type=Path, default=DEFAULT_PATH)
    parser.add_argument('--reference-report', type=Path,
                        help='Reuse a matching exact population reference from a previous analysis')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    if min(args.draws, args.patients, args.truth_patients) < 2:
        parser.error('draw and patient counts must be at least two')
    if args.output.exists():
        parser.error('output already exists; choose a new path')
    design, emulator = load_design(), load(args.emulator)
    emulator_hash = hashlib.sha256(args.emulator.read_bytes()).hexdigest()
    settings = [json.loads((folder / 'settings.json').read_text()) for folder in args.fits]
    if any(s.get('emulator_sha256', emulator_hash) != emulator_hash for s in settings):
        parser.error('emulator differs from fitting checkpoint; select the matching --emulator')
    if len({s['truth'] for s in settings}) != 1:
        parser.error('fit directories must share the same generating population')
    truth_name = settings[0]['truth']
    mu_truth, width_truth = population_parameters(design, truth_name)
    theta = draw_patients(design, truth_name, args.truth_patients,
                          np.random.default_rng(args.seed))
    if args.reference_report:
        previous = json.loads(args.reference_report.read_text())
        if (previous['settings']['seed'] != args.seed or
            previous['settings']['truth_patients'] != args.truth_patients or
            not np.allclose(previous['mu_truth'], mu_truth) or
            not np.allclose(previous['width_truth'], width_truth)):
            parser.error('reference population or Monte Carlo settings differ')
        truth = np.asarray(previous['unselected_truth'])
        print('Reusing exact population reference', args.reference_report, flush=True)
    else:
        print('Calculating independent ODE reference for the unselected population', flush=True)
        truth = np.asarray(predictions(design, emulator, theta, True))
    result = dict(parameter_names=PARAMETER_NAMES, emulator_sha256=emulator_hash,
                  functional_names=[s['id'] for s in design['primary_population_functionals']],
                  mu_truth=mu_truth.tolist(), width_truth=width_truth.tolist(),
                  unselected_truth=truth.tolist(),
                  emulator_truth=predictions(design, emulator, theta, False),
                  settings={k: str(v) if isinstance(v, Path) else v
                            for k, v in vars(args).items() if k != 'fits'}, fits={})
    pool = (ProcessPoolExecutor(max_workers=args.workers,
            mp_context=multiprocessing.get_context('spawn'))
            if args.exact_predictions else None)
    for folder in args.fits:
        groups = {}
        for path in sorted(folder.glob('*.npz')):
            replicate, variant, ensemble = path.stem.split('_', 2)
            if variant not in ('weighted', 'unweighted') or not ensemble.isdigit():
                continue
            with np.load(path) as data:
                z_mu, z_w = data['z_mu'], data['z_w']
            mu, width = standardized_population_parameters(z_mu, z_w)
            if args.draws > mu.shape[1]:
                parser.error('draws must not exceed retained iterations')
            rng = np.random.default_rng(args.seed + 100 + int(ensemble))
            noise = rng.normal(size=(args.patients, 8))
            values = []
            tasks = []
            for step in np.linspace(0, mu.shape[1] - 1, args.draws, dtype=int):
                walker = rng.integers(mu.shape[0])
                if args.exact_predictions:
                    tasks.append((design, mu[walker, step], width[walker, step], noise))
                else:
                    patients = np.exp(mu[walker, step] + width[walker, step] * noise)
                    values.append(predictions(design, emulator, patients, False))
            if pool is not None:
                for i, value in enumerate(pool.map(exact_prediction, tasks), 1):
                    values.append(value)
                    if i % 10 == 0 or i == len(tasks):
                        print(folder.name, path.stem, f'ODE draws {i}/{len(tasks)}', flush=True)
                checkpoint = args.output.parent / (args.output.stem + '_draws')
                checkpoint.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(checkpoint / f'{folder.name}_{path.stem}.npz',
                                    predictions=np.asarray(values))
            groups.setdefault((replicate, variant), []).append(
                (mu.reshape(-1, 8), width.reshape(-1, 8), np.asarray(values)))
            print('Evaluated', folder.name, path.stem, flush=True)
        fit_result = {}
        for (replicate, variant), ensembles in groups.items():
            mu, width, values = [np.concatenate([e[i] for e in ensembles]) for i in range(3)]
            scale = np.maximum(values.std(axis=0), 1e-12)
            fit_result[f'{replicate}_{variant}'] = dict(
                log_parameter_center=describe(mu, mu_truth),
                log_parameter_width=describe(width, width_truth),
                unselected_predictions=describe(values, truth),
                ensemble_prediction_means=[e[2].mean(axis=0).tolist() for e in ensembles],
                ensemble_mean_range_sd=(np.ptp([e[2].mean(axis=0) for e in ensembles], axis=0) / scale).tolist())
        result['fits'][str(folder)] = fit_result
    if pool is not None:
        pool.shutdown()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print('Saved', args.output, flush=True)


if __name__ == '__main__':
    main()
