"""Generate and verify a full-prior PDAC synthetic-summary predictive baseline."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from tools import pdac_numpy as post

ROOT = Path(__file__).resolve().parents[1]
CONFIG = 'config/pdac_prior_predictive.json'


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs():
    paths = [CONFIG, 'tools/pdac_prior_predictive.py', 'tools/pdac_numpy.py',
             'calibration_data.py', 'data/calibration_targets.csv',
             *('artifacts/'+name for name in ('prior.npz', 'emulator_shared.npz',
               'emulator_diagnosis_screen.npz', 'reduced_random_numbers.npz', 'reduction_basis.npz'))]
    return {p: sha256(ROOT / p) for p in paths}


def prior_moments(z_mu, z_w):
    mu, log_width = post.parameters_from_z(z_mu, z_w)
    patients = mu + np.exp(log_width)*post.FIT_EPS
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        outputs = post.emulator(patients)
        weights = post.eligibility_probability(patients)
        if not np.isfinite(outputs).all() or not np.isfinite(weights).all() or weights.sum() <= 0:
            raise ValueError('Invalid prior-predictive patient bank')
        cumulative = np.cumsum(weights)
        means, variances = [], []
        for cohort, uniforms in zip(post.DATA, post.FIT_UNIFORMS):
            indices = np.minimum(np.searchsorted(cumulative, uniforms*weights.sum(), side='right'), len(patients)-1)
            values = post.apply_statistics(outputs, indices, cohort['statistics'])
            if not np.isfinite(values).all():
                raise ValueError('Nonfinite prior-predictive cohort summary')
            variance = values.var(axis=0, ddof=1)
            jitter = 1e-6*max(variance.mean(), 1)
            means.extend(values.mean(axis=0))
            variances.extend(variance+jitter)
    ess = weights.sum()**2/np.sum(weights**2)
    return np.asarray(means), np.asarray(variances), ess


def generate():
    settings = json.loads((ROOT / CONFIG).read_text())
    archive, metadata = (ROOT / settings[k] for k in ('moments', 'metadata'))
    if archive.exists() or metadata.exists():
        raise FileExistsError('Prior-predictive artifacts already exist; refusing to overwrite')
    sources = inputs()
    coordinates = np.random.default_rng(settings['population_seed']).normal(size=(settings['populations'], 2, post.P))
    values = []
    for i, (z_mu, z_w) in enumerate(coordinates, 1):
        try:
            values.append(prior_moments(z_mu, z_w))
        except (ValueError, FloatingPointError) as exc:
            raise RuntimeError(f'Prior draw {i} failed; no draws were discarded') from exc
        if i % 32 == 0:
            print(f'Prior populations {i}/{len(coordinates)}', flush=True)
    means, variances, ess = map(np.asarray, zip(*values))
    assert inputs() == sources, 'Inputs changed during generation'
    archive.parent.mkdir(parents=True, exist_ok=True)
    with archive.open('xb') as stream:
        np.savez_compressed(stream, means=means, variances=variances, ess=ess, coordinates=coordinates)
    metadata.write_text(json.dumps({'source_sha256': sources, 'moments_sha256': sha256(archive),
                                   'settings': settings}, indent=2, sort_keys=True)+'\n')


def predictive_intervals(means, variances, draws, seed):
    rng = np.random.default_rng(seed)
    samples = means[:, :, None]+np.sqrt(variances[:, :, None])*rng.normal(size=(*means.shape, draws))
    if not np.isfinite(samples).all():
        raise ValueError('Nonfinite synthetic predictive draws')
    pooled = samples.transpose(1, 0, 2).reshape(means.shape[1], -1)
    return np.quantile(pooled, [.05, .5, .95], axis=1).T


def analyze():
    # Import here to avoid a cycle with the combined plotting function.
    from tools.plot_pdac_application import application_data
    settings = json.loads((ROOT / CONFIG).read_text())
    archive, metadata_path = (ROOT / settings[k] for k in ('moments', 'metadata'))
    metadata = json.loads(metadata_path.read_text())
    sources = inputs()
    assert sources == metadata['source_sha256'], 'Changed prior-predictive inputs'
    assert sha256(archive) == metadata['moments_sha256'], 'Changed prior-predictive moments'
    with np.load(archive) as data:
        means, variances, ess = data['means'], data['variances'], data['ess']
        expected = np.random.default_rng(settings['population_seed']).normal(size=(settings['populations'], 2, post.P))
        np.testing.assert_array_equal(data['coordinates'], expected)
    rows, observed, low, high, _, _, _, _, posterior_paths = application_data()
    assert means.shape == variances.shape == (settings['populations'], len(rows))
    assert np.isfinite(means).all() and np.isfinite(variances).all() and np.all(variances > 0)
    pmeans, pvars = [], []
    for path in posterior_paths:
        sources[str(path.relative_to(ROOT))] = sha256(path)
        with np.load(path) as data:
            pmeans.extend(data['long_ppc_means'])
            pvars.extend(data['long_ppc_variances'])
    pmeans, pvars = np.asarray(pmeans), np.asarray(pvars)
    draws = settings['predictive_draws_per_population']
    prior = predictive_intervals(means, variances, draws, settings['prior_predictive_seed'])
    posterior = predictive_intervals(pmeans, pvars, draws, settings['posterior_predictive_seed'])
    np.testing.assert_allclose(posterior[:, 0], low, rtol=0, atol=1e-12)
    np.testing.assert_allclose(posterior[:, 2], high, rtol=0, atol=1e-12)
    # Compare independent halves of the population draws on the displayed targets.
    halves = [predictive_intervals(m, v, draws, settings['prior_predictive_seed']+2+i)
              for i, (m, v) in enumerate(zip(np.array_split(means, 2), np.array_split(variances, 2)))]
    targets = []
    for target in settings['targets']:
        matches = [i for i, row in enumerate(rows) if row['target_id'] == target and row['type'] == 'mean']
        assert len(matches) == 1
        j = matches[0]
        shift = np.max(np.abs(halves[0][j, [0, 2]]-halves[1][j, [0, 2]]))/(prior[j, 2]-prior[j, 0])
        targets.append({'target': target, 'observed': float(observed[j]),
                        'prior': prior[j].tolist(), 'posterior': posterior[j].tolist(),
                        'half_endpoint_shift_fraction': float(shift)})
    for path in (archive, metadata_path, ROOT / 'manuscript/pdac_fitting.json', ROOT / 'artifacts/pdac_long_analysis/summary.json'):
        sources[str(path.relative_to(ROOT))] = sha256(path)
    return {'settings': settings, 'patient_bank': len(post.FIT_EPS),
            'bootstrap_cohorts': [len(x) for x in post.FIT_UNIFORMS],
            'posterior_populations': len(pmeans), 'targets': targets,
            'maximum_half_endpoint_shift_fraction': max(x['half_endpoint_shift_fraction'] for x in targets),
            'patient_bank_ess_min_median_max': np.quantile(ess, [0, .5, 1]).tolist(),
            'source_sha256': sources}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--generate', action='store_true')
    args = parser.parse_args()
    if args.generate:
        generate()
    print(json.dumps(analyze(), indent=2))
