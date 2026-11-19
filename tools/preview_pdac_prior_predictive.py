"""Preview prior and archived posterior predictive PDAC cohort summaries."""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from tools import pdac_numpy as post
from tools.plot_pdac_application import application_data
from tools.plot_style import apply_style, save_figure, SLATE, OCHRE

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261119
POPULATIONS = 256
PREDICTIVE_DRAWS = 100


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


def main():
    out = ROOT / 'output/previews'
    out.mkdir(parents=True, exist_ok=True)
    source_paths = [ROOT / 'artifacts' / name for name in (
        'prior.npz', 'emulator_shared.npz', 'emulator_diagnosis_screen.npz',
        'reduced_random_numbers.npz', 'reduction_basis.npz')]
    source_paths += [ROOT / p for p in ('data/calibration_targets.csv', 'tools/pdac_numpy.py',
                                      'calibration_data.py', 'tools/preview_pdac_prior_predictive.py')]
    sources = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    rows, observed, _, _, _, _, _, _, archives = application_data()
    fingerprint = json.dumps({'sources': sources, 'seed': SEED, 'populations': POPULATIONS}, sort_keys=True)
    cache = out / 'pdac_prior_predictive.npz'
    if cache.exists():
        with np.load(cache) as data:
            assert str(data['fingerprint']) == fingerprint, 'Changed preview inputs; use a fresh output cache'
            means, variances, ess = data['means'], data['variances'], data['ess']
    else:
        rng = np.random.default_rng(SEED)
        coordinates = rng.normal(size=(POPULATIONS, 2, post.P))
        moments = []
        for i, (z_mu, z_w) in enumerate(coordinates, 1):
            try:
                moments.append(prior_moments(z_mu, z_w))
            except (ValueError, FloatingPointError) as exc:
                raise RuntimeError(f'Prior draw {i} failed; no populations were discarded') from exc
            if i % 32 == 0:
                print(f'Prior populations {i}/{POPULATIONS}', flush=True)
        means, variances, ess = map(np.asarray, zip(*moments))
        np.savez_compressed(cache, means=means, variances=variances, ess=ess,
                            coordinates=coordinates, fingerprint=fingerprint)
    posterior_means, posterior_variances = [], []
    for path in archives:
        sources[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path) as data:
            posterior_means.extend(data['long_ppc_means'])
            posterior_variances.extend(data['long_ppc_variances'])

    def predictive(m, v, seed):
        m, v = np.asarray(m), np.asarray(v)
        rng = np.random.default_rng(seed)
        samples = m[:, :, None]+np.sqrt(v[:, :, None])*rng.normal(size=(*m.shape, PREDICTIVE_DRAWS))
        assert np.isfinite(samples).all()
        return samples.transpose(1, 0, 2).reshape(len(rows), -1)

    prior = predictive(means, variances, SEED+1)
    posterior = predictive(posterior_means, posterior_variances, 20260828)
    targets = (
        ('collagen1_protein_level', 'Collagen fraction', 'logit(cohort mean)'),
        ('cd8_treg_ratio_golesworthy2022', 'CD8/Treg ratio', 'asinh(cohort mean)'),
        ('tumor_diameter_growth_cm_per_year', 'Tumor growth', 'Cohort mean (cm/year)'),
    )
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(8.5, 2.6))
    fig.subplots_adjust(left=.10, right=.98, bottom=.24, top=.83, wspace=.35)
    plotted = []
    for ax, (target, title, xlabel) in zip(axes, targets):
        matches = [i for i, r in enumerate(rows) if r['target_id'] == target and r['type'] == 'mean']
        assert len(matches) == 1
        j = matches[0]
        item = {'target': target, 'observed': float(observed[j])}
        for y, (name, samples, color) in enumerate((('Posterior', posterior, SLATE), ('Prior', prior, OCHRE))):
            lo, med, hi = np.quantile(samples[j], [.05, .5, .95])
            ax.plot([lo, hi], [y, y], color=color, lw=2.2)
            ax.plot(med, y, 'o', color=color, ms=5)
            item[name.lower()] = [float(lo), float(med), float(hi)]
        ax.axvline(observed[j], color='.25', ls='--', lw=1)
        ax.set(title=title, xlabel=xlabel, ylim=(-.55, 1.55), yticks=[0, 1])
        ax.set_yticklabels(['Posterior', 'Prior'] if ax is axes[0] else [])
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y', length=0)
        plotted.append(item)
    save_figure(fig, out / 'pdac_prior_posterior_predictive.pdf')
    plt.close(fig)
    report = {'prior_populations': POPULATIONS, 'patient_bank': len(post.FIT_EPS),
              'seed': SEED, 'predictive_draws_per_population': PREDICTIVE_DRAWS,
              'posterior_populations': len(posterior_means),
              'prior_method': 'Full population-prior draws, diagnosis weighting, original cohort sizes; Gaussian synthetic-summary approximation',
              'posterior_method': 'Archived reduced-fit predictive means and variances including omitted-coordinate correction',
              'patient_bank_ess_min_median_max': list(map(float, np.quantile(ess, [0, .5, 1]))),
              'targets': plotted, 'source_sha256': sources}
    (out / 'pdac_prior_posterior_predictive.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'source_sha256'}, indent=2))


if __name__ == '__main__':
    main()
