"""Illustrate patient variability and cohort sampling variability.

This illustration uses the exact benchmark ODE and a fixed reference population.
Cohorts are sampled with replacement from a simulated patient bank.
The illustration does not use fitted populations or inference results.
"""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

from small_benchmark import draw_patients, initial_state, load_design
from small_model import PARAMETER_NAMES, simulate
from tools.plot_style import apply_style, save_figure, SLATE, OCHRE


def main(output_dir='output/previews'):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    settings = json.loads(Path('config/cohort_variability.json').read_text())
    seed, patients, replicates = (settings[k] for k in ('seed', 'patients', 'replicates'))
    rng = np.random.default_rng(seed)
    design = load_design()
    theta = draw_patients(design, 'reference', patients, rng)
    times = np.linspace(0, settings['day'], 121)
    cache = out / 'cohort_variability_demo.npz'
    if cache.exists():
        with np.load(cache) as data:
            assert np.array_equal(data['theta'], theta)
            assert np.array_equal(data['times'], times)
            tumor = data['tumor']
    else:
        tumor = np.array([
            np.log10(1 + simulate(dict(zip(PARAMETER_NAMES, values)),
                                 initial_state(design), times)[:, 1])
            for values in theta
        ])
        np.savez_compressed(cache, theta=theta, times=times, tumor=tumor)
    means = {n: tumor[rng.integers(patients, size=(replicates, n)), -1].mean(axis=1)
             for n in settings['cohort_sizes']}
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    fig.subplots_adjust(left=.09, right=.98, bottom=.19, top=.88, wspace=.35)
    a, b = axes
    for i in range(settings['shown_patients']):
        a.plot(times, tumor[i], color=SLATE, alpha=.35, lw=.7)
    a.set(xlabel='Day', ylabel=r'$\log_{10}(1 + \mathrm{tumor\ cells})$', xlim=(0, settings['day']))
    a.set_title('A   Patient trajectories', loc='left', pad=8)
    grid = np.linspace(min(v.min() for v in means.values())-.05,
                       max(v.max() for v in means.values())+.05, 500)
    stats = {}
    for n, color in zip(settings['cohort_sizes'], (OCHRE, SLATE)):
        values = means[n]
        density = gaussian_kde(values)(grid)
        b.plot(grid, density, color=color, lw=2,
               label=f'n = {n}')
        stats[n] = {'cohort_mean_sd': float(values.std(ddof=1)),
                    'cohort_mean_variance': float(values.var(ddof=1))}
    b.set(xlabel=f"Cohort mean at day {settings['day']}",
          ylabel='Density', ylim=(0, None))
    b.set_title('B   Cohort means', loc='left', pad=8)
    b.legend(loc='upper left', fontsize=9)
    save_figure(fig, out / 'cohort_variability_demo.pdf')
    (out / 'cohort_variability_demo.json').write_text(json.dumps({
        'seed': seed, 'patients': patients, 'replicates_per_size': replicates,
        'population': 'reference', 'scenario': 'untreated', 'day': settings['day'],
        'sampling': 'with replacement from finite patient bank', 'summaries': stats,
    }, indent=2)+'\n')
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
