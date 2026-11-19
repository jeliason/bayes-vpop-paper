"""Plot untreated trajectories from the first three prior-check populations."""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from small_benchmark import initial_state, load_design
from small_model import PARAMETER_NAMES, simulate
from tools.check_small_model_prior import draw_patients
from tools.plot_style import apply_style, save_figure, SLATE


def main(output_dir=None):
    root = Path(__file__).resolve().parents[1]
    design = load_design()
    settings = design['prior_predictive_check']
    count = settings['patients_per_population']
    # Retain the original prior-check draw sequence, without selecting on outcomes.
    theta = draw_patients(np.random.default_rng(settings['seed']),
                          settings['populations'], count)
    theta = theta.reshape(settings['populations'], count, -1)[:3]
    times = np.linspace(0, max(design['readout_days']), 161)
    tumor = np.array([
        [np.log10(1 + simulate(dict(zip(PARAMETER_NAMES, patient)),
                              initial_state(design), times)[:, 1])
         for patient in population]
        for population in theta
    ])
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.9), sharex=True, sharey=True)
    fig.subplots_adjust(left=.08, right=.99, bottom=.20, top=.86, wspace=.13)
    for i, ax in enumerate(axes):
        for values in tumor[i]:
            ax.plot(times, values, color=SLATE, alpha=.35, lw=.7)
        ax.set(xlabel='Day', xlim=(times[0], times[-1]))
        ax.set_title(f'Population {i+1}', fontsize=12, loc='left', pad=8)
    axes[0].set_ylabel(r'$\log_{10}(1 + \mathrm{tumor\ cells})$')
    out = Path(output_dir) if output_dir is not None else root / 'output'
    out.mkdir(parents=True, exist_ok=True)
    save_figure(fig, out / 'prior_population_trajectories.pdf')
    plt.close(fig)
    np.savez_compressed(out / 'prior_population_trajectories.npz',
                        theta=theta, times=times, tumor=tumor)
    (out / 'prior_population_trajectories.json').write_text(json.dumps({
        'seed': settings['seed'], 'prior_check_populations': settings['populations'],
        'displayed_population_indices': [0, 1, 2],
        'patients_per_population': count, 'scenario': 'untreated',
        'selection': 'first three draws in the original prior-predictive check',
        'simulation': 'original ODE',
    }, indent=2)+'\n')


if __name__ == '__main__':
    main()
