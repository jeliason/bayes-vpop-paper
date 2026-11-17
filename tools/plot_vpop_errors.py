"""Plot individual-dataset errors for all matched VPop comparisons."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from tools.analyze_small_benchmark import LABELS
from tools.plot_style import apply_style, save_figure, SLATE, OCHRE, PLUM


def main(output_dir=None, stem='small_model_vpop_comparison_all'):
    root = Path(__file__).resolve().parents[1]
    groups = json.loads((root / 'artifacts/small_model/vpop_extended_comparison_matched.json').read_text())['groups']
    truths = json.loads((root / 'artifacts/small_model/benchmark.json').read_text())['truth_functionals']
    keys = ('reference', 'reference_middle', 'perturbed')
    methods = (('bayes', 'Bayesian inference', SLATE, 'o'),
               ('equal', 'Equal-weight selection', OCHRE, 's'),
               ('weighted', 'Prevalence-weighted selection', PLUM, '^'))
    apply_style()
    fig, axes = plt.subplots(4, 3, figsize=(8.5, 8.1), sharey='row')
    fig.subplots_adjust(left=.13, right=.985, top=.94, bottom=.10, hspace=.30, wspace=.15)
    for col, key in enumerate(keys):
        group = groups[key]
        # Align jitter by dataset across methods, so it carries no fitted value.
        jitter = np.random.default_rng(20261117 + col).uniform(-.11, .11, len(group['indices']))
        for row, (name, label) in enumerate(LABELS.items()):
            ax = axes[row, col]
            ax.axhline(0, color='.4', lw=.8, zorder=0)
            for x, (method, title, color, marker) in enumerate(methods):
                summary = group['recovery'][name][method]
                errors = np.asarray(summary['estimates']) - truths[group['truth']][name]
                np.testing.assert_allclose(errors.mean(), summary['bias'], atol=1e-12)
                np.testing.assert_allclose(np.sqrt(np.mean(errors**2)), summary['rmse'], atol=1e-12)
                ax.scatter(x+jitter, errors, color=color, marker=marker,
                           s=16, alpha=.7, linewidths=0, label=title)
            ax.set_xlim(-.4, 2.4)
            ax.set_xticks([0, 1, 2], ['Bayes', 'Equal', 'Weighted'] if row == 3 else [])
            ax.tick_params(axis='x', length=0)
            ax.grid(axis='y', alpha=.15)
            if col == 0:
                units = 'probability' if row == 3 else 'log tumor burden'
                ax.set_ylabel(f'{label}\nError ({units})', fontsize=10)
            if row == 0:
                title = 'Perturbed' if key == 'perturbed' else 'Reference'
                ax.set_title(f"{title}, n = {group['n']}", fontsize=12, pad=10)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=9,
               markerscale=1.3, bbox_to_anchor=(.5, .015))
    out = Path(output_dir) if output_dir is not None else root / 'output'
    out.mkdir(parents=True, exist_ok=True)
    save_figure(fig, out / f'{stem}.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
