"""Plot PDAC calibration, prior updates, and uncertainty in patient quantiles."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from tools.plot_pdac_application import application_data
from tools.pdac_prior_predictive import analyze
from tools.plot_style import apply_style, save_figure, SLATE, OCHRE, RUST, PALE

ROOT = Path(__file__).resolve().parents[1]


def main(output_path=None):
    report = analyze()
    rows, observed, low, high, center, sd, inside, outputs, _ = application_data()
    apply_style()
    fig = plt.figure(figsize=(9, 9.3))
    grid = fig.add_gridspec(3, 3, height_ratios=[1.25, .75, 1],
                          left=.14, right=.98, bottom=.075, top=.95,
                          hspace=.72, wspace=.38)
    ax = fig.add_subplot(grid[0, :])
    groups = [('baseline_no_treatment', 'Baseline'),
              ('clinical_progression', 'Growth'),
              ('gvax_neoadjuvant', 'GVAX'),
              ('gvax_nivo_neoadjuvant', 'GVAX + nivolumab')]
    order = np.array([i for key, _ in groups for i, r in enumerate(rows) if r['scenario'] == key])
    x = np.arange(len(rows))
    ax.vlines(x, ((low-center)/sd)[order], ((high-center)/sd)[order], color=PALE, lw=2.2)
    z, ok = ((observed-center)/sd)[order], inside[order]
    ax.scatter(x[ok], z[ok], color=SLATE, s=13, zorder=3)
    ax.scatter(x[~ok], z[~ok], color=RUST, marker='D', s=19, zorder=3)
    ax.axhline(0, color='.5', lw=.8, ls='--')
    ticks, labels, start = [], [], 0
    for key, label in groups:
        count = sum(r['scenario'] == key for r in rows)
        if start:
            ax.axvline(start-.5, color='.85', lw=.8)
        ticks.append(start+(count-1)/2)
        labels.append(label)
        start += count
    ax.set(xticks=ticks, xticklabels=labels, xlim=(-1, len(rows)),
           ylabel='Difference from predictive mean\n(predictive SD)')
    ax.set_title('A  Cohort calibration', loc='left', fontsize=12)
    ax.tick_params(axis='x', labelsize=10)
    ax.legend(handles=[
        Line2D([], [], color=PALE, lw=3, label='90% posterior predictive interval'),
        Line2D([], [], color=SLATE, marker='o', ls='', label='Observed: inside'),
        Line2D([], [], color=RUST, marker='D', ls='', label='Observed: outside'),
    ], loc='upper center', bbox_to_anchor=(.5, -.17), ncol=3, fontsize=8)

    titles = ('B  Collagen fraction', 'C  CD8/Treg ratio', 'D  Tumor growth')
    xlabels = ('logit(cohort mean)', 'asinh(cohort mean)', 'Cohort mean (cm/year)')
    for col, (item, title, xlabel) in enumerate(zip(report['targets'], titles, xlabels)):
        a = fig.add_subplot(grid[1, col])
        for y, (name, color) in enumerate((('posterior', SLATE), ('prior', OCHRE))):
            lo, med, hi = item[name]
            a.plot([lo, hi], [y, y], color=color, lw=2)
            a.plot(med, y, 'o', color=color, ms=4.5)
        a.axvline(item['observed'], color='.25', ls='--', lw=1)
        a.set(xlabel=xlabel, ylim=(-.5, 1.5), yticks=[0, 1])
        a.set_yticklabels(['Posterior', 'Prior'] if col == 0 else [])
        a.set_title(title, loc='left', fontsize=11)
        a.spines['left'].set_visible(False)
        a.tick_params(axis='y', length=0)
        a.tick_params(axis='x', labelsize=9)
        a.xaxis.label.set_size(10)

    bx = fig.add_subplot(grid[2, :])
    quantiles = outputs[:, :, [5, 13, 21]].reshape(-1, 3)
    assert np.all(np.diff(quantiles, axis=1) >= 0)
    lower, median, upper = np.quantile(quantiles, [.05, .5, .95], axis=0)
    bx.errorbar(median, np.arange(3), xerr=[median-lower, upper-median], fmt='o',
                color=SLATE, capsize=4, lw=2, ms=5)
    bx.set(yticks=np.arange(3), yticklabels=['10th percentile', 'Median', '90th percentile'],
           xlabel='Baseline collagen fraction', ylabel='Patient quantile', xlim=(0, None), ylim=(3.05, -.7))
    bx.annotate('', xy=(median[0], 2.5), xytext=(median[2], 2.5),
                arrowprops={'arrowstyle': '<->', 'color': '.4'})
    bx.text((median[0]+median[2])/2, 2.7, '10th–90th percentile range among patients',
            ha='center', va='center', fontsize=9)
    bx.set_title('E  Patient variation and uncertainty', loc='left', fontsize=12)
    bx.legend(handles=[Line2D([], [], color=SLATE, marker='o',
                             label='Posterior median and 90% credible interval')],
              loc='upper left', fontsize=8)
    bx.grid(axis='x', alpha=.15)
    save_figure(fig, Path(output_path) if output_path is not None else ROOT / 'output/pdac_inference_uncertainty.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
