"""Focused manuscript views of archived benchmark results."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from tools.plot_style import apply_style, save_figure, SLATE, OCHRE, PLUM, RUST, PALE, CONTRACTION

apply_style()
from matplotlib.colors import TwoSlopeNorm
import numpy as np

from tools.analyze_small_benchmark import LABELS, PARAMETER_NAMES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output'
BLUE = SLATE


def save(fig, name):
    save_figure(fig, OUT / name, dpi=220, bbox_inches='tight')
    plt.close(fig)


def recovery_panels(rows):
    rows = [r for r in rows if r['truth'] == 'reference' and r['method'] == 'finite']
    fig, axes = plt.subplots(3, 4, figsize=(9, 6.8), layout='constrained')
    fields = [('rmse', 'RMSE'), ('mean_interval_width', 'Mean interval width'),
              ('coverage', 'Coverage')]
    for j, (name, label) in enumerate(LABELS.items()):
        values = sorted([r for r in rows if r['functional'] == name], key=lambda r:r['n'])
        x = [r['n'] for r in values]
        for i, (field, title) in enumerate(fields):
            ax = axes[i, j]
            y = np.array([r[field] for r in values])
            ax.plot(x, y, 'o-', color=BLUE)
            if field == 'coverage':
                ax.errorbar(x, y, yerr=[y-np.array([r['coverage_lower'] for r in values]),
                            np.array([r['coverage_upper'] for r in values])-y],
                            fmt='none', color=BLUE, capsize=3)
                ax.axhline(.9, ls='--', color='.5', lw=1)
                ax.set_ylim(0, 1.04)
                ax.set_xlabel('Cohort size')
            else:
                ax.set_ylim(bottom=0)
            ax.set_xscale('log'); ax.set_xticks(x, [str(n) for n in x]); ax.set_xticks([], minor=True)
            if i == 0: ax.set_title(label+'\n'+('Probability' if j == 3 else 'Log tumor burden'), fontsize=11)
            if j == 0: ax.set_ylabel(title)
            ax.spines[['top','right']].set_visible(False)
            ax.grid(axis='y', alpha=.18)
    save(fig, 'small_model_recovery_finite.png')
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.8), layout='constrained')
    for ax, (name,label) in zip(axes,LABELS.items()):
        v=sorted([r for r in rows if r['functional']==name],key=lambda r:r['n'])
        ax.plot([r['n'] for r in v],[r['mean_interval_score'] for r in v],'o-',color=BLUE)
        ax.set_title(label,fontsize=11); ax.set_xlabel('Cohort size'); ax.set_ylim(bottom=0)
        ax.set_xscale('log'); ax.set_xticks([r['n'] for r in v],[str(r['n']) for r in v]); ax.set_xticks([],minor=True)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Mean interval score')
    save(fig,'small_model_interval_scores.png')


def contraction_panels(rows):
    rows=[r for r in rows if r['truth']=='reference' and r['method']=='finite']
    sizes=sorted({r['n'] for r in rows})
    matrices=[]
    for kind in ('center','log_width'):
        matrices.append(np.array([[next(r['mean_contraction'] for r in rows
            if r['coordinate']==kind and r['parameter']==p and r['n']==n)
            for n in sizes] for p in PARAMETER_NAMES]))
    norm=TwoSlopeNorm(vmin=-1,vcenter=0,vmax=1)
    fig,axes=plt.subplots(1,2,figsize=(7.4,4.6),layout='constrained')
    labels=[r'$c$',r'$a$',r'$r_2$',r'$\mu_2$',r'$p_1$',r'$p_2$',r'$g_2$',r'$g_3$']
    for ax,m,title in zip(axes,matrices,('Population centers','Population log widths')):
        im=ax.pcolormesh(np.arange(len(sizes)+1)-.5,
                         np.arange(len(PARAMETER_NAMES)+1)-.5, m,
                         cmap=CONTRACTION, norm=norm, shading='flat',
                         rasterized=False)
        ax.set_ylim(len(PARAMETER_NAMES)-.5, -.5)
        ax.set_title(title); ax.set_xticks(range(len(sizes)),sizes); ax.set_xlabel('Cohort size')
        ax.set_yticks(range(len(labels)),labels)
        for (i,j),value in np.ndenumerate(m):
            ax.text(j,i,f'{value:.2f}' if abs(value)>=.005 else '0.00',ha='center',va='center',fontsize=10,
                    color='white' if value>.65 else 'black')
    colorbar = fig.colorbar(im,ax=axes,label='Mean variance contraction',shrink=.85)
    colorbar.solids.set_rasterized(False)
    colorbar.solids.set_edgecolor("face")
    save(fig,'small_model_parameter_contraction_finite.png')


def vpop_panels():
    groups=json.loads((ROOT/'artifacts/small_model/vpop_extended_comparison_matched.json').read_text())['groups']
    keys=('reference','reference_middle','perturbed')
    labels=[f"{'Perturbed' if k=='perturbed' else 'Reference'}\nn = {groups[k]['n']}" for k in keys]
    fig,axes=plt.subplots(2,2,figsize=(8.5,6.3),layout='constrained')
    for ax,(name,label) in zip(axes.flat,LABELS.items()):
        for offset,(method,title,color,marker) in zip((-.18,0,.18),
            [('bayes','Bayesian inference',BLUE,'o'),('equal','Equal-weight selection',OCHRE,'s'),
             ('weighted','Prevalence-weighted selection',PLUM,'^')]):
            vals=[groups[k]['recovery'][name][method]['rmse'] for k in keys]
            ax.scatter(np.arange(3)+offset,vals,color=color,marker=marker,s=45,label=title)
        ax.set_xticks(range(3),labels); ax.set_title(label)
        ax.set_ylabel('RMSE (probability)' if name==list(LABELS)[-1] else 'RMSE (log tumor burden)')
        ax.set_ylim(bottom=0); ax.margins(x=.18); ax.grid(axis='y',alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    handles,legend=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,legend,loc='outside lower center',ncol=3,frameon=False,fontsize=9)
    save(fig,'small_model_vpop_comparison_all.png')


def eligibility_panels():
    release = json.loads((ROOT / 'manuscript/release.json').read_text())
    report = json.loads((ROOT / release['eligibility']['results']).read_text())
    names = list(LABELS)
    assert report['functional_names'] == names
    targets = ('eligible', 'full_population')
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.8), layout='constrained')
    for j, name in enumerate(names):
        for i, (metric, title) in enumerate((('rmse', 'RMSE'), ('coverage', 'Coverage'))):
            ax = axes[i, j]
            for offset, (variant, label, color, marker) in zip((-.09, .09), (
                ('weighted', 'Eligibility-adjusted', BLUE, 'o'),
                ('unweighted', 'Unadjusted', RUST, 's'),
            )):
                values = [report['summary'][variant][target][metric][j] for target in targets]
                ax.scatter(np.arange(2) + offset, values, color=color, marker=marker, s=48, label=label, zorder=3)
            ax.set_xticks(range(2), ['Eligible\npatients', 'Population\nbefore selection'], fontsize=9)
            ax.set_xlim(-.4, 1.4)
            if i == 0:
                ax.set_title(LABELS[name], fontsize=11)
                ax.set_ylim(bottom=0)
            else:
                ax.axhline(.9, color='.5', ls='--', lw=1)
                ax.set_ylim(-.04, 1.04)
            if j == 0:
                ax.set_ylabel(title)
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(axis='y', alpha=.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=2, frameon=False)
    save(fig, 'small_model_eligibility_comparison.png')
