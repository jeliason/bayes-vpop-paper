"""Plot the released PDAC calibration fit and population-output uncertainty.

Reuses archived diagnostic draws, including the exact PPC seed and ordering
from analyze_pdac_long. No fitting or new biological validation is performed.
"""
from pathlib import Path
import csv
import hashlib
import json

import matplotlib.pyplot as plt
from tools.plot_style import apply_style, save_figure, SLATE, OCHRE, PLUM, RUST, PALE, CONTRACTION

apply_style()
from matplotlib.lines import Line2D
import numpy as np

from calibration_data import load_calibration_data, transform

ROOT = Path(__file__).resolve().parents[1]


def application_data():
    selection = json.loads((ROOT/'manuscript/pdac_fitting.json').read_text())
    summary_path = ROOT/selection['analysis']
    summary = json.loads(summary_path.read_text())
    paths = [summary_path.parent/f'ensemble_{i}.npz' for i in range(selection['ensembles'])]
    arrays = []
    for path in paths:
        if hashlib.sha256(path.read_bytes()).hexdigest() != summary['sources'][path.name]:
            raise ValueError(f'Changed PDAC diagnostic archive: {path}')
        with np.load(path) as f:
            arrays.append({k:f[k] for k in ('long_outputs','long_ppc_means','long_ppc_variances')})
    with (ROOT/'data/calibration_targets.csv').open(newline='') as f:
        raw = list(csv.DictReader(f))
    cohorts = load_calibration_data()
    rows = [r for c in cohorts for r in raw if r['cohort_id']==c['cohort_id']]
    observed = np.array([transform(float(r['value']),r['transform']) for r in rows])
    np.testing.assert_allclose(observed,np.concatenate([c['observed_stats_transformed'] for c in cohorts]))
    means = np.concatenate([a['long_ppc_means'] for a in arrays])
    variances = np.concatenate([a['long_ppc_variances'] for a in arrays])
    rng = np.random.default_rng(20260828)
    draws = (means[:,:,None] + np.sqrt(variances[:,:,None]) *
             rng.normal(size=(*means.shape,100))).transpose(1,0,2).reshape(len(rows),-1)
    low,high = np.quantile(draws,[.05,.95],axis=1)
    center = means.mean(axis=0)
    sd = np.sqrt((variances+means**2).mean(axis=0)-center**2)
    inside = (low<=observed)&(observed<=high)
    assert int(inside.sum())==summary['long']['ppc_inside']
    outputs = np.stack([a['long_outputs'] for a in arrays])
    assert outputs.shape==(selection['ensembles'],summary['output_draws_per_ensemble'],45)
    return rows,observed,low,high,center,sd,inside,outputs,paths


def plot():
    rows,observed,low,high,center,sd,inside,outputs,paths = application_data()
    plt.rcParams.update({'font.size':11,'axes.titlesize':11,'axes.labelsize':11,
                         'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42})
    fig=plt.figure(figsize=(9,7.4),layout='constrained')
    grid=fig.add_gridspec(2,3,height_ratios=[1.2,1],hspace=.12)
    ax=fig.add_subplot(grid[0,:])
    groups=[('baseline_no_treatment','Baseline'),('clinical_progression','Growth'),
            ('gvax_neoadjuvant','GVAX'),('gvax_nivo_neoadjuvant','GVAX + nivolumab')]
    order=np.array([i for key,_ in groups for i,r in enumerate(rows) if r['scenario']==key])
    x=np.arange(len(rows))+1
    ax.vlines(x,((low-center)/sd)[order],((high-center)/sd)[order],color='#b6c2cd',lw=3,alpha=.8)
    z=((observed-center)/sd)[order]; ok=inside[order]
    ax.scatter(x[ok],z[ok],s=17,c='#23576f',zorder=3)
    ax.scatter(x[~ok],z[~ok],s=25,c='#be4f35',marker='D',zorder=4)
    ax.axhline(0,color='#52616b',lw=.8,ls='--')
    ticks=[]; labels=[]; start=0
    for key,label in groups:
        count=sum(r['scenario']==key for r in rows)
        ticks.append(start+(count+1)/2)
        labels.append(f'{label}\n{count} targets')
        if start: ax.axvline(start+.5,color='#d7dce0',lw=.8)
        start+=count
    ax.set_xticks(ticks,labels)
    ax.set_xlim(0,len(rows)+1)
    ax.set_ylabel('Difference from predictive mean\n(predictive standard deviations)')
    ax.set_title(f'A  Fit to all {len(rows)} calibration summaries',loc='left',fontweight='bold',pad=28)
    ax.legend(handles=[Line2D([],[],color='#b6c2cd',lw=4,label='90% predictive interval'),
                       Line2D([],[],color='#23576f',marker='o',ls='',label='Observed, inside interval'),
                       Line2D([],[],color='#be4f35',marker='D',ls='',label='Observed, outside interval')],
              loc='lower left',bbox_to_anchor=(0,1.01),frameon=False,ncol=3,fontsize=9)
    colors=['#007c91','#da8b24','#815ba4','#526a45']
    examples=[('B  Immune balance',[0,8,16],'CD8 / regulatory T-cell ratio',True),
              ('C  Tumor growth',[7,15,23],'Diameter growth (cm/year)',False),
              ('D  Treatment change',[30,37,44],'Change in CD8 / Treg balance\n(log₂ ratio)',False)]
    for col,(title,indices,ylabel,logscale) in enumerate(examples):
        a=fig.add_subplot(grid[1,col])
        for run,color in enumerate(colors):
            y=outputs[run][:,indices]
            l,m,h=np.quantile(y,[.05,.5,.95],axis=0)
            xx=np.arange(3)+(run-1.5)*.12
            a.errorbar(xx,m,yerr=[m-l,h-m],fmt='o',ms=3.5,capsize=2,color=color,lw=1.3)
        a.set_xticks(range(3),['10th','50th','90th'])
        a.set_xlabel('Patient percentile')
        a.set_ylabel(ylabel)
        a.set_title(title,loc='left',fontweight='bold',pad=12)
        a.grid(axis='y',alpha=.18)
        if logscale: a.set_yscale('log')
        elif col==2: a.axhline(0,color='#8b9299',lw=.8,ls='--')
    fig.legend(handles=[Line2D([],[],color=c,marker='o',label=f'Run {i+1}') for i,c in enumerate(colors)],
               loc='outside lower center',ncol=4,frameon=False,fontsize=9)
    out=ROOT/'output';out.mkdir(exist_ok=True)
    save_figure(fig, out/'pdac_application.png',dpi=240)
    plt.close(fig)
    names={
        'vegf_tissue_concentration':'VEGF tissue concentration',
        'cd8_tpex_fraction_freedpastor2021':'Progenitor-exhausted CD8 fraction',
        'PDAC_VT_IL6_tumor_tissue_diagnosis_GhassemZadeh2017':'Tumor IL-6 concentration',
        'pdac_tumor_ccl2_mcp1_concentration_ghassemzadeh2017':'Tumor CCL2 concentration',
        'cd8_treg_ratio_golesworthy2022':'CD8/Treg ratio',
        'cd8_density_baseline_jansen2021_dog1neg':'CD8 density',
        'cd8_pct_baseline_li2022':'CD8 fraction',
        'collagen1_protein_level':'Collagen I level'}
    misses=[]
    for i,r in enumerate(rows):
        if not inside[i]:
            misses.append({'target':names[r['target_id']], 'cohort_id':r['cohort_id'],
                           'statistic':r['type'],'quantile':r['q'],
                           'direction':'Above' if observed[i]>high[i] else 'Below'})
    sources=[*paths,ROOT/'data/calibration_targets.csv',ROOT/'manuscript/pdac_fitting.json',
             ROOT/'calibration_data.py',Path(__file__)]
    report={'statistics':len(rows),'cohorts':len(set(r['cohort_id'] for r in rows)),
            'inside':int(inside.sum()),'outside':int((~inside).sum()),
            'outputs':outputs.shape[-1],'outside_summaries':misses,
            'scenario_counts':{key:sum(r['scenario']==key for r in rows) for key,_ in groups},
            'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    return report


if __name__=='__main__':
    print(json.dumps(plot(),indent=2))


def plot_inference():
    """Plot calibration, prior updates, and uncertainty in patient quantiles."""
    from tools.plot_pdac_combined import main as combined_figure
    combined_figure()
