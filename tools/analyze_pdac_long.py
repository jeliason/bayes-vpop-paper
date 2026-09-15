"""Compare the preserved short and long PDAC fits without changing either."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from fit_initialization import file_sha256
from tools import pdac_numpy as post
from tools.pdac_numerical_outputs import population_summaries, labels, minimum_pairwise_overlap
from tools.summarize_reduced_fit import rank_rhat, autocorrelation_time

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'analysis_results'
TAGS = {'short': 'eligibility_weighted_delta_corrected_de_4k20k_slim',
        'long': 'eligibility_weighted_de_4k100k_from_saved'}
DRAWS = 800


def task(chain):
    DEST.mkdir(exist_ok=True)
    path = DEST / f'ensemble_{chain}.npz'
    if path.exists():
        raise FileExistsError(path)
    arrays = {}
    provenance = {}
    for name, tag in TAGS.items():
        source = ROOT / f'artifacts/posterior_{tag}_chain{chain}.npz'
        provenance[name] = {'path': str(source.resolve()), 'sha256': file_sha256(source)}
        with np.load(source, allow_pickle=False) as fit:
            mu, width = fit['walker_c_mu'], fit['walker_c_w']
            if not (np.isfinite(mu).all() and np.isfinite(width).all()):
                raise ValueError('Nonfinite posterior')
            if mu.shape[:2] != width.shape[:2] or mu.shape[0] != 64:
                raise ValueError('Unexpected ensemble shape')
            if name == 'long':
                assert mu.shape == (64, 100000, 20)
                assert int(fit['sampling_seed']) == 20260914 + chain
                assert str(fit['basis_sha256']) == file_sha256(ROOT / 'artifacts/reduction_basis.npz')
                assert str(fit['initial_fit_sha256']) == provenance['short']['sha256']
            arrays[name+'_acceptance'] = fit['diagnostic_mean_accept_prob']
        full = np.concatenate((mu, width), axis=-1).astype(np.float64)
        for statistic, value in [('mean', full.mean(0)), ('median', np.median(full, axis=0)),
                                 ('sd', full.std(0))]:
            arrays[name+'_time_'+statistic] = value
        arrays[name+'_parameter_mean'] = full.mean((0, 1))
        arrays[name+'_parameter_variance'] = full.var((0, 1))
        halves = np.split(full, 2, axis=1)
        arrays[name+'_parameter_half_means'] = np.stack([a.mean((0,1)) for a in halves])
        arrays[name+'_parameter_half_intervals'] = np.stack([
            np.quantile(a.reshape(-1,a.shape[-1]), [.05,.95], axis=0) for a in halves])
        del full, halves
        iterations = np.linspace(0, mu.shape[1]-1, DRAWS, dtype=int)
        rng = np.random.default_rng(20260907 + chain)
        walkers = rng.integers(mu.shape[0], size=DRAWS)
        selected_mu, selected_width = mu[walkers, iterations], width[walkers, iterations]
        ppc_index = np.linspace(0, mu.shape[0]*mu.shape[1]-1, 25, dtype=int)
        ppc_mu, ppc_width = mu.reshape(-1,mu.shape[-1])[ppc_index], width.reshape(-1,width.shape[-1])[ppc_index]
        del mu, width
        outputs = []
        for i, (m, w) in enumerate(zip(selected_mu, selected_width), 1):
            z_mu, z_w = post.recover(m, w, rng)
            baseline, treatment = population_summaries(z_mu, z_w)
            outputs.append(np.r_[baseline.ravel(), treatment.ravel()])
            if i % 100 == 0:
                print(f'{chain} {name} output {i}/{DRAWS}', flush=True)
        arrays[name+'_outputs'] = np.asarray(outputs)
        means, variances = [], []
        for m,w in zip(ppc_mu, ppc_width):
            mean, cov = post.synthetic_moments(m,w)
            means.append(mean); variances.append(np.diag(cov + post.V_OMIT))
        arrays[name+'_ppc_means'] = np.asarray(means)
        arrays[name+'_ppc_variances'] = np.asarray(variances)
    with path.open('xb') as output:
        np.savez_compressed(output, **arrays)
    (DEST / f'ensemble_{chain}.json').write_text(json.dumps(provenance, indent=2)+'\n')
    print('saved', path, flush=True)


def interval_summary(values):
    pooled = values.reshape(-1, values.shape[-1])
    return dict(mean=pooled.mean(0), sd=pooled.std(0, ddof=1),
                lower=np.quantile(pooled, .05, axis=0), upper=np.quantile(pooled, .95, axis=0))


def aggregate():
    files = [DEST / f'ensemble_{i}.npz' for i in range(4)]
    fits = [np.load(p, allow_pickle=False) for p in files]
    report = {'output_draws_per_ensemble': DRAWS, 'sources':{str(p.name):file_sha256(p) for p in files}}
    summaries = {}
    coordinate_means, coordinate_sds = {}, {}
    diagnostic_rows = []
    coordinate_names = [f'c_mu[{i}]' for i in range(20)] + [f'c_w[{i}]' for i in range(12)]
    for name in TAGS:
        means = np.stack([f[name+'_parameter_mean'] for f in fits])
        variances = np.stack([f[name+'_parameter_variance'] for f in fits])
        pooled_sd = np.sqrt(variances.mean(0) + means.var(0))
        coordinate_means[name], coordinate_sds[name] = means.mean(0), pooled_sd
        max_rhat, flagged = 0., 0
        for statistic in ('mean','median','sd'):
            time = np.stack([f[name+'_time_'+statistic] for f in fits])
            rhat = rank_rhat(time)
            max_rhat = max(max_rhat, float(rhat.max()))
            flagged += int((rhat>1.01).sum())
            for key, value in zip(coordinate_names,rhat):
                diagnostic_rows.append(dict(fit=name, summary=statistic, coordinate=key, rhat=value))
        time = np.stack([f[name+'_time_mean'] for f in fits])
        taus = np.stack([autocorrelation_time(a) for a in time])
        n = time.shape[1]
        mcse = np.sqrt(np.sum(time.var(axis=1,ddof=1)*taus/n,axis=0))/4/pooled_sd
        half = np.stack([f[name+'_parameter_half_means'] for f in fits]).mean(0)
        half_intervals = np.stack([f[name+'_parameter_half_intervals'] for f in fits])
        outputs = np.stack([f[name+'_outputs'] for f in fits])
        if not np.isfinite(outputs).all(): raise ValueError('Nonfinite outputs')
        summary = summaries[name] = interval_summary(outputs)
        out_rhat = rank_rhat(outputs)
        out_tau = np.stack([autocorrelation_time(a) for a in outputs])
        out_mcse = np.sqrt(np.sum(outputs.var(1,ddof=1)*out_tau/DRAWS,axis=0))/4/summary['sd']
        first, second = interval_summary(outputs[:,:DRAWS//2]), interval_summary(outputs[:,DRAWS//2:])
        endpoint_shift = np.maximum(abs(first['lower']-second['lower']),abs(first['upper']-second['upper']))/summary['sd']
        report[name] = {
            'mean_acceptance':float(np.mean([f[name+'_acceptance'] for f in fits])),
            'parameter_maximum_rhat':max_rhat, 'parameter_summary_rhat_flags':flagged,
            'stored_iterations':n, 'parameter_minimum_length_over_tau':float((n/taus).min()),
            'parameter_minimum_effective_ensemble_iterations':float((n/taus).sum(0).min()),
            'parameter_autocorrelation_reliable':bool((n>=50*taus).all()),
            'parameter_maximum_mean_mcse_sd':float(mcse.max()),
            'parameter_maximum_run_mean_range_sd':float((np.ptp(means,axis=0)/pooled_sd).max()),
            'parameter_pooled_half_mean_shift_sd':float((abs(half[1]-half[0])/pooled_sd).max()),
            'parameter_maximum_within_ensemble_half_endpoint_shift_sd':float((abs(half_intervals[:,1]-half_intervals[:,0])/pooled_sd).max()),
            'output_maximum_rhat':float(out_rhat.max()), 'output_rhat_flags':int((out_rhat>1.01).sum()),
            'output_maximum_mean_mcse_sd':float(out_mcse.max()),
            'output_maximum_run_mean_range_sd':float((np.ptp(outputs.mean(1),axis=0)/summary['sd']).max()),
            'output_minimum_pairwise_interval_overlap':float(minimum_pairwise_overlap(outputs).min()),
            'output_pooled_half_mean_shift_sd':float((abs(first['mean']-second['mean'])/summary['sd']).max()),
            'output_pooled_half_endpoint_shift_sd':float(endpoint_shift.max()),
        }
        pm = np.concatenate([f[name+'_ppc_means'] for f in fits])
        pv = np.concatenate([f[name+'_ppc_variances'] for f in fits])
        rng = np.random.default_rng(20260828)
        predictive = pm[:,:,None]+np.sqrt(pv[:,:,None])*rng.normal(size=(*pm.shape,100))
        low,high = np.quantile(predictive.transpose(1,0,2).reshape(pm.shape[1],-1),[.05,.95],axis=1)
        report[name]['ppc_inside'] = int(((low<=post.OBSERVED)&(post.OBSERVED<=high)).sum())
        report[name]['ppc_statistics'] = len(post.OBSERVED)
    rows=[]
    for i,label in enumerate(labels()):
        a,b=summaries['short'],summaries['long']
        rows.append(dict(output=label,short_mean=a['mean'][i],long_mean=b['mean'][i],
                         mean_shift_short_sd=(b['mean'][i]-a['mean'][i])/a['sd'][i],
                         lower_shift_short_sd=(b['lower'][i]-a['lower'][i])/a['sd'][i],
                         upper_shift_short_sd=(b['upper'][i]-a['upper'][i])/a['sd'][i],
                         short_lower=a['lower'][i],short_upper=a['upper'][i],
                         long_lower=b['lower'][i],long_upper=b['upper'][i],
                         interval_width_ratio=(b['upper'][i]-b['lower'][i])/(a['upper'][i]-a['lower'][i])))
    shifts=abs(coordinate_means['long']-coordinate_means['short'])/coordinate_sds['short']
    report['comparison']={'parameter_maximum_mean_shift_short_sd':float(shifts.max()),
                          'parameter_largest_shift_coordinate':coordinate_names[int(shifts.argmax())],
                          'output_maximum_mean_shift_short_sd':max(abs(r['mean_shift_short_sd']) for r in rows),
                          'output_maximum_endpoint_shift_short_sd':max(max(abs(r['lower_shift_short_sd']),abs(r['upper_shift_short_sd'])) for r in rows),
                          'output_width_ratio_min':min(r['interval_width_ratio'] for r in rows),
                          'output_width_ratio_max':max(r['interval_width_ratio'] for r in rows)}
    for filename, entries in [('outputs.csv',rows),('coordinate_diagnostics.csv',diagnostic_rows)]:
        with (DEST/filename).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(entries[0]));writer.writeheader();writer.writerows(entries)
    (DEST/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=DEST)
    parser.add_argument('--task',type=int,choices=range(4));parser.add_argument('--aggregate',action='store_true')
    args=parser.parse_args()
    DEST=args.output_dir
    if args.aggregate: aggregate()
    elif args.task is not None: task(args.task)
    else: parser.error('Specify --task or --aggregate')
