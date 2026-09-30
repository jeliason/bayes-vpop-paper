"""Compare selection and Bayesian fits at reference and perturbed populations."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'artifacts/small_model'
OUTPUT = BASE/'vpop_extended_comparison_matched.json'


def select_starts(reports, indices, seeds):
    """Require every declared start and select by calibration loss alone."""
    keyed = {(r['corpus_index'],r['seed_index']):r for r in reports}
    expected = {(i,s) for i in indices for s in seeds}
    if len(keyed) != len(reports) or set(keyed) != expected:
        raise ValueError('Missing, duplicated, or unexpected selection starts')
    return {i:min((keyed[i,s] for s in seeds),key=lambda r:r['loss']) for i in indices}


def main():
    from small_emulator import load, predict
    from small_vpop import calibration_statistics, exact_functionals
    sources = {}
    def source(path):
        path=Path(path).resolve()
        sources[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    def read(path):
        source(path)
        return json.loads(path.read_text())
    config=read(ROOT/'config/evaluation.json')['small_model']
    benchmark=read(BASE/'benchmark.json')
    release=read(ROOT/'manuscript/release.json')
    emulator_path=ROOT/release['primary_emulator']['path']
    source(emulator_path)
    if sources[str(emulator_path.relative_to(ROOT))] != release['primary_emulator']['sha256']:
        raise ValueError('Emulator release mismatch')
    with np.load(emulator_path) as a:
        pool=a['X'][:config['selection_vpop']['candidate_count']]
        exact=a['Y'][:len(pool)]
    emulated=np.asarray(predict(load(emulator_path),pool))
    seeds=range(len(config['selection_vpop']['optimizer_seeds']))
    results={}
    for group_key,truth,indices,directory in (
        ('reference','reference',list(range(30)),BASE/'vpop_fits'),
        ('reference_middle','reference',list(range(30,60)),BASE/'vpop_reference_middle'),
        ('perturbed','perturbed',list(range(90,110)),BASE/'vpop_perturbed')):
        groups={}
        for method,prefix in (('equal','vpop'),('weighted','vpop_weighted')):
            reports=[]
            for i in indices:
                for s in seeds:
                    path=directory/f'{prefix}_{i:03d}_{s}.json'
                    report=read(path)
                    input_hashes=report.get('source_sha256',{})
                    # Fit reports may retain absolute execution paths. Rebase
                    # them using the recorded benchmark path when relocated.
                    recorded_roots=[Path(p).parents[2] for p in input_hashes
                                    if Path(p).is_absolute() and
                                    p.endswith('/artifacts/small_model/benchmark.json')]
                    for p,h in input_hashes.items():
                        p=Path(p)
                        if p.is_absolute():
                            p=p.relative_to(recorded_roots[0])
                        p=ROOT/p
                        source(p)
                        if sources[str(p.resolve().relative_to(ROOT))]!=h:
                            raise ValueError(f'Stale selection input: {p}')
                    source(path.with_suffix('.npz'))
                    with np.load(path.with_suffix('.npz')) as a:
                        selected=a['selected']
                    corpus=benchmark['corpora'][i]
                    assert report['truth']==truth and report['n']==corpus['n']
                    expected_target=[x['value'] for c in corpus['cohorts'] for x in c['statistics']]
                    np.testing.assert_allclose(report['target'],expected_target,rtol=0,atol=0)
                    # Check historical reports against the explicitly chosen emulator/pool.
                    fitted=calibration_statistics(emulated[selected],corpus['cohorts'])
                    np.testing.assert_allclose(report['fitted_calibration'],fitted,rtol=1e-5,atol=1e-5)
                    functionals=exact_functionals(config,exact[selected])
                    for name,value in functionals.items():
                        np.testing.assert_allclose(report['exact_functionals'][name],value,rtol=1e-7,atol=1e-7)
                    reports.append(report)
            groups[method]=select_starts(reports,indices,seeds)
        bayes={i:read(BASE/'fits'/f'finite_{i:03d}_summary.json') for i in indices}
        calibration={i:read(BASE/'vpop_calibration'/f'bayes_{i:03d}.json') for i in indices}
        for i,r in calibration.items():
            assert r['truth']==truth
            np.testing.assert_allclose(r['target'],groups['equal'][i]['target'],rtol=0,atol=0)
            for p,h in r['source_sha256'].items():
                source(ROOT/p)
                if sources[p]!=h: raise ValueError(f'Stale calibration input: {p}')
            fit_path=BASE/'fits'/f'finite_{i:03d}.npz'
            # Historical summaries predate embedded fit hashes. Record both
            # current inputs without implying retrospective execution provenance.
            if ('source_fit_sha256' in bayes[i] and
                bayes[i]['source_fit_sha256']!=hashlib.sha256(fit_path.read_bytes()).hexdigest()):
                raise ValueError(f'Stale Bayesian summary {i}')
        recovery={}
        for name,target in benchmark['truth_functionals'][truth].items():
            values={'bayes':[bayes[i]['functionals'][name]['mean'] for i in indices]}
            values.update({m:[g[i]['exact_functionals'][name] for i in indices] for m,g in groups.items()})
            recovery[name]={}
            for m,v in values.items():
                errors=np.asarray(v)-target
                recovery[name][m]={'bias':float(errors.mean()),'rmse':float(np.sqrt(np.mean(errors**2))),
                                   'estimates':v}
        fit_metrics={}
        for method in ('bayes','equal','weighted'):
            rmses=([calibration[i]['rmse'] for i in indices] if method=='bayes' else
                [float(np.sqrt(np.mean((np.asarray(groups[method][i]['fitted_calibration'])-
                    groups[method][i]['target'])**2))) for i in indices])
            fit_metrics[method]={'mean_rmse':float(np.mean(rmses)),'median_rmse':float(np.median(rmses)),
                                 'dataset_rmses':rmses}
        results[group_key]={'indices':indices,'truth':truth,'n':benchmark['corpora'][indices[0]]['n'],
                       'recovery':recovery,'calibration':fit_metrics,
                       'maximum_bayes_bank_rmse_difference':max(abs(r['bank_rmses'][0]-r['bank_rmses'][1]) for r in calibration.values()),
                       'calibration_settings':{k:calibration[indices[0]][k] for k in ('posterior_draws','patients_per_bank','patient_seeds')}}
    source(Path(__file__))
    OUTPUT.write_text(json.dumps({'groups':results,'source_sha256':sources},indent=2)+'\n')
    for truth,r in results.items():
        print(truth,'calibration', {m:round(v['mean_rmse'],4) for m,v in r['calibration'].items()})
        for name,v in r['recovery'].items():
            print(name,{m:round(x['rmse'],4) for m,x in v.items()})


if __name__=='__main__':
    main()
