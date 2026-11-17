"""Paired comparisons of squared ODE prediction errors on matched datasets."""
import json
import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel
import scipy

ROOT = Path(__file__).resolve().parents[1]
CONFIG = 'config/vpop_paired_comparisons.json'
INPUT = 'artifacts/small_model/vpop_extended_comparison_matched.json'
TRUTH = 'artifacts/small_model/benchmark.json'
TARGETS = {
    'untreated_tumor_day20_median': 'Untreated median',
    'untreated_tumor_day20_iqr': 'Untreated IQR',
    'adoptive_il2_tumor_day20_q90': 'Combination q90',
    'adoptive_il2_incremental_response_day20': 'Incremental benefit',
}


def holm_adjust(pvalues):
    pvalues = np.asarray(pvalues)
    order = np.argsort(pvalues)
    adjusted = np.empty(len(order))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(
        pvalues[order] * np.arange(len(order), 0, -1)))
    return adjusted


def analyze():
    settings = json.loads((ROOT / CONFIG).read_text())
    groups = json.loads((ROOT / INPUT).read_text())['groups']
    truths = json.loads((ROOT / TRUTH).read_text())['truth_functionals']
    rng = np.random.default_rng(settings['bootstrap_seed'])
    rows = []
    for key in ('reference', 'reference_middle', 'perturbed'):
        group = groups[key]
        n = len(group['indices'])
        if len(set(group['indices'])) != n:
            raise ValueError('Duplicated dataset indices')
        # Resample datasets jointly across methods and targets within a setting.
        indices = rng.integers(n, size=(settings['bootstrap_replicates'], n))
        for target in TARGETS:
            losses = {}
            for method in ('bayes', 'equal', 'weighted'):
                summary = group['recovery'][target][method]
                estimates = np.asarray(summary['estimates'])
                assert len(estimates) == n
                errors = estimates - truths[group['truth']][target]
                np.testing.assert_allclose(errors.mean(), summary['bias'], atol=1e-12)
                losses[method] = errors**2
                np.testing.assert_allclose(losses[method].mean(), summary['rmse']**2, atol=1e-12)
            for method in ('equal', 'weighted'):
                difference = losses['bayes'] - losses[method]
                tail = (1-settings['interval_level'])/2
                lower, upper = np.quantile(difference[indices].mean(axis=1), [tail, 1-tail])
                test = ttest_rel(losses['bayes'], losses[method])
                rows.append({
                    'setting': key, 'target': target, 'selection_method': method,
                    'dataset_indices': group['indices'], 'datasets': n,
                    'mean_squared_error_difference': float(difference.mean()),
                    'bootstrap_lower': float(lower), 'bootstrap_upper': float(upper),
                    'paired_t_statistic': float(test.statistic),
                    'degrees_of_freedom': n-1, 'p_value': float(test.pvalue),
                })
    adjusted = holm_adjust([r['p_value'] for r in rows])
    for row, p in zip(rows, adjusted):
        row['holm_p_value'] = float(p)
        row['holm_significant'] = bool(p < settings['alpha'])
    sources = (CONFIG, INPUT, TRUTH, 'tools/compare_vpop_paired.py')
    return {'settings': settings, 'comparisons': len(rows),
            'source_sha256': {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in sources},
            'versions': {'numpy': np.__version__, 'scipy': scipy.__version__},
            'contrast': 'Bayesian MSE minus selection MSE; negative favors Bayesian inference',
            'intervals': 'pointwise percentile paired-bootstrap confidence intervals',
            'tests': 'two-sided paired t-tests on squared errors; Holm correction across all comparisons',
            'rows': rows}


def render_table(report):
    lines = [r'\begin{tabular}{llrrr}', r'\toprule',
             r'Target & Selection & $\Delta$MSE & Bootstrap CI & Holm $p$ \\', r'\midrule']
    for setting in ('reference', 'reference_middle', 'perturbed'):
        title = {'reference': r'Reference, $n=\ResultReferenceSmallCohort$',
                 'reference_middle': r'Reference, $n=\ResultReferenceMiddleCohort$',
                 'perturbed': r'Perturbed, $n=\ResultPerturbedCohort$'}[setting]
        lines.append(r'\multicolumn{5}{l}{'+title+r'} \\')
        for row in report['rows']:
            if row['setting'] != setting:
                continue
            p = row['holm_p_value']
            ptext = '$<0.001$' if p < .001 else f'{p:.3f}'
            selection = 'Equal' if row['selection_method'] == 'equal' else 'Weighted'
            lines.append(f"{TARGETS[row['target']]} & {selection} & "
                         f"{row['mean_squared_error_difference']:.4f} & "
                         f"[{row['bootstrap_lower']:.4f}, {row['bootstrap_upper']:.4f}] & {ptext}"+r' \\')
        lines.append(r'\midrule' if setting != 'perturbed' else r'\bottomrule')
    return '\n'.join(lines+[r'\end{tabular}'])+'\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = analyze()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2)+'\n')
        args.output.with_suffix('.tex').write_text(render_table(report))
    else:
        print(json.dumps(report, indent=2))
