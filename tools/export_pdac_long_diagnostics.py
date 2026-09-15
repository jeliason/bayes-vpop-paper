"""Export reviewed long-fit diagnostics in the application-paper schema.

Run with python -m tools.export_pdac_long_diagnostics.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from tools.summarize_reduced_fit import autocorrelation_time

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / 'artifacts/pdac_long_analysis'
TAG = 'eligibility_weighted_de_4k100k_from_saved'


def main():
    source = ANALYSIS / 'summary.json'
    comparison = json.loads(source.read_text())
    data = comparison['long']
    summary = {
        'tag': TAG,
        'independent_ensembles': 4,
        'walkers_per_ensemble': 64,
        'draws_per_walker': data['stored_iterations'],
        'mean_acceptance': data['mean_acceptance'],
        'maximum_ensemble_summary_rhat': data['parameter_maximum_rhat'],
        'minimum_total_effective_ensemble_iterations': data['parameter_minimum_effective_ensemble_iterations'],
        'maximum_run_mean_range_sd': data['parameter_maximum_run_mean_range_sd'],
        'maximum_mean_mcse_pooled_sd': data['parameter_maximum_mean_mcse_sd'],
        'autocorrelation_reliable': data['parameter_autocorrelation_reliable'],
        'per_ensemble_maximum_tau': [],
    }
    for index in range(4):
        path = ANALYSIS / f'ensemble_{index}.npz'
        with path.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != comparison['sources'][path.name]:
                raise ValueError(f'Changed analysis archive: {path}')
        with np.load(path, allow_pickle=False) as fit:
            tau = autocorrelation_time(fit['long_time_mean'])
            summary['per_ensemble_maximum_tau'].append(float(tau.max()))
    outputs = {
        'tag': TAG,
        'evaluated_draws_per_ensemble': comparison['output_draws_per_ensemble'],
        'maximum_output_rhat': data['output_maximum_rhat'],
        'maximum_output_mean_range_sd': data['output_maximum_run_mean_range_sd'],
        'maximum_output_mean_mcse_sd': data['output_maximum_mean_mcse_sd'],
        'minimum_pairwise_90_interval_overlap': data['output_minimum_pairwise_interval_overlap'],
    }
    for kind, result in [('summary', summary), ('output_diagnostics', outputs)]:
        result['source_analysis'] = 'pdac_long_analysis/summary.json'
        result['source_analysis_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
        result['source_ensembles'] = comparison['sources']
        path = ROOT / 'artifacts' / f'posterior_{TAG}_{kind}.json'
        path.write_text(json.dumps(result, indent=2) + '\n')
        print(path)


if __name__ == '__main__':
    main()
