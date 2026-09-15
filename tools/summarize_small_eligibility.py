"""Check independent AIES ensembles without treating walkers as independent chains."""

import argparse
import json
from pathlib import Path

import numpy as np

from small_model import PARAMETER_NAMES
from tools.summarize_reduced_fit import autocorrelation_time, rank_rhat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    groups = {}
    for path in sorted(args.folder.glob('*.npz')):
        replicate, variant, ensemble = path.stem.split('_', 2)
        if variant not in ('weighted', 'unweighted') or not ensemble.isdigit():
            continue
        with np.load(path) as data:
            groups.setdefault(f'{replicate}_{variant}', []).append(dict(
                coordinates=np.concatenate((data['z_mu'], data['z_w']), axis=-1),
                acceptance=float(data['acceptance']), seconds=float(data['wall_seconds'])))
    output = {}
    names = [f'{kind}:{name}' for kind in ('center', 'log_width') for name in PARAMETER_NAMES]
    for group, fits in groups.items():
        if len(fits) < 2:
            raise ValueError('At least two independent ensembles are needed')
        x = np.stack([f['coordinates'] for f in fits])
        summaries = {'mean': x.mean(axis=1), 'sd': x.std(axis=1)}
        rhats = {k: rank_rhat(v) for k, v in summaries.items()}
        worst = sorted([dict(summary=k, coordinate=names[i], rhat=float(r))
                        for k, values in rhats.items() for i, r in enumerate(values)],
                       key=lambda item: item['rhat'], reverse=True)
        tau = np.stack([autocorrelation_time(v) for v in summaries['mean']])
        scale = x.reshape(-1, x.shape[-1]).std(axis=0)
        half = x.shape[2] // 2
        output[group] = dict(
            independent_ensembles=len(fits), walkers=x.shape[1], iterations=x.shape[2],
            acceptance=[f['acceptance'] for f in fits],
            wall_seconds=[f['seconds'] for f in fits],
            maximum_ensemble_summary_rhat=worst[0]['rhat'], worst_rhats=worst[:5],
            minimum_iterations_over_tau=float(np.min(x.shape[2] / tau)),
            autocorrelation_estimate_reliable=bool(np.all(x.shape[2] >= 50 * tau)),
            maximum_parameter_half_shift_sd=float(np.max(np.abs(
                x[:, :, half:].mean(axis=(1, 2)) - x[:, :, :half].mean(axis=(1, 2))) / scale)))
    path = args.folder / 'ensemble_diagnostics.json'
    path.write_text(json.dumps(output, indent=2))
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
