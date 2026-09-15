"""Prepare, run, and aggregate the fixed eligibility study. See hpc/eligibility_study.md."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np

from tools.provenance import model_sources

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    'config/eligibility_study.json', 'config/evaluation.json',
    'small_model.py', 'small_benchmark.py', 'small_emulator.py', 'small_inference.py',
    'tools/check_small_eligibility.py', 'tools/analyze_eligibility_transfer.py',
    'tools/summarize_small_eligibility.py', 'tools/summarize_reduced_fit.py',
    'tools/run_eligibility_study.py', 'hpc/eligibility_study_delta.sbatch',
    'hpc/eligibility_study.md',
    'artifacts/small_model/emulator.npz', 'artifacts/small_model/eligibility_transfer.json',
]


def hashes(config_path='config/eligibility_study.json'):
    files = [str(config_path) if name == 'config/eligibility_study.json' else name for name in FILES]
    return {**{name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in files},
            **model_sources()}


def command(module, *args):
    subprocess.run([sys.executable, '-u', '-m', module, *map(str, args)], cwd=ROOT, check=True)


def aggregate(output, config, manifest):
    rows = []
    for replicate in config['replicate_ids']:
        folder = output / f'replicate_{replicate:03d}'
        if not (folder / 'complete.json').exists():
            raise RuntimeError(f'Missing completed replicate {replicate}; refusing partial aggregation')
        completion = json.loads((folder / 'complete.json').read_text())
        if completion['manifest'] != manifest:
            raise RuntimeError(f'Replicate {replicate} belongs to a different study snapshot')
        selected = json.loads((folder / 'results.json').read_text())
        if ({r['variant'] for r in selected} != {'weighted', 'unweighted'} or
            len(selected) != 2 or any(r['replicate'] != replicate for r in selected)):
            raise RuntimeError(f'Unexpected results for replicate {replicate}')
        diagnostics = json.loads((folder / 'ensemble_diagnostics.json').read_text())
        transfer = json.loads((folder / 'transfer.json').read_text())
        fits = next(iter(transfer['fits'].values()))
        for row in selected:
            key = f"{replicate:03d}_{row['variant']}"
            diag = diagnostics[key]
            fit = fits[key]
            rows.append(dict(replicate=replicate, variant=row['variant'],
                eligible=row, full_population=fit['unselected_predictions'],
                parameter_centers=fit['log_parameter_center'],
                parameter_widths=fit['log_parameter_width'], diagnostics=diag,
                flagged=(diag['maximum_ensemble_summary_rhat'] > config['maximum_rhat_for_flag']
                         or not diag['autocorrelation_estimate_reliable'])))
    summary = {}
    for variant in ('weighted', 'unweighted'):
        subset = [r for r in rows if r['variant'] == variant]
        report = dict(replicates=len(subset), flagged_replicates=[r['replicate'] for r in subset if r['flagged']])
        for target in ('eligible', 'full_population', 'parameter_centers', 'parameter_widths'):
            values = [r[target] for r in subset]
            errors = np.asarray([r['error'] for r in values])
            covered = np.asarray([r['covered'] if target == 'eligible' else r['contains_truth'] for r in values])
            widths = np.asarray([r['interval_width'] if target == 'eligible' else
                                 np.subtract(r['upper90'], r['lower90']) for r in values])
            report[target] = dict(bias=errors.mean(0).tolist(), rmse=np.sqrt((errors**2).mean(0)).tolist(),
                coverage=covered.mean(0).tolist(), mean_interval_width=widths.mean(0).tolist())
        summary[variant] = report
    (output / 'study_results.json').write_text(json.dumps(dict(config=config,
        functional_names=transfer['functional_names'], parameter_names=transfer['parameter_names'],
        rows=rows, summary=summary), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare', action='store_true')
    action.add_argument('--task', type=int)
    action.add_argument('--aggregate', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--config', type=Path, default=Path('config/eligibility_study.json'))
    args = parser.parse_args()
    config_path = (ROOT / args.config).resolve().relative_to(ROOT)
    config = json.loads((ROOT / config_path).read_text())
    if args.output is None:
        args.output = ROOT / config.get('output_directory', 'artifacts/small_model/eligibility_study')
    manifest_path = ROOT / config_path.with_name(config_path.stem + '_manifest.json')
    if args.prepare:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        manifest_path.write_text(json.dumps(dict(git_commit=commit, files=hashes(config_path), config=config), indent=2))
        print(manifest_path)
        return
    manifest = json.loads(manifest_path.read_text())
    if manifest['files'] != hashes(config_path):
        raise RuntimeError('Staged files differ from the prepared manifest')
    if args.aggregate:
        aggregate(args.output, config, manifest)
        return
    if not 0 <= args.task < len(config['replicate_ids']):
        parser.error('task index must be 0..19')
    replicate = config['replicate_ids'][args.task]
    folder = args.output / f'replicate_{replicate:03d}'
    if (folder / 'complete.json').exists():
        print('Already complete:', folder)
        return
    if folder.exists():
        raise RuntimeError('Incomplete output exists; preserve it and use a new --output directory for retry')
    flags = []
    for name in ('seed', 'truth', 'n', 'patients', 'bootstraps', 'ensembles', 'walkers',
                 'warmup', 'samples', 'prediction_draws', 'prediction_patients', 'truth_patients'):
        flags.extend(['--' + name.replace('_', '-'), config[name]])
    if 'moves' in config:
        flags.extend(['--moves', config['moves']])
    if 'initial_fits_directory' in config:
        initial = ROOT / config['initial_fits_directory'] / f'replicate_{replicate:03d}'
        flags.extend(['--initial-fits', initial])
    command('tools.check_small_eligibility', *flags, '--replicate-start', replicate,
            '--replicates', 1, '--no-progress', '--output', folder)
    command('tools.summarize_small_eligibility', folder)
    command('tools.analyze_eligibility_transfer', folder, '--reference-report',
            ROOT / 'artifacts/small_model/eligibility_transfer.json',
            '--draws', config['prediction_draws'], '--patients', config['prediction_patients'],
            '--truth-patients', config['truth_patients'], '--output', folder / 'transfer.json')
    packages = {name: importlib.metadata.version(name) for name in ('jax', 'jaxlib', 'numpyro', 'numpy', 'scipy')}
    direct_url = importlib.metadata.distribution('numpyro').read_text('direct_url.json')
    (folder / 'complete.json').write_text(json.dumps(dict(manifest=manifest, python=sys.version,
        platform=platform.platform(), packages=packages,
        numpyro_source=json.loads(direct_url) if direct_url else None), indent=2))
    print('Completed study replicate', replicate, flush=True)


if __name__ == '__main__':
    main()
