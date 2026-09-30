"""Rebuild PDAC artifacts in a new workspace, with resumable, hashed stages."""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SHORT = 'eligibility_weighted_delta_corrected_de_4k20k_slim'
LONG = 'eligibility_weighted_de_4k100k_from_saved'
ARMS = ('baseline_no_treatment', 'clinical_progression',
        'gvax_neoadjuvant_zheng2022', 'gvax_nivo_neoadjuvant_zheng2022')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temporary.replace(path)


def hashes(root, names):
    return {str(p.relative_to(root)): digest(p) for p in sorted(names)}


def source_files(root):
    if (root / 'SOURCE.json').exists():
        return [root / p for p in json.loads((root / 'SOURCE.json').read_text())['files']]
    # Include dirty and untracked source, but never ignored runtime artifacts.
    names = subprocess.check_output(['git', '-C', str(root), 'ls-files', '-z',
                                     '--cached', '--others', '--exclude-standard'])
    suffixes = {'.py', '.yaml', '.yml', '.json', '.csv', '.npz', '.sbml', '.xml',
                '.cpp', '.h', '.hpp', '.c', '.m', '.toml', '.lock', '.txt', '.sh', '.sbatch',
                '.cmake', '.in', '.j2', '.jinja', '.jinja2', '.tsv'}
    return sorted({root / os.fsdecode(n) for n in names.split(b'\0') if n
                   and Path(os.fsdecode(n)).parts[0] not in {'paper', 'manuscript', 'notes', 'docs', 'presentation'}
                   and (root / os.fsdecode(n)).is_file()
                   and ((root / os.fsdecode(n)).suffix in suffixes
                        or Path(os.fsdecode(n)).name in {'Makefile', 'README.md', 'LICENSE', '.env.example'})})


def source_record(root):
    revision = json.loads((root / 'SOURCE.json').read_text())['commit'] if (root / 'SOURCE.json').exists() else None
    return {'commit': revision or subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip(),
            'files': hashes(root, source_files(root))}


def validate_sources(config):
    for name, root in config['roots'].items():
        if source_record(Path(root)) != config['sources'][name]:
            raise ValueError(f'{name} sources changed; start a new workspace instead of mixing builds')


def stages(config):
    work = Path(config['work']); pdac = Path(config['roots']['pdac-paper'])
    model = Path(config['roots']['qspio-pdac']); prep = config['prep_python']
    py = config['python']; poolroot = config['pool_root']; tag = config['tag']
    def stage(name, command, outputs, cwd=work, env=None, inputs=()):
        return dict(name=name, command=command, outputs=list(outputs), cwd=str(cwd),
                    env=env or {}, inputs=list(inputs))
    def module(name):
        return [py, '-m', 'tools.' + name]
    yield stage('prepare', [prep, str(pdac / 'scripts/prepare_bayes_inputs.py'),
        '--analysis-root', str(work), '--output', str(work), '--model-root', str(model)],
        ['artifacts/prior.npz', 'data/calibration_targets.csv', 'data/pdac/observables.py'])
    for name, directory, extra in [('pool', 'data/rockfish/pool', []),
            ('reference-pool', 'data/rockfish/selected_flow/pool',
             ['--design', '60000', '--score', '0', '--seed', '2027', '--components', '1'])]:
        yield stage(name, module('make_pool') + ['--prior', 'artifacts/prior.npz',
            '--output', directory] + extra, [directory + '/' + p for p in ('theta.csv', 'design.npz', 'pool_meta.json')])
    yield stage('simulator-build', [prep, str(pdac / 'scripts/build_bayes_simulator.py'),
        '--model-root', str(model), '--codegen-root', config['roots']['qsp-codegen'],
        '--output', str(work / 'simulator-build')], ['simulator-build/qsp_sim', 'simulator-build/build.json'])
    yield stage('simulate', None, [])
    for name, suffix, dest, pool, arms in [
            ('reduce', '', 'data/rockfish/reduced', 'data/rockfish/pool', ARMS),
            ('reduce-reference', '_reference', 'data/rockfish/selected_flow/reduced',
             'data/rockfish/selected_flow/pool', ARMS[:1])]:
        chunks = sorted(str(p) for arm in arms for p in Path(poolroot).glob(f'{tag}{suffix}_{arm}/batch_*/chunk_*.parquet'))
        yield stage(name, [prep, '-m', 'reduce.reduce_species', '--pool-root', poolroot,
            '--tag', tag + suffix, '--out', str(work / dest), '--pool-meta',
            str(work / pool / 'pool_meta.json'), '--arms', ','.join(arms)],
            [dest + f'/train_{arm}.parquet' for arm in arms] + [dest + '/reduce_summary.json'], cwd=pdac, inputs=chunks)
    chunks = sorted(str(p) for p in Path(poolroot).glob(f'{tag}_diagnosis_bounds/batch_*/chunk_*.parquet'))
    yield stage('reduce-bounds', [prep, '-m', 'reduce.reduce_bounds', '--pool-root', poolroot,
        '--tag', tag, '--out', str(work / 'data/rockfish/diagnosis_bounds.parquet'),
        '--pool-meta', str(work / 'data/rockfish/pool/pool_meta.json')],
        ['data/rockfish/diagnosis_bounds.parquet'], cwd=pdac, inputs=chunks)
    yield stage('training-data', module('make_emulator_data'), [f'artifacts/emulator_data_{a}.npz' for a in ARMS])
    yield stage('eligibility-data', module('make_eligibility_data'), ['artifacts/emulator_data_diagnosis_screen.npz'])
    yield stage('emulator', module('train_shared_emulator'), ['artifacts/emulator_shared.npz'])
    yield stage('eligibility', module('train_eligibility'), ['artifacts/emulator_diagnosis_screen.npz'])
    yield stage('reduction', module('make_reduction'), ['artifacts/reduction_basis.npz', 'artifacts/reduction_metric.npz', 'artifacts/metric.npz'])
    yield stage('random-numbers', module('export_fit_random_numbers'), ['artifacts/reduced_random_numbers.npz'])
    for label, fit_tag, samples, seed in [('short', SHORT.removesuffix('_slim'), 20000, 0), ('long', LONG, 100000, 20260914)]:
        for chain in range(4):
            env = dict(VPOP_FIT_TAG=fit_tag, VPOP_NUM_WARMUP='4000', VPOP_NUM_SAMPLES=str(samples),
                VPOP_NUM_WALKERS='64', VPOP_SAMPLER='aies', VPOP_AIES_MOVE='de', VPOP_SAVE_FULL='0',
                VPOP_INIT_SCALE='0.5', VPOP_SEED=str(seed), SLURM_ARRAY_TASK_ID=str(chain),
                VPOP_INIT_FIT=f'artifacts/posterior_{SHORT}_chain{{chain}}.npz' if label == 'long' else '')
            yield stage(f'{label}-{chain}', [py, 'model_reduced.py'], [f'artifacts/posterior_{fit_tag}_chain{chain}.npz'], env=env)
            if label == 'short':
                yield stage(f'slim-{chain}', module('slim_pdac_fit') +
                    [f'artifacts/posterior_{fit_tag}_chain{chain}.npz', f'artifacts/posterior_{SHORT}_chain{chain}.npz'],
                    [f'artifacts/posterior_{SHORT}_chain{chain}.npz'])
    for chain in range(4):
        yield stage(f'analysis-{chain}', module('analyze_pdac_long') + ['--task', str(chain),
            '--output-dir', 'artifacts/pdac_long_analysis'],
            [f'artifacts/pdac_long_analysis/ensemble_{chain}.npz', f'artifacts/pdac_long_analysis/ensemble_{chain}.json'])
    yield stage('reports', module('analyze_pdac_long') + ['--aggregate', '--output-dir', 'artifacts/pdac_long_analysis'],
                ['artifacts/pdac_long_analysis/summary.json', 'artifacts/pdac_long_analysis/outputs.csv',
                 'artifacts/pdac_long_analysis/coordinate_diagnostics.csv'])
    yield stage('bundle', module('rebuild_pdac') + ['bundle', '--work', str(work)], ['release/manifest.json'])


def simulation_commands(c):
    script = Path(c['roots']['pdac-paper']) / 'scripts/bayes_simulations.py'
    yield shlex.join([c['prep_python'], str(script), '--work', c['work'], '--smoke', '--submit'])
    yield '# Review the smoke outputs before submitting the complete pools:'
    yield '# ' + shlex.join([c['prep_python'], str(script), '--work', c['work'], '--submit'])


def init(args):
    work = args.work.resolve()
    if work.exists():
        raise FileExistsError(work)
    parent = args.source_root.resolve()
    roots = {n: str(parent / n) for n in ('bayes-vpop', 'bayes-vpop-paper', 'pdac-paper',
                                        'qspio-pdac', 'qsp-codegen', 'qsp-hpc-tools')}
    config = dict(work=str(work), roots=roots, python=str(Path(sys.executable).absolute()),
        prep_python=str(args.prep_python.absolute()), pool_root=str(args.pool_root.resolve()),
        tag=work.name, sources={n: source_record(Path(p)) for n, p in roots.items()})
    # A source-only analysis checkout: no archived model artifacts can be inherited.
    work.mkdir(parents=True)
    for path in [*ROOT.glob('*.py'), *ROOT.glob('tools/*.py'), ROOT / 'data/fig6_savikumar.csv',
                 ROOT / 'pyproject.toml', ROOT / 'uv.lock']:
        target = work / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    config['workspace_sources'] = hashes(work, [p for p in work.rglob('*') if p.is_file()])
    write(work / 'build/config.json', config)
    (work / 'build/simulate.sh').write_text('set -euo pipefail\n' + '\n'.join(simulation_commands(config)) + '\n')
    print(f'Created {work}; run plan to see every stage and the simulation barrier.')


def ensemble_stages(config, ensemble):
    """Verify shared preparation; execute only one ensemble's outputs."""
    phase, chain = ensemble.split('-')
    shared = True
    for stage in stages(config):
        name = stage['name']
        if shared:
            yield stage, True
            shared = name != 'random-numbers'
        elif name in (f'short-{chain}', f'slim-{chain}'):
            yield stage, phase == 'long'
        elif name == f'long-{chain}' and phase == 'long':
            yield stage, False


def run_ensemble(config, ensemble):
    # Short and long phases of the same ensemble must never overlap.
    lock = Path(config['work']) / f"build/ensemble-{ensemble.split('-')[1]}.lock"
    with lock.open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'Ensemble already running: {ensemble}') from None
        run(config, None, ensemble=ensemble)


def run(config, until, ensemble=None):
    validate_sources(config)
    work = Path(config['work'])
    for name, value in config['workspace_sources'].items():
        if digest(work / name) != value:
            raise ValueError(f'Workspace source changed: {name}')
    preparation = work / 'build/prepare.json'
    if preparation.exists():
        p = work / 'data/pdac/observables.py'
        expected = dict(schema_version=1, release='unreleased-build', files={
            'data/pdac/observables.py': dict(sha256=digest(p), size=p.stat().st_size, profile='inputs')})
        if json.loads((work / 'config/pdac_bundle.json').read_text()) != expected:
            raise ValueError('Workspace observables manifest changed')
    env = {k: v for k, v in os.environ.items() if not k.startswith('VPOP_')}
    env.update(PYTHONPATH=os.pathsep.join([str(work), str(Path(config['roots']['bayes-vpop']) / 'src'),
               str(Path(config['roots']['qsp-codegen']) / 'src'), config['roots']['qsp-hpc-tools']]),
               SLURM_ARRAY_TASK_ID='0', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               PYTHONUNBUFFERED='1')
    environment = subprocess.check_output([config['python'], '-c',
        'import importlib.metadata,json,platform; print(json.dumps({"python":platform.python_version(),"packages":sorted((d.metadata["Name"],d.version) for d in importlib.metadata.distributions())},sort_keys=True))'], text=True)
    site = hashlib.sha256(str(work).encode()).hexdigest()[:12]
    environment_path = work / f'build/environment-{site}.json'
    if environment_path.exists() and environment_path.read_text() != environment:
        raise ValueError('Analysis environment changed; start a new workspace')
    if ensemble and not environment_path.exists():
        raise ValueError('Complete shared preparation before submitting ensembles')
    if not environment_path.exists():
        environment_path.write_text(environment)
    prep_environment = subprocess.check_output([config['prep_python'], '-c',
        'import importlib.metadata,json,platform; print(json.dumps({"python":platform.python_version(),"packages":sorted((d.metadata["Name"],d.version,(d.read_text("direct_url.json") or "")) for d in importlib.metadata.distributions())},sort_keys=True))'], text=True)
    prep_path = work / f'build/preparation-environment-{site}.json'
    if prep_path.exists() and prep_path.read_text() != prep_environment:
        raise ValueError('Preparation environment changed; start a new workspace')
    if ensemble and not prep_path.exists():
        raise ValueError('Complete shared preparation before submitting ensembles')
    if not prep_path.exists():
        prep_path.write_text(prep_environment)
    selected = ensemble_stages(config, ensemble) if ensemble else ((s, False) for s in stages(config))
    for stage, verify_only in selected:
        name = stage['name']; receipt = work / f'build/{name}.json'
        if name in config.get('imported', {}):
            validate_imported(config, stage)
            print(f'{name}: verified upstream output', flush=True)
            if name == until:
                break
            continue
        if name == 'simulate' and 'reduce-bounds' in config.get('imported', {}):
            continue
        if name == 'simulate':
            verify_simulations(work)
            missing = [s['name'] for s in stages(config) if s['name'].startswith('reduce') and not s['inputs']]
            if missing:
                raise RuntimeError('Simulation barrier: missing chunks for ' + ', '.join(missing) +
                    '. See build/simulate.sh; run with the workspace at the same path on the cluster. '
                    'The reducers subsequently require the complete pool, including diagnosis bounds.')
            if name == until:
                break
            continue
        inputs = {p: digest(p) for p in stage['inputs']}
        if receipt.exists():
            saved = json.loads(receipt.read_text())
            if saved['stage'] != stage or saved['inputs'] != inputs:
                raise ValueError(f'{name}: recipe or raw simulation inputs changed')
            for p, value in saved['outputs'].items():
                if not (work / p).is_file() or digest(work / p) != value:
                    raise ValueError(f'{name}: missing/changed output {p}')
            print(f'{name}: current', flush=True)
        else:
            if verify_only:
                raise FileNotFoundError(f'Missing prerequisite receipt: {name}')
            if any((work / p).exists() for p in stage['outputs']):
                raise FileExistsError(f'{name}: unrecorded/partial output; inspect it and use a new workspace')
            print(f'{name}: running', flush=True)
            with (work / f'build/{name}.log').open('w') as log:
                subprocess.run(stage['command'], cwd=stage['cwd'], env={**env, **stage['env']},
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            outputs = hashes(work, [work / p for p in stage['outputs']])
            write(receipt, dict(stage=stage, inputs=inputs, outputs=outputs))
            if name == 'prepare':
                p = work / 'data/pdac/observables.py'
                write(work / 'config/pdac_bundle.json', dict(schema_version=1, release='unreleased-build',
                    files={'data/pdac/observables.py': dict(sha256=digest(p), size=p.stat().st_size, profile='inputs')}))
        if name == until:
            break


def bundle(config):
    validate_sources(config)
    work = Path(config['work'])
    files = {}
    for stage in stages(config):
        if stage['name'] in ('simulate', 'bundle'):
            continue
        if stage['name'] in config.get('imported', {}):
            validate_imported(config, stage)
            continue
        receipt = json.loads((work / f"build/{stage['name']}.json").read_text())
        if receipt['stage'] != stage or receipt['inputs'] != {p: digest(p) for p in stage['inputs']}:
            raise ValueError(f"Stale receipt: {stage['name']}")
        for name, value in receipt['outputs'].items():
            if digest(work / name) != value:
                raise ValueError(f'Changed build output: {name}')
    inputs = ('data/calibration_targets.csv', 'data/fig6_savikumar.csv', 'data/pdac/observables.py',
              'artifacts/prior.npz', 'artifacts/emulator_shared.npz', 'artifacts/emulator_diagnosis_screen.npz',
              'artifacts/reduction_basis.npz', 'artifacts/reduction_metric.npz', 'artifacts/reduced_random_numbers.npz')
    for name in inputs:
        files[name] = 'inputs'
    for tag in (SHORT, LONG):
        for chain in range(4):
            files[f'artifacts/posterior_{tag}_chain{chain}.npz'] = 'posteriors'
    for path in (work / 'artifacts/pdac_long_analysis').iterdir():
        if path.suffix in ('.npz', '.json', '.csv'):
            files[str(path.relative_to(work))] = 'reports'
    output = work / 'release'
    output.mkdir()  # A failed or previous export is never silently overwritten.
    records = {}
    for name, profile in files.items():
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(work / name, target)
        records[name] = dict(sha256=digest(target), size=target.stat().st_size, profile=profile)
    shutil.copytree(work / 'build', output / 'build')
    write(output / 'manifest.json', dict(schema_version=1, release=config['tag'], files=records,
        provenance=dict(artifact_status='Rebuilt by the recorded source workflow; scientific validation against the paper is still required',
                        build_records=hashes(output, [p for p in (output / 'build').rglob('*') if p.is_file()]),
                        sources=config['sources'])))
    print(f'Exported candidate bundle to {output}; the selected paper release is unchanged')


def validate_imported(config, stage):
    work = Path(config['work'])
    name = stage['name']
    receipt = work / f'build/{name}.json'
    if digest(receipt) != config['imported'][name]:
        raise ValueError(f'Changed upstream receipt: {name}')
    outputs = json.loads(receipt.read_text())['outputs']
    if set(outputs) != set(stage['outputs']):
        raise ValueError(f'Changed upstream output contract: {name}')
    for path, value in outputs.items():
        if digest(work / path) != value:
            raise ValueError(f'Changed upstream output: {path}')


def handoff(config):
    """Seal the CPU outputs before copying this workspace to the GPU cluster."""
    validate_sources(config)
    work = Path(config['work'])
    imported = {}
    for stage in stages(config):
        if stage['name'] == 'simulate':
            continue
        path = work / f"build/{stage['name']}.json"
        receipt = json.loads(path.read_text())
        if receipt['stage'] != stage or receipt['inputs'] != {p: digest(p) for p in stage['inputs']}:
            raise ValueError(f"Stale CPU inputs: {stage['name']}")
        imported[stage['name']] = digest(path)
        validate_imported({**config, 'imported': imported}, stage)
        if stage['name'] == 'eligibility-data':
            break
    files = [p for p in work.rglob('*') if p.is_file() and '__pycache__' not in p.parts
             and p.name != 'handoff.json']
    write(work / 'handoff.json', dict(files=hashes(work, files), imported=imported))
    print('CPU handoff sealed. Copy this workspace and the pinned source checkouts to Delta, then adopt.')


def adopt(config, args):
    work = args.work.resolve()
    transfer = json.loads((work / 'handoff.json').read_text())
    for name, value in transfer['files'].items():
        path = work / name
        if not path.resolve().is_relative_to(work) or digest(path) != value:
            raise ValueError(f'Missing/changed handoff file: {name}')
    roots = {name: str(args.source_root.resolve() / name) for name in config['roots']}
    updated = {**config, 'roots': roots, 'work': str(work), 'python': str(Path(sys.executable).absolute()),
               'prep_python': str(args.prep_python.absolute()), 'imported': transfer['imported']}
    validate_sources(updated)
    write(work / 'build/rockfish-config.json', config)
    write(work / 'build/config.json', updated)
    print('Verified CPU handoff; training and inference can resume on Delta.')


def verify_simulations(work):
    path = work / 'build/simulation/plan.json'
    if not path.exists():
        raise RuntimeError('Simulation barrier: stage and submit the Rockfish arrays with build/simulate.sh')
    for batch in json.loads(path.read_text()):
        plan = Path(batch['plan'])
        specification = json.loads(plan.read_text())
        for name, value in specification['input_sha256'].items():
            if digest(name) != value:
                raise ValueError(f'Changed simulation source: {name}')
        for task in range(batch['tasks']):
            receipt = plan.with_name(f'{plan.stem}-task-{task}.json')
            if not receipt.exists():
                raise RuntimeError(f'Simulation barrier: unfinished chunk {receipt}')
            record = json.loads(receipt.read_text())
            if record['plan_sha256'] != digest(plan) or record['inputs'] != specification['input_sha256']:
                raise ValueError(f'Changed simulation plan: {plan}')
            for name, value in record['outputs'].items():
                if digest(name) != value:
                    raise ValueError(f'Changed simulation output: {name}')


def snapshot(args):
    """Make portable source trees, including current uncommitted implementation."""
    destination = args.work.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    for name in ('bayes-vpop', 'bayes-vpop-paper', 'pdac-paper', 'qspio-pdac', 'qsp-codegen', 'qsp-hpc-tools'):
        root = args.source_root.resolve() / name
        record = source_record(root)
        for relative in record['files']:
            target = destination / name / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / relative, target)
        write(destination / name / 'SOURCE.json', record)
    print(f'Portable source snapshots: {destination}')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=('init', 'plan', 'run', 'bundle', 'handoff', 'adopt', 'snapshot'))
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--prep-python', type=Path, default=Path(os.environ.get('BAYES_PREP_PYTHON', ROOT.parent / 'pdac-paper/.venv/bin/python')))
    ap.add_argument('--pool-root', type=Path, default=Path(os.environ['BAYES_POOL_ROOT']) if os.environ.get('BAYES_POOL_ROOT') else None)
    ap.add_argument('--source-root', type=Path, default=Path(os.environ.get('BAYES_SOURCE_ROOT', ROOT.parent)))
    ap.add_argument('--until')
    ap.add_argument('--ensemble', choices=[f'{phase}-{i}' for phase in ('short', 'long') for i in range(4)],
                    help='Run only this ensemble after verifying completed prerequisites')
    args = ap.parse_args()
    if args.ensemble and (args.action != 'run' or args.until):
        ap.error('--ensemble requires run and cannot be combined with --until')
    if args.action == 'snapshot':
        snapshot(args)
        return
    if args.action == 'init':
        if args.pool_root is None:
            ap.error('init requires --pool-root or BAYES_POOL_ROOT in your local environment')
        init(args)
        return
    config = json.loads((args.work / 'build/config.json').read_text())
    if args.action == 'adopt':
        adopt(config, args)
        return
    if args.action == 'handoff':
        handoff(config)
        return
    if args.action == 'bundle':
        bundle(config)
        return
    names = [s['name'] for s in stages(config)]
    if args.until and args.until not in names:
        ap.error(f'Unknown stage {args.until}; choose from {names}')
    if args.action == 'plan':
        for stage in stages(config):
            print(stage['name'] + ': ' + (shlex.join(stage['command']) if stage['command'] else 'QSP cluster; build/simulate.sh'))
    elif args.ensemble:
        run_ensemble(config, args.ensemble)
    else:
        run(config, args.until)


if __name__ == '__main__':
    main()
