"""Run the reference n=30 selection extension and matching calibration checks."""
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'artifacts/small_model/vpop_reference_middle'


def run_selection(job):
    index, seed, weighting = job
    prefix = 'vpop' if weighting == 'equal' else 'vpop_weighted'
    output = OUTPUT / f'{prefix}_{index:03d}_{seed}.json'
    if output.exists():
        raise FileExistsError(output)
    with (OUTPUT / f'run_{index}_{seed}_{weighting}.log').open('w') as log:
        subprocess.run([sys.executable, '-m', 'tools.fit_small_vpop', str(index),
                        '--seed-index', str(seed), '--weighting', weighting,
                        '--emulator', 'artifacts/small_model/emulator_original.npz',
                        '--output-dir', str(OUTPUT)], cwd=ROOT, stdout=log,
                       stderr=subprocess.STDOUT, check=True,
                       env={**os.environ, 'OPENBLAS_NUM_THREADS':'1', 'OMP_NUM_THREADS':'1'})


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    jobs=[(i,s,w) for i in range(30,60) for s in range(3)
          for w in ('equal','prevalence')]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        for count, _ in enumerate(executor.map(run_selection,jobs),1):
            if count % 6 == 0:
                print(f'{count}/{len(jobs)} selection fits completed',flush=True)
    from tools.compare_vpop_calibration import digest, evaluate
    directory = ROOT / 'artifacts/small_model/vpop_calibration'
    directory.mkdir(parents=True, exist_ok=True)
    for index in range(30,60):
        path = directory / f'bayes_{index:03d}.json'
        if path.exists():
            report = json.loads(path.read_text())
            if not all(digest(ROOT/p)==h for p,h in report['source_sha256'].items()):
                raise ValueError(f'Stale calibration report: {path}')
            continue
        path.write_text(json.dumps(evaluate(index),indent=2)+'\n')
        print(f'calibration {index} completed',flush=True)


if __name__ == '__main__':
    main()
