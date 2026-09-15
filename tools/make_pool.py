"""Generate a fresh simulation pool from the bundled prior, without legacy code."""

import argparse
import json
from pathlib import Path

import jax
import numpy as np

from bayes_vpop.pool import training_pool
from tools.pdac_bundle import verify_file, sha256
from tools.provenance import model_sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New pool directory')
    parser.add_argument('--prior', type=Path, help='Explicit new prior; defaults to the pinned release prior')
    parser.add_argument('--design', type=int, default=131072)
    parser.add_argument('--score', type=int, default=8192)
    parser.add_argument('--seed', type=int, default=2025)
    parser.add_argument('--components', type=int, default=32)
    args = parser.parse_args()
    prior_path = args.prior if args.prior else verify_file('artifacts/prior.npz')
    if args.output.exists():
        raise FileExistsError(args.output)
    jax.config.update('jax_enable_x64', True)
    with np.load(prior_path, allow_pickle=False) as prior:
        names = prior['names'].tolist()
        theta, component = training_pool(
            prior['mu_0'], prior['L_sigma_1'], prior['omega_0'], prior['L_R'],
            logit=prior['logit'] if 'logit' in prior else None,
            n_design=args.design, n_score=args.score, seed=args.seed,
            n_components=args.components,
        )
    args.output.mkdir(parents=True)
    np.savetxt(args.output / 'theta.csv', np.column_stack([np.arange(len(theta)), theta]),
               delimiter=',', header='sample_index,' + ','.join(names), comments='',
               fmt=['%d'] + ['%.17g'] * len(names))
    np.savez(args.output / 'design.npz', component=component,
             score_index=np.arange(args.design, len(theta)))
    (args.output / 'pool_meta.json').write_text(json.dumps({
        'prior_sha256': sha256(prior_path), 'seed': args.seed,
        'n_design': args.design, 'n_score': args.score,
        'n_total': len(theta), 'n_components': args.components,
        'model_sources': model_sources(),
    }, indent=2) + '\n')
    print(f'Saved {len(theta)} patients to {args.output}')


if __name__ == '__main__':
    main()
