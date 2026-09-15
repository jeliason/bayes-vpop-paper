"""Retain every tenth short-fit draw for the paper's initialization comparison."""
import argparse
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with np.load(args.source, allow_pickle=False) as fit:
        arrays = {k: fit[k] for k in fit.files if fit[k].ndim == 0}
        for k in ('walker_c_mu', 'walker_c_w'):
            arrays[k] = fit[k][:, ::10]
        arrays['samples_per_walker'] = arrays['walker_c_mu'].shape[1]
    np.savez_compressed(args.output, **arrays)


if __name__ == '__main__':
    main()
