"""Check or copy the bundle's frozen calibration table; no canonical checkout needed.

Canonical evidence validation belongs to pdac-paper/scripts/export_bayes_bundle.py.
"""

import argparse
from pathlib import Path
import shutil

from tools.pdac_bundle import verify_file, sha256, load_manifest
from tools.validate_calibration import DEFAULT_TABLE

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--check', type=Path, metavar='TABLE', nargs='?', const=DEFAULT_TABLE)
    group.add_argument('--output', type=Path, help='New CSV path; refuses overwrite')
    args = parser.parse_args()
    if args.check:
        expected = load_manifest()['files']['data/calibration_targets.csv']['sha256']
        if sha256(args.check) != expected:
            raise ValueError('Calibration table differs from the selected PDAC bundle')
        print('Calibration table matches the canonical-checked release snapshot')
    else:
        source = verify_file('data/calibration_targets.csv')
        with source.open('rb') as stream, args.output.open('xb') as output:
            shutil.copyfileobj(stream, output)


if __name__ == '__main__':
    main()
