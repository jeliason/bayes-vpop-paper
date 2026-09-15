"""Export or check the fitted calibration table against the canonical PDAC corpus.

The table is a release artifact. Values, cohort membership, and cohort sizes
come from pdac-paper; emulator columns and the growth likelihood transform are
choices of this methods paper. Existing files are never overwritten.
"""

import argparse
import csv
import sys
from pathlib import Path

from tools.observable_definitions import TARGETS
from tools.pdac_source import checkout
from tools.validate_calibration import DEFAULT_TABLE, read_rows, validate_rows

FIELDS = ('scenario', 'cohort_id', 'n', 'target_id', 'observable', 'type', 'q', 'transform', 'value')


def canonical_rows():
    pdac = checkout('pdac-paper', 'PDAC_PAPER_ROOT')
    legacy = checkout('vpop', 'VPOP_ROOT')
    sys.path[:0] = [str(pdac), str(legacy / 'src')]
    from campaign.config import load_config
    from campaign.stages.corpus import build

    corpus, _, _ = build(load_config(pdac / 'campaign/campaign.yaml'))
    registry = corpus.cohorts.as_dict()
    columns = {target: i for i, target in enumerate(TARGETS)}
    rows = []
    for item in sorted(corpus.rows, key=lambda row: (registry[row.cohort_id].scenarios[0], row.cohort_id, row.readout)):
        scenarios = registry[item.cohort_id].scenarios
        if len(scenarios) != 1:
            raise ValueError(f'The fitted table requires a single scenario: {item.cohort_id}')
        kind, q = str(item.stat), item.p
        if kind == 'quantile' and q == .5:
            kind, q = 'median', None
        transform = item.scale
        if item.readout == 'tumor_diameter_growth_cm_per_year' and kind == 'mean':
            transform = 'identity'
        rows.append(dict(zip(FIELDS, (
            scenarios[0], item.cohort_id, str(item.n), item.readout,
            str(columns[item.readout]), kind, '' if q is None else str(q),
            transform, str(item.value),
        ))))
    validate_rows(rows)
    return rows


def check_table(expected, actual):
    # Compare row order too: it defines the bootstrap covariance blocks.
    if len(expected) != len(actual):
        raise ValueError('Canonical corpus and fitted table have different row counts')
    for line, (left, right) in enumerate(zip(expected, actual), 2):
        for field in FIELDS:
            a, b = left[field], right[field]
            equal = float(a) == float(b) if field in {'value', 'q'} and a and b else a == b
            if not equal:
                raise ValueError(f'Calibration drift at line {line}, {field}: canonical={a}, fitted={b}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', type=Path, metavar='TABLE', nargs='?', const=DEFAULT_TABLE)
    parser.add_argument('--output', type=Path, help='New CSV path; refuses overwrite')
    args = parser.parse_args()
    if bool(args.check) == bool(args.output):
        parser.error('choose --check [TABLE] or --output NEW_TABLE')
    rows = canonical_rows()
    if args.check:
        check_table(rows, read_rows(args.check))
        print(f'Canonical PDAC corpus matches all {len(rows)} fitted calibration rows')
    else:
        with args.output.open('x', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
