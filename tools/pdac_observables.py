"""Canonical generated PDAC species with the methods paper's MDSC readout."""

import hashlib
import importlib.util
import json

from tools.pdac_source import ROOT, checkout

_PATH = checkout('pdac-paper', 'PDAC_PAPER_ROOT') / 'campaign/generated/observables.py'
_EXPECTED = json.loads((ROOT / 'config/pdac_sources.json').read_text())['files'][
    'campaign/generated/observables.py']
if hashlib.sha256(_PATH.read_bytes()).hexdigest() != _EXPECTED:
    raise ValueError('Canonical PDAC observables changed; review parity before updating pdac_sources.json')
_spec = importlib.util.spec_from_file_location('_canonical_pdac_observables', _PATH)
_source = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_source)
STATES, CONSTANTS = _source.STATES, _source.CONSTANTS


def observables(states, constants=CONSTANTS):
    result = _source.observables(states, constants)
    # Preserve the historical SI round trip exactly.
    result['V_T.MDSC'] = states['V_T.MDSC'] * 1.66053872801495e-24 / 1.66053872801495e-24
    return result
