"""Read the hash-pinned generated PDAC species supplied by the input bundle."""

import importlib.util

from tools.pdac_bundle import verify_file

_PATH = verify_file('data/pdac/observables.py')
_spec = importlib.util.spec_from_file_location('_bundled_pdac_observables', _PATH)
_source = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_source)
STATES, CONSTANTS = _source.STATES, _source.CONSTANTS


def observables(states, constants=CONSTANTS):
    result = _source.observables(states, constants)
    # Preserve the methods paper's historical SI round trip for its extra output.
    result['V_T.MDSC'] = states['V_T.MDSC'] * 1.66053872801495e-24 / 1.66053872801495e-24
    return result
