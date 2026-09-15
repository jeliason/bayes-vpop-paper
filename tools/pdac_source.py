"""Locate canonical PDAC inputs in sibling repositories or explicit overrides."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def checkout(name, variable):
    if variable in os.environ:
        path = Path(os.environ[variable]).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f'{variable} is not a directory: {path}')
        return path
    for parent in (ROOT.parent, ROOT.parent.parent):
        path = parent / name
        if path.is_dir():
            return path
    raise FileNotFoundError(f'Set {variable} to the {name} checkout')
