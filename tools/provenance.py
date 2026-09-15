"""Identify the installed model source used by a new analysis run."""

import hashlib
from pathlib import Path

import bayes_vpop


def model_sources():
    root = Path(bayes_vpop.__file__).parent
    return {f"bayes_vpop/{p.name}": hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.glob("*.py"))}
