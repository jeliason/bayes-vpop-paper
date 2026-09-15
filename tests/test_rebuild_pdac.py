"""Rebuild state must reject changed data and retain the complete dependency chain."""
import json
from pathlib import Path
import tempfile
import shutil
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import rebuild_pdac as build


class RebuildTests(unittest.TestCase):
    def config(self, work):
        return dict(work=str(work), python='python', prep_python='prep-python',
            pool_root=str(work / 'raw'), tag='new', sources={},
            roots={name: str(work / name) for name in ('pdac-paper', 'qspio-pdac', 'qsp-codegen')})

    def test_complete_chain_and_initialization(self):
        with tempfile.TemporaryDirectory() as folder:
            stages = list(build.stages(self.config(Path(folder))))
        by_name = {s['name']: s for s in stages}
        self.assertNotIn('--legacy-root', by_name['prepare']['command'])
        self.assertIn('reference-pool', by_name)
        self.assertIn('reduce-reference', by_name)
        self.assertIn('reduce-bounds', by_name)
        for i in range(4):
            self.assertEqual(by_name[f'short-{i}']['env']['VPOP_INIT_FIT'], '')
            self.assertIn(build.SHORT, by_name[f'long-{i}']['env']['VPOP_INIT_FIT'])
            self.assertLess(stages.index(by_name[f'slim-{i}']), stages.index(by_name[f'long-{i}']))
        self.assertEqual(stages[-1]['name'], 'bundle')

    def test_bundle_refuses_missing_build_receipts(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(build, 'validate_sources'):
            config = self.config(Path(folder))
            with self.assertRaises(FileNotFoundError):
                build.bundle(config)
            self.assertFalse((Path(folder) / 'release').exists())

    def test_source_snapshot_detects_modification(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'code.py').write_text('first')
            build.write(root / 'SOURCE.json', {'commit': 'a' * 40, 'files': {'code.py': build.digest(root / 'code.py')}})
            original = build.source_record(root)
            config = dict(roots={'source': str(root)}, sources={'source': original})
            build.validate_sources(config)
            (root / 'code.py').write_text('second')
            with self.assertRaisesRegex(ValueError, 'sources changed'):
                build.validate_sources(config)

    def test_handoff_relocation_and_corruption(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder) / 'rockfish'
            work.mkdir()
            output = work / 'reduced.parquet'
            output.write_bytes(b'complete simulation output')
            stage = dict(name='reduce-bounds', command=['reduce'], outputs=['reduced.parquet'], inputs=[])
            config = dict(work=str(work), roots={}, sources={})
            build.write(work / 'build/config.json', config)
            build.write(work / 'build/reduce-bounds.json', dict(stage=stage, inputs={}, outputs={'reduced.parquet': build.digest(output)}))
            with patch.object(build, 'stages', return_value=iter([stage])):
                build.handoff(config)
            destination = Path(folder) / 'delta'
            shutil.copytree(work, destination)
            args = SimpleNamespace(work=destination, source_root=Path(folder), prep_python=Path('/usr/bin/python3'))
            build.adopt(config, args)
            adopted = json.loads((destination / 'build/config.json').read_text())
            build.validate_imported(adopted, stage)
            (destination / 'reduced.parquet').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'Changed upstream output'):
                build.validate_imported(adopted, stage)

    def test_missing_simulation_receipt_stops_rebuild(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            plan = work / 'build/simulation/training.json'
            build.write(plan, dict(input_sha256={}, worker={}))
            build.write(work / 'build/simulation/plan.json', [dict(plan=str(plan), tasks=1)])
            with self.assertRaisesRegex(RuntimeError, 'unfinished chunk'):
                build.verify_simulations(work)
