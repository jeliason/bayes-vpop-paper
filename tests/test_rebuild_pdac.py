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

    def test_independent_ensemble_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            config = self.config(Path(folder))
            short = list(build.ensemble_stages(config, 'short-2'))
            long = list(build.ensemble_stages(config, 'long-2'))
        self.assertEqual([s['name'] for s, verify in short if not verify], ['short-2', 'slim-2'])
        self.assertEqual([s['name'] for s, verify in long if not verify], ['long-2'])
        self.assertEqual([s['name'] for s, verify in long][-3:], ['short-2', 'slim-2', 'long-2'])
        self.assertTrue(all(verify for s, verify in long[:-1]))
        self.assertIn('random-numbers', [s['name'] for s, verify in short if verify])

    def test_ensemble_refuses_missing_prerequisite_without_writes(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            config = self.config(work)
            config['workspace_sources'] = {}
            config['roots'].update({'bayes-vpop': folder, 'qsp-hpc-tools': folder})
            site = build.hashlib.sha256(str(work).encode()).hexdigest()[:12]
            (work / 'build').mkdir()
            envs = [work / f'build/{prefix}-{site}.json' for prefix in
                    ('environment', 'preparation-environment')]
            for path in envs:
                path.write_text('{}')
            times = [path.stat().st_mtime_ns for path in envs]
            prerequisite = dict(name='random-numbers', inputs=[], outputs=['draws.npz'])
            with patch.object(build, 'validate_sources'), \
                 patch.object(build, 'ensemble_stages', return_value=[(prerequisite, True)]), \
                 patch.object(build.subprocess, 'check_output', return_value='{}'), \
                 patch.object(build.subprocess, 'run') as execute:
                with self.assertRaisesRegex(FileNotFoundError, 'Missing prerequisite'):
                    build.run(config, None, ensemble='short-1')
                execute.assert_not_called()
            self.assertEqual(times, [path.stat().st_mtime_ns for path in envs])

    def test_duplicate_ensemble_is_locked(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            (work / 'build').mkdir()
            config = self.config(work)
            with (work / 'build/ensemble-2.lock').open('a') as lock:
                build.fcntl.flock(lock, build.fcntl.LOCK_EX | build.fcntl.LOCK_NB)
                with patch.object(build, 'run') as run:
                    with self.assertRaisesRegex(RuntimeError, 'already running'):
                        build.run_ensemble(config, 'long-2')
                    run.assert_not_called()
            with patch.object(build, 'run') as run:
                build.run_ensemble(config, 'short-2')
                run.assert_called_once_with(config, None, ensemble='short-2')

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
            stage = dict(name='eligibility-data', command=['prepare'], outputs=['reduced.parquet'], inputs=[])
            config = dict(work=str(work), roots={}, sources={})
            build.write(work / 'build/config.json', config)
            build.write(work / 'build/eligibility-data.json', dict(stage=stage, inputs={}, outputs={'reduced.parquet': build.digest(output)}))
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

    def test_handoff_requires_training_data(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(build, 'validate_sources'):
            config = self.config(Path(folder))
            stages = [dict(name=name, outputs=[], inputs=[]) for name in
                      ('reduce-bounds', 'training-data', 'eligibility-data')]
            build.write(Path(folder) / 'build/reduce-bounds.json',
                        dict(stage=stages[0], inputs={}, outputs={}))
            with patch.object(build, 'stages', return_value=iter(stages)):
                with self.assertRaises(FileNotFoundError):
                    build.handoff(config)
            self.assertFalse((Path(folder) / 'handoff.json').exists())

    def test_missing_simulation_receipt_stops_rebuild(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            plan = work / 'build/simulation/training.json'
            build.write(plan, dict(input_sha256={}, worker={}))
            build.write(work / 'build/simulation/plan.json', [dict(plan=str(plan), tasks=1)])
            with self.assertRaisesRegex(RuntimeError, 'unfinished chunk'):
                build.verify_simulations(work)
