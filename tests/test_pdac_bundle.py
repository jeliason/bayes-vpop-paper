import json
from pathlib import Path
import tempfile
import unittest

from tools.pdac_bundle import export, install, load_manifest, sha256, verify


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.bundle = self.root / 'bundle'
        self.destination = self.root / 'paper'
        self.bundle.mkdir()
        files = {}
        for name, profile, content in [('data/table.csv', 'inputs', b'a,b\n1,2\n'),
                                       ('artifacts/fit.npz', 'posteriors', b'archive')]:
            path = self.bundle / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            files[name] = {'sha256': sha256(path), 'size': len(content), 'profile': profile}
        self.manifest = {'schema_version': 1, 'release': 'test', 'files': files}
        (self.bundle / 'manifest.json').write_text(json.dumps(self.manifest))

    def test_install_is_idempotent_and_profile_specific(self):
        self.assertEqual(install(self.bundle, self.destination, 'inputs', self.manifest), 1)
        self.assertFalse((self.destination / 'artifacts/fit.npz').exists())
        self.assertEqual(install(self.bundle, self.destination, 'inputs', self.manifest), 0)
        verify(self.destination, 'inputs', self.manifest)

    def test_corrupt_input_prevents_any_installation(self):
        (self.bundle / 'artifacts/fit.npz').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Missing or changed'):
            install(self.bundle, self.destination, 'all', self.manifest)
        self.assertFalse(self.destination.exists())

    def test_conflicting_destination_is_preserved(self):
        target = self.destination / 'artifacts/fit.npz'
        target.parent.mkdir(parents=True)
        target.write_bytes(b'existing results')
        with self.assertRaises(ValueError):
            install(self.bundle, self.destination, 'all', self.manifest)
        self.assertEqual(target.read_bytes(), b'existing results')
        self.assertFalse((self.destination / 'data/table.csv').exists())

    def test_manifest_substitution_rejected(self):
        (self.bundle / 'manifest.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'checked-in'):
            install(self.bundle, self.destination, manifest=self.manifest)

    def test_unsafe_paths_rejected(self):
        for name in ['../outside', '/outside', 'data/../../outside']:
            changed = dict(self.manifest, files={name: next(iter(self.manifest['files'].values()))})
            path = self.root / 'unsafe.json'
            path.write_text(json.dumps(changed))
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'Unsafe bundle path'):
                load_manifest(path)

    def test_symlink_cannot_escape_destination(self):
        self.destination.mkdir()
        (self.destination / 'data').symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'escapes'):
            install(self.bundle, self.destination, 'inputs', self.manifest)

    def test_missing_input_is_rejected(self):
        (self.bundle / 'data/table.csv').unlink()
        with self.assertRaisesRegex(ValueError, 'Missing or changed'):
            verify(self.bundle, 'inputs', self.manifest)

    def test_changes_after_installation_are_detected(self):
        install(self.bundle, self.destination, 'inputs', self.manifest)
        (self.destination / 'data/table.csv').write_bytes(b'a,b\n2,1\n')
        with self.assertRaisesRegex(ValueError, 'Missing or changed'):
            verify(self.destination, 'inputs', self.manifest)

    def test_unknown_profile_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Unknown or empty'):
            verify(self.bundle, 'typo', self.manifest)


class ExportTests(unittest.TestCase):
    setUp = BundleTests.setUp
    def test_export_contains_only_selected_files_and_round_trips(self):
        (self.bundle / 'old-experiment.npz').write_bytes(b'excluded')
        output = self.root / 'release'
        self.assertEqual(export(self.bundle, output, self.manifest), 2)
        self.assertFalse((output / 'old-experiment.npz').exists())
        self.assertEqual(install(output, self.destination, 'all', self.manifest), 2)
        verify(self.destination, 'all', self.manifest)
        with self.assertRaises(FileExistsError):
            export(self.bundle, output, self.manifest)

    def test_failed_export_does_not_publish_release(self):
        (self.bundle / 'data/table.csv').write_bytes(b'changed')
        output = self.root / 'release'
        with self.assertRaises(ValueError):
            export(self.bundle, output, self.manifest)
        self.assertFalse(output.exists())

    def test_export_materializes_verified_source_symlinks(self):
        source = self.bundle / 'data/table.csv'
        outside = self.root / 'shared.csv'
        source.rename(outside)
        source.symlink_to(outside)
        output = self.root / 'release'
        export(self.bundle, output, self.manifest)
        self.assertFalse((output / 'data/table.csv').is_symlink())
        verify(output, 'all', self.manifest)
