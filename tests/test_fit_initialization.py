import tempfile
import unittest
from pathlib import Path

import numpy as np

from fit_initialization import file_sha256, load_fit_positions, sampling_seed


class FitInitializationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.basis = self.root / "basis.npz"
        np.savez(self.basis, B_mu=np.eye(2), B_w=np.eye(1))
        self.path = self.root / "fit.npz"
        self.mu = np.arange(32.).reshape(4, 4, 2)
        self.width = np.arange(16.).reshape(4, 4, 1)
        self.write()

    def write(self, **changes):
        arrays = dict(walker_c_mu=self.mu, walker_c_w=self.width,
                      basis_sha256=file_sha256(self.basis), sampling_seed=11,
                      ensemble_index=0)
        arrays.update(changes)
        np.savez(self.path, **arrays)

    def load(self, **changes):
        options = dict(walkers=4, centers=2, widths=1, basis_path=self.basis,
                       seed=21, chain=0)
        options.update(changes)
        return load_fit_positions(self.path, **options)

    def test_last_saved_iteration_and_provenance(self):
        positions, metadata = self.load()
        np.testing.assert_array_equal(positions['c_mu'], self.mu[:, -1])
        np.testing.assert_array_equal(positions['c_w'], self.width[:, -1])
        self.assertEqual(metadata['initial_saved_iteration'], 3)
        self.assertTrue(metadata['initial_basis_verified'])
        self.assertEqual(metadata['initial_fit_sha256'], file_sha256(self.path))

    def test_seed_offset_and_explicit_restart_seed(self):
        self.assertEqual(sampling_seed(None, 3), 3)
        self.assertEqual(sampling_seed('100', 3, from_fit=True), 103)
        for seed in (None, '-1', str(2**32)):
            with self.assertRaises(ValueError):
                sampling_seed(seed, 3, from_fit=True)
        with self.assertRaisesRegex(ValueError, 'fresh'):
            self.load(seed=11)

    def test_reject_incompatible_archives(self):
        for changes in (
            dict(walker_c_mu=np.zeros((5, 4, 2))),
            dict(walker_c_mu=np.zeros((4, 4, 3))),
            dict(walker_c_mu=np.zeros((4, 0, 2))),
            dict(walker_c_w=np.zeros((4, 3, 1))),
            dict(walker_c_mu=np.full((4, 4, 2), np.nan)),
            dict(basis_sha256='different'), dict(ensemble_index=1),
        ):
            with self.subTest(changes=list(changes)):
                self.write(**changes)
                with self.assertRaises(ValueError):
                    self.load()

    def test_legacy_archive_warns_but_loads(self):
        np.savez(self.path, walker_c_mu=self.mu, walker_c_w=self.width)
        with self.assertWarnsRegex(UserWarning, 'no basis fingerprint'):
            positions, metadata = self.load()
        self.assertFalse(metadata['initial_basis_verified'])
        np.testing.assert_array_equal(positions['c_mu'], self.mu[:, -1])
        with self.assertRaisesRegex(ValueError, 'fresh'):
            self.load(seed=0)


if __name__ == '__main__':
    unittest.main()
