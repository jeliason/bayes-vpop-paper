import unittest

import numpy as np

from small_model import REFERENCE_PARAMETERS, rhs, simulate


class SmallModelTest(unittest.TestCase):
    def test_zero_state_is_stationary_without_treatment(self):
        np.testing.assert_array_equal(
            rhs(0.0, np.zeros(3), REFERENCE_PARAMETERS), np.zeros(3)
        )

    def test_reference_derivative(self):
        derivative = rhs(0.0, np.array([2e4, 1e5, 1e2]), REFERENCE_PARAMETERS)
        self.assertAlmostEqual(derivative[0], 400.0124499377503)
        self.assertAlmostEqual(derivative[1], 7998.2)
        self.assertAlmostEqual(derivative[2], 98009.900990099)

    def test_reference_trajectory_is_finite_and_nonnegative(self):
        trajectory = simulate(
            REFERENCE_PARAMETERS,
            initial_state=(0.0, 1e5, 0.0),
            times=np.linspace(0.0, 10.0, 21),
        )
        self.assertEqual(trajectory.shape, (21, 3))
        self.assertTrue(np.all(np.isfinite(trajectory)))
        self.assertTrue(np.all(trajectory >= 0.0))


if __name__ == "__main__":
    unittest.main()
