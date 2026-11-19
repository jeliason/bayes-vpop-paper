"""Checks for population-mixture prediction and consistency with existing moments."""
import unittest

import numpy as np

from tools.pdac_prior_predictive import predictive_intervals, prior_moments
from tools import pdac_numpy as post


class PDACPriorPredictiveTests(unittest.TestCase):
    def test_mixture_retains_between_population_variation(self):
        means = np.array([[0., 20.], [10., 40.]])
        intervals = predictive_intervals(means, np.zeros_like(means), 100, 42)
        np.testing.assert_allclose(intervals, [[0., 5., 10.], [20., 30., 40.]])

    def test_reference_moments_match_existing_cohort_calculation(self):
        means, variances, ess = prior_moments(np.zeros(post.P), np.zeros(post.P))
        reference_mean, reference_covariance = post.synthetic_moments(
            np.zeros(post.B_MU.shape[1]), np.zeros(post.B_W.shape[1]))
        np.testing.assert_allclose(means, reference_mean, rtol=0, atol=1e-12)
        np.testing.assert_allclose(variances, np.diag(reference_covariance), rtol=0, atol=1e-12)
        self.assertGreater(ess, 0)
        self.assertLessEqual(ess, len(post.FIT_EPS))


if __name__ == '__main__':
    unittest.main()
