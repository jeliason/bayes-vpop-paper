import unittest

import numpy as np

from small_benchmark import (
    draw_patients,
    emulator_training_data,
    generate_corpus,
    load_design,
    population_functionals,
    population_parameters,
)
from small_vpop import (
    calibration_statistics,
    exact_functionals,
    select_vpop,
    weight_diagnostics,
)


class SmallBenchmarkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design = load_design()

    def test_reference_truth(self):
        mu, width = population_parameters(self.design, "reference")
        self.assertEqual(mu.shape, (8,))
        np.testing.assert_allclose(width, 0.30)

    def test_perturbed_truth(self):
        reference_mu, reference_width = population_parameters(
            self.design, "reference"
        )
        mu, width = population_parameters(self.design, "perturbed")
        self.assertAlmostEqual(mu[2] - reference_mu[2], 0.4)
        self.assertAlmostEqual(mu[1] - reference_mu[1], -0.4)
        self.assertAlmostEqual(width[2] / reference_width[2], np.exp(0.35))

    def test_draws_are_positive(self):
        theta = draw_patients(
            self.design, "reference", 4, np.random.default_rng(1)
        )
        self.assertEqual(theta.shape, (4, 8))
        self.assertTrue(np.all(theta > 0.0))

    def test_emulator_training_outputs(self):
        theta = draw_patients(
            self.design, "reference", 2, np.random.default_rng(1)
        )
        outputs = emulator_training_data(self.design, theta)
        self.assertEqual(outputs.shape, (2, 18))
        self.assertTrue(np.all(np.isfinite(outputs)))

    def test_corpus_is_reproducible(self):
        first = generate_corpus(self.design, "reference", 4, 0, 12)
        second = generate_corpus(self.design, "reference", 4, 0, 12)
        self.assertEqual(first, second)
        self.assertEqual(len(first["cohorts"]), 3)
        self.assertEqual(sum(len(x["statistics"]) for x in first["cohorts"]), 11)

    def test_population_functionals(self):
        values = population_functionals(
            self.design, "reference", patients=20, seed=2
        )
        self.assertEqual(
            set(values),
            {x["id"] for x in self.design["primary_population_functionals"]},
        )
        self.assertTrue(all(np.isfinite(list(values.values()))))
        self.assertGreaterEqual(values["adoptive_il2_incremental_response_day20"], 0)
        self.assertLessEqual(values["adoptive_il2_incremental_response_day20"], 1)

    def test_vpop_selection_reduces_calibration_loss(self):
        corpus = generate_corpus(self.design, "reference", 10, 0, 12)
        rng = np.random.default_rng(3)
        outputs = rng.normal(size=(100, 18))
        target = np.asarray([
            item["value"] for cohort in corpus["cohorts"]
            for item in cohort["statistics"]
        ])
        before = calibration_statistics(outputs[:20], corpus["cohorts"])
        selected, _ = select_vpop(outputs, corpus["cohorts"], 20, 4, 50, 50)
        after = calibration_statistics(outputs[selected], corpus["cohorts"])
        self.assertLess(np.sum((after - target) ** 2), np.sum((before - target) ** 2))
        self.assertEqual(
            set(exact_functionals(self.design, outputs[selected])),
            {x["id"] for x in self.design["primary_population_functionals"]},
        )

    def test_prevalence_weight_diagnostics(self):
        selected = np.array([0, 0, 1, 2])
        effective_size, largest = weight_diagnostics(selected, 4)
        self.assertAlmostEqual(effective_size, 8 / 3)
        self.assertAlmostEqual(largest, .5)


if __name__ == "__main__":
    unittest.main()
