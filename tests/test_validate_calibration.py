from copy import deepcopy
import unittest

from tools.validate_calibration import read_rows, validate_rows, DEFAULT_TABLE


class CalibrationValidationTest(unittest.TestCase):
    def test_locked_table(self):
        summary = validate_rows(read_rows(DEFAULT_TABLE))
        self.assertEqual(summary["cohorts"], 21)
        self.assertEqual(summary["statistics"], 93)

    def test_rejects_invalid_quantile(self):
        rows = read_rows(DEFAULT_TABLE)
        broken = deepcopy(rows[:1])
        broken[0]["type"] = "quantile"
        broken[0]["q"] = "1.2"
        with self.assertRaisesRegex(ValueError, "strictly between 0 and 1"):
            validate_rows(broken)

    def test_rejects_inconsistent_cohort(self):
        rows = deepcopy(read_rows(DEFAULT_TABLE)[:2])
        rows[1]["cohort_id"] = rows[0]["cohort_id"]
        rows[1]["n"] = str(int(rows[0]["n"]) + 1)
        with self.assertRaisesRegex(ValueError, "changes scenario or n"):
            validate_rows(rows)


if __name__ == "__main__":
    unittest.main()
