import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from tools.build_manuscript_results import (Record, check_literal_numbers,
                                          check_macros, check_documents, macros, render)


class ManuscriptResultsTests(unittest.TestCase):
    def test_formatting(self):
        self.assertEqual(render(100000, "comma"), "100{,}000")
        self.assertEqual(render(.60, "pct"), "60")
        self.assertEqual(render(.18549, ".3f"), "0.185")
        self.assertEqual(render(1e-8, "sci"), "10^{-8}")
        self.assertEqual(render(9e8, "sci"), r"9\times10^{8}")
        with self.assertRaises(ValueError):
            render(2.5, "int")

    def test_macro_source_and_definition(self):
        record = Record()
        record.add("Example", .125, ".2f", ["config/evaluation.json"], "test")
        item = record.numbers["Example"]
        self.assertEqual(item["formatted"], "0.12")
        self.assertIn("config/evaluation.json", record.sources)
        self.assertIn(r"\newcommand{\ResultExample}{0.12}", macros({"numbers": record.numbers}))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            record.add("Example", 2, "int", [], "test")

    def test_missing_source_fails(self):
        with self.assertRaises(FileNotFoundError):
            Record().source("does-not-exist.json")

    def test_source_change_changes_recorded_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.json"
            with patch("tools.build_manuscript_results.ROOT", root):
                source.write_text('{"value": 1}')
                first = Record()
                first.source(source)
                source.write_text('{"value": 2}')
                second = Record()
                second.source(source)
                self.assertNotEqual(first.sources, second.sources)

    def test_hard_coded_result_rejected(self):
        check_literal_numbers(r"RMSE was \ResultExample{}.", {})
        with self.assertRaisesRegex(ValueError, "Untracked numerical literal"):
            check_literal_numbers("RMSE was 0.125.", {})

    def test_formula_exception_is_exact_not_whole_section(self):
        line = r"$z\sim N(0,I)$"
        check_literal_numbers(line, {line: "standardized prior"})
        with self.assertRaises(ValueError):
            check_literal_numbers(line + " RMSE 0.125.", {line: "standardized prior"})

    def test_citations_and_chemical_names_are_not_results(self):
        check_literal_numbers(r"IL-2 and interleukin-2 \cite{kirschner1998}.", {})

    def test_unknown_macro_fails(self):
        with self.assertRaisesRegex(ValueError, "Undefined result"):
            check_macros(r"\ResultMissing", {})

    def test_supporting_material_is_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            paper = Path(directory)
            (paper / "main.tex").write_text("Main manuscript.")
            supporting = paper / "supporting.tex"
            with patch("tools.build_manuscript_results.PAPER", paper):
                supporting.write_text(r"Result: \ResultExample{}.")
                check_documents({"Example": {}}, {})
                supporting.write_text("RMSE was 0.125.")
                with self.assertRaisesRegex(ValueError, r"supporting.tex:1"):
                    check_documents({}, {})
                supporting.write_text(r"\ResultMissing{}")
                with self.assertRaisesRegex(ValueError, "Undefined result"):
                    check_documents({}, {})
                supporting.write_text("Validation is pending.")
                with self.assertRaisesRegex(ValueError, "Provisional.*supporting.tex"):
                    check_documents({}, {}, ready=True)

    def test_nonfinite_result_fails(self):
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            Record().add("Example", float("nan"), ".2f", [], "test")


if __name__ == "__main__":
    unittest.main()
