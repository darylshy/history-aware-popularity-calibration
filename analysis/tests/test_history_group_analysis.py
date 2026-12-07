import tempfile
import unittest
from pathlib import Path

import pandas as pd

from analysis.history_group_analysis import load_runs


VALIDATION = "resultsScope=validation\n"
EARLIER_VALIDATION = (
    "validationSplitSeed=7\n"
    "testResultsScope=selected validation settings only\n"
)
RESULT = {
    "setting": "baseline", "method": "baseline", "lambda": 0.0, "n0": 0,
    "groupType": "all", "group": "all", "upd": 0.25, "precision": 0.04,
    "recall": 0.03, "ndcg": 0.05,
}


class LoadRunsTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def make_run(self, name, seed, scope):
        path = self.directory / name
        path.mkdir()
        if seed is not None:
            (path / "manifest.txt").write_text(
                f"splitSeed={seed}\nselectedSettings=baseline\n{scope}", encoding="utf-8"
            )
        results = path / "results.csv"
        pd.DataFrame([RESULT]).to_csv(results, index=False)
        return results

    def test_legacy_sweep_is_rejected_with_validation_inputs(self):
        validation = self.make_run("modern", 43, VALIDATION)
        held_out = self.make_run("held-out", 42, "")
        with self.assertRaisesRegex(ValueError, "expected validation results"):
            load_runs([validation, held_out])

    def test_explicit_held_out_scope_overrides_older_validation_markers(self):
        validation = self.make_run("modern", 43, VALIDATION)
        held_out = self.make_run("held-out", 42, "resultsScope=test\n" + EARLIER_VALIDATION)
        with self.assertRaisesRegex(ValueError, "expected validation results"):
            load_runs([validation, held_out])

    def test_earlier_validation_runs_still_aggregate(self):
        earlier = self.make_run("earlier", 42, EARLIER_VALIDATION)
        modern = self.make_run("modern", 43, VALIDATION)
        validation, test, validation_only = load_runs([earlier, modern])
        self.assertEqual(list(validation["seed"]), ["42", "43"])
        self.assertIsNone(test)
        self.assertTrue(validation_only)

    def test_duplicate_seed_spellings_are_rejected(self):
        first = self.make_run("first", 43, VALIDATION)
        second = self.make_run("second", "043", VALIDATION)
        with self.assertRaisesRegex(ValueError, "More than one input uses splitSeed=43"):
            load_runs([first, second])

    def test_single_legacy_input_with_no_manifest_still_works(self):
        legacy = self.make_run("legacy", None, "")
        validation, test, validation_only = load_runs([legacy])
        self.assertEqual(list(validation["seed"]), ["single"])
        self.assertIsNone(test)
        self.assertFalse(validation_only)

    def test_selected_test_rows_must_match_their_validation_export(self):
        validation = self.make_run("modern", 42, VALIDATION)
        selected = {
            key: value for key, value in RESULT.items()
            if key in ("setting", "method", "lambda", "n0", "groupType", "group")
        }
        selected.update(
            selectionCriteria="best-validation-NDCG:baseline",
            validationUPD=RESULT["upd"], validationNDCG=RESULT["ndcg"],
            testUsers=10, testScoredUsers=9,
            testUPD=0.3, testPrecision=0.05, testRecall=0.05, testNDCG=0.06,
        )
        test_path = validation.with_name("selected_on_validation.csv")
        pd.DataFrame([selected]).to_csv(test_path, index=False)
        _, test, _ = load_runs([validation], include_selected_test=True)
        self.assertEqual(list(test["testNDCG"]), [0.06])

        selected["validationNDCG"] = 0.09
        pd.DataFrame([selected]).to_csv(test_path, index=False)
        with self.assertRaisesRegex(ValueError, "does not match the validation rows"):
            load_runs([validation], include_selected_test=True)


if __name__ == "__main__":
    unittest.main()
