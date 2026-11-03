"""Ensure the compact manuscript exports match the full archived studies."""
import csv
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ArchivedStudyTests(unittest.TestCase):
    def test_manuscript_aggregates_equal_original_csvs(self):
        studies = json.loads((ROOT / "validation/study_aggregates.json").read_text())
        self.assertEqual(len(studies), 11)
        for name, study in studies.items():
            with self.subTest(study=name):
                with (ROOT / study["source"]).open(newline="") as handle:
                    self.assertEqual(list(csv.DictReader(handle)), study["rows"])

    def test_reported_original_queries_cover_ten_seeds(self):
        paths = list((ROOT / "experiments/results").glob("**/per_seed.csv"))
        paths = [p for p in paths if "10seeds" in str(p.parent)]
        self.assertEqual(len(paths), 16)
        for path in paths:
            with self.subTest(path=path.relative_to(ROOT)):
                with path.open(newline="") as handle:
                    rows = list(csv.DictReader(handle))
                self.assertEqual({int(row["seed"]) for row in rows}, set(range(10)))


if __name__ == "__main__":
    unittest.main()
