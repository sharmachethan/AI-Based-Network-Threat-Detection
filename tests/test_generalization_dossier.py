"""Check that the public exhibit is derived from compatible saved experiments."""

import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.generalization_dossier import REPORTS, SOURCES, build_dossier


class GeneralizationDossierTests(unittest.TestCase):
    def test_published_counts_and_unseen_source_labels(self):
        dossier = build_dossier()
        self.assertEqual(dossier["random_split"]["exact_feature_overlap_rows"], 24104)
        friday = dossier["friday"]
        self.assertEqual(friday["test_rows"], 703245)
        self.assertEqual(friday["attack_source_labels_absent_from_training"],
                         ["Bot", "DDoS", "PortScan"])
        uniform = friday["experiments"][0]["models"]
        self.assertEqual(uniform["logistic_regression"]["false_positives"], 403462)
        self.assertEqual(uniform["hist_gradient_boosting"]["source_labels"]["DDoS"]["recall"], 0)
        self.assertAlmostEqual(uniform["logistic_regression"]["false_positives_per_1000_benign"],
                               973.7885, places=3)

    def test_rejects_incompatible_test_counts(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            for name in SOURCES:
                shutil.copyfile(REPORTS / name, folder / name)
            path = folder / "capture_holdout_friday_val_wednesday_balanced.json"
            report = json.loads(path.read_text(encoding="utf-8"))
            report["class_counts"]["test"]["attack"] += 1
            path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Friday test sets differ"):
                build_dossier(folder)


if __name__ == "__main__":
    unittest.main()
