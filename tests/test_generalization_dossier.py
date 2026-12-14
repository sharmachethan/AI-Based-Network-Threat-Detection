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
        tuesday = dossier["tuesday"]
        self.assertEqual(dossier["schema_version"], 3)
        self.assertEqual(tuesday["test_class_counts"], {"benign": 432074, "attack": 13835})
        self.assertEqual(tuesday["attack_source_labels_absent_from_training"],
                         ["FTP-Patator", "SSH-Patator"])
        enriched = tuesday["experiments"][1]["models"]["hist_gradient_boosting"]
        self.assertEqual(enriched["false_positives"], 5564)
        self.assertEqual(enriched["false_negatives"], 4435)
        self.assertAlmostEqual(enriched["source_labels"]["FTP-Patator"]["recall"],
                               3973 / 7938)
        thursday = dossier["thursday"]
        self.assertEqual(thursday["test_class_counts"], {"benign": 456752, "attack": 2216})
        self.assertEqual(thursday["validation_budget_fp_per_1000_benign"], 10)
        tree = thursday["models"]["hist_gradient_boosting"]
        self.assertFalse(tree["validation"]["recall_floor_80pct_met"])
        self.assertLess(tree["validation"]["false_positives_per_1000_benign"], 10)
        self.assertGreater(tree["test"]["false_positives_per_1000_benign"], 100)
        self.assertEqual(tree["source_labels"]["Infiltration"]["errors"], 34)

    def test_rejects_incompatible_test_counts(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            for name in SOURCES:
                shutil.copyfile(REPORTS / name, folder / name)
            path = folder / "capture_holdout_friday_val_wednesday_balanced.json"
            report = json.loads(path.read_text(encoding="utf-8"))
            report["class_counts"]["test"]["attack"] += 1
            path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Friday test or validation sets differ"):
                build_dossier(folder)

    def test_rejects_tuesday_source_label_mismatch(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            for name in SOURCES:
                shutil.copyfile(REPORTS / name, folder / name)
            path = folder / "capture_holdout_tuesday_val_wednesday_balanced.json"
            report = json.loads(path.read_text(encoding="utf-8"))
            report["test"]["hist_gradient_boosting"]["source_labels"]["FTP-Patator"]["errors"] += 1
            path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Source-label errors disagree"):
                build_dossier(folder)

    def test_rejects_thursday_budget_or_error_count_mismatch(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            for name in SOURCES:
                shutil.copyfile(REPORTS / name, folder / name)
            path = folder / "capture_holdout_thursday_val_wednesday_balanced_fp10.json"
            report = json.loads(path.read_text(encoding="utf-8"))
            report["test"]["hist_gradient_boosting"]["source_labels"]["Infiltration"]["errors"] += 1
            path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Thursday per-label errors disagree"):
                build_dossier(folder)


if __name__ == "__main__":
    unittest.main()
