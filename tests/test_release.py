"""Regression tests that require no access to the historical workspaces."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from examples.unified_queue import example
from safeshift.evaluation import ct3_audit as audit, ct3_ui as ui
from scripts import verify_public_results as checks

ROOT = checks.ROOT


class ReleaseTests(unittest.TestCase):
    def test_public_contract(self):
        checks.verify()

    def test_seed_corruption_rejected(self):
        row = checks.records("ct2/budgets.csv")[0]
        for key, value in (("severe_per_seed", "1,2"), ("m_used_mean", "99999"),
                           ("k_used_mean", "38"), ("all_fs_support_denominator", "37")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                checks.check_budget({**row, key: value})

    def test_ct1_drift_rejected(self):
        text = (ROOT / "README.md").read_text("utf-8")
        for field, value in (("level01_correct", "8"), ("false_safe", "0")):
            rows = checks.records("ct1/outcomes.csv")
            rows[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                checks.check_ct1(text, rows)
        with self.assertRaises(ValueError):
            checks.check_ct1(text.replace("73 auxiliary", "72 auxiliary"),
                             checks.records("ct1/outcomes.csv"))

    def test_nested_seed_counts(self):
        row = checks.records("ct2/budgets.csv")[0]
        row["severe_per_seed"] = ",".join(["1"] + ["0"] * 19)
        row["severe_captured_mean"] = "0.05"
        row["severe_captured_max"] = "1"
        row["all_fs_per_seed"] = ",".join(["0"] + ["1"] * 19)
        row["all_fs_captured_mean"] = "0.95"
        with self.assertRaisesRegex(ValueError, "severe subset"):
            checks.check_budget(row)

    def test_synthetic_h2(self):
        result = example()
        self.assertEqual(result["queried"], ["B", "F", "D"])
        self.assertEqual(result["selected"], ["F", "B"])
        self.assertEqual((result["m_used"], result["k_cap"]), (9, 2))
        self.assertEqual(result, example())

    def test_output_boundary(self):
        for name in ("report.html", "data/processed", "data/processed/../x",
                     "data/processed/x:stream", "data/processed/x."):
            with self.subTest(name=name), self.assertRaises(audit.AuditError):
                audit.output_path(name)

    def test_studio_golden_exports(self):
        parent = ROOT / "data/processed"
        parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=parent) as tmp:
            for preset, filename in (("v11", "studio.html"), ("overload", "overload.html")):
                with self.subTest(preset=preset):
                    model = ui.CT3UISession(preset=preset, runtime_mode=ui.OFFLINE).verify()
                    directory = Path(tmp) / preset
                    data = ui.export_bundle(model, output_dir=directory)
                    self.assertEqual(data, (ROOT / "demo" / filename).read_bytes())
                    self.assertEqual(data, (directory / "ui_bundle.html").read_bytes())
                    self.assertEqual(json.loads((directory / "verify.json").read_bytes())["status"],
                                     "VERIFIED")
                    with self.assertRaises(audit.AuditError):
                        ui.export_bundle(model, output_dir=directory)
