"""CLI batch selection and measured calibration validation."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from clean_act_bags import load_calibration, select_inputs


class CleanBatchTest(unittest.TestCase):
    def test_numeric_range_and_missing_bags(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("raw_1000", "raw_999"):
                (root / name).mkdir()
                (root / name / "metadata.yaml").touch()
            batch, bags = select_inputs(root, None, (999, 1000))
            self.assertEqual(batch, "raw_999-raw_1000")
            self.assertEqual([bag.name for bag in bags], ["raw_999", "raw_1000"])
            self.assertEqual(select_inputs(root, "raw_999", None)[1], bags[:1])
            with self.assertRaisesRegex(ValueError, "raw_997, raw_998"):
                select_inputs(root, None, (997, 999))
            with self.assertRaises(ValueError):
                select_inputs(root, "../other_bag", None)

    def test_measured_endpoints(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "calibration.json"
            for cal in ({"open_m": 0, "closed_m": 0}, {"open_m": 0.08}, [], {"open_m": True, "closed_m": 0}):
                path.write_text(json.dumps(cal))
                with self.assertRaises(ValueError):
                    load_calibration(path)
            cal = {"open_m": 0.07966, "closed_m": 0.00039}
            path.write_text(json.dumps(cal))
            self.assertEqual(load_calibration(path), cal)
