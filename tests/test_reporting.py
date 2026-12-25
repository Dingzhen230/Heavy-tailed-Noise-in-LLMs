import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plot.show_result import METRICS, common_summary, generate_report, load_runs


class ReportTests(unittest.TestCase):
    def test_common_step_preserves_complete_curves(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            root = Path(folder)
            for name, steps in (("short", [50, 100]), ("long", [50, 100, 150])):
                path = root / "nanoGPT-124m" / name / "logs"
                path.mkdir(parents=True)
                for metric in METRICS:
                    frame = pd.DataFrame({"iteration": steps, metric: [1.0 / x for x in steps]})
                    frame.to_csv(path / f"{metric}.csv", index=False)
            runs = load_runs(root)
            steps, summary = common_summary(runs)
            self.assertEqual(set(steps.values()), {100})
            self.assertAlmostEqual(summary.loc["long", "train_loss"], 0.01)
            self.assertEqual(runs["long"]["train_loss"].index.max(), 150)
            document = generate_report(runs, root / "test.pdf")
            self.assertTrue(document.read_bytes().startswith(b"%PDF"))

    def test_unequal_endpoints_are_not_substituted(self):
        runs = {
            name: {m: pd.Series([1.0], index=[step]) for m in METRICS}
            for name, step in [("short", 25), ("long", 100)]
        }
        with self.assertRaisesRegex(ValueError, "No common logged step"):
            common_summary(runs)
