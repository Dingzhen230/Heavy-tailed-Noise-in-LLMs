import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plot.show_result import METRICS, common_summary, generate_report, load_runs


class ReportTests(unittest.TestCase):
    def test_noise_plot_windows_and_coordinate_histograms(self):
        notebook = Path(__file__).resolve().parents[1] / "plot" / "plot_fig.ipynb"
        plots = {}
        for cell in json.loads(notebook.read_text())["cells"]:
            if cell["id"] in {"imports", "read-gradients", "histograms"}:
                exec("".join(cell["source"]), plots)

        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            root = Path(folder)
            path = root / "opt_adamw_type_v_itr_4000.csv"
            frame = pd.DataFrame({"itr": range(4000, 4100), "nabla_norm": 1, "noise_norm": 2})
            frame.to_csv(path, index=False)
            read = plots["_read_gradient"]
            self.assertEqual(read(path)["itr"].tolist(), list(range(1, 100)))
            self.assertEqual(read(path, include_checkpoint=True)["itr"].tolist(), list(range(100)))
            frame.iloc[:1].to_csv(path, index=False)
            self.assertEqual(read(path)["itr"].tolist(), [0])

            for j in range(5):
                values = pd.DataFrame({"norm_val": [0, 1, 2, 1000]})
                values.to_csv(root / f"opt_adamw_norm_idx_{j}_itr_0.csv", index=False)
            values.to_csv(root / "opt_adamw_norm_global_itr_0.csv", index=False)
            values.to_csv(root / "opt_adamw_norm_idx_0_itr_4000.csv", index=False)
            with patch.object(plots["PdfPages"], "savefig") as save:
                plots["plot_horizontal_histograms"](root, "norm_val", root / "counts.pdf", step=0)
            pages = [call.args[0] for call in save.call_args_list]
            self.assertEqual([len(page.axes) for page in pages], [4, 1])
            for page in pages:
                for ax in page.axes:
                    self.assertEqual(len(ax.patches), 60)
                    self.assertEqual(sum(bar.get_height() for bar in ax.patches), 4)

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
