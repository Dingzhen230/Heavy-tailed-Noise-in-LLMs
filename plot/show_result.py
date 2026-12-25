"""Plot complete training histories and compare runs at common logged steps."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages


METRICS = {
    "train_loss": "Training loss",
    "val_loss": "Validation loss",
    "val_acc": "Validation accuracy",
}


def load_runs(root):
    root = Path(root)
    if (root / "nanoGPT-124m").is_dir():
        root = root / "nanoGPT-124m"
    directories = [root] if (root / "logs").is_dir() else sorted(root.glob("*/logs"))
    if not directories:
        raise FileNotFoundError(f"No training logs under {root}")

    runs = {}
    for directory in directories:
        run = directory.parent if directory.name == "logs" else directory
        runs[run.name] = {}
        for metric in METRICS:
            path = run / "logs" / f"{metric}.csv"
            frame = pd.read_csv(path)
            column = metric if metric in frame else "value"
            if "iteration" not in frame or column not in frame or frame.empty:
                raise ValueError(f"Expected iteration and {metric} in {path}")
            series = frame.set_index("iteration", verify_integrity=True)[column].sort_index()
            if not np.isfinite(series.index).all() or not np.isfinite(series).all():
                raise ValueError(f"Non-finite iteration or metric in {path}")
            runs[run.name][metric] = series
    return runs


def common_summary(runs):
    summary = pd.DataFrame(index=list(runs))
    steps = {}
    for metric in METRICS:
        aligned = pd.concat(
            {name: values[metric] for name, values in runs.items()}, axis=1, join="inner"
        )
        if aligned.empty:
            raise ValueError(f"No common logged step for {metric}")
        step = aligned.index.max()
        steps[metric] = int(step)
        summary[metric] = aligned.loc[step]
    return steps, summary


def generate_report(runs, output_pdf):
    steps, summary = common_summary(runs)
    output_pdf = Path(output_pdf)
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(output_pdf) as pdf:
        for metric, label in METRICS.items():
            fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
            try:
                for name, values in runs.items():
                    series = values[metric]
                    ax.plot(
                        series.index,
                        series.values,
                        label=name,
                        linewidth=1.5,
                        marker="o" if len(series) == 1 else None,
                    )
                ax.set(xlabel="Training step", ylabel=label)
                ax.grid(alpha=0.2)
                ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8)
                pdf.savefig(fig)
            finally:
                plt.close(fig)

        width = max(12, 7 + 0.075 * max(map(len, summary.index)))
        fig, ax = plt.subplots(figsize=(width, 1.6 + 0.39 * len(runs)), layout="constrained")
        try:
            ax.set_axis_off()
            columns = ["Run"] + [f"{label}\nStep {steps[key]}" for key, label in METRICS.items()]
            rows = [[name, *(f"{v:.6f}" for v in row)] for name, row in summary.iterrows()]
            table = ax.table(
                cellText=rows,
                colLabels=columns,
                cellLoc="center",
                loc="center",
                colWidths=[0.52, 0.16, 0.16, 0.16],
            )
            table.auto_set_font_size(False)
            table.set_fontsize(8)
            table.scale(1, 1.65)
            pdf.savefig(fig)
        finally:
            plt.close(fig)
    return output_pdf


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path("experiment_report.pdf"))
    args = parser.parse_args()
    print(generate_report(load_runs(args.run_dir), args.output))
