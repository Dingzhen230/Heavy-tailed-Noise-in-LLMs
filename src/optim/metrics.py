import csv
import shutil
from pathlib import Path

import torch.distributed as dist


def global_loss(local_sum, microsteps):
    """Mean of equally sized microbatches across all training ranks."""
    total = local_sum.detach().clone()
    workers = 1
    if dist.is_initialized():
        workers = dist.get_world_size()
        dist.all_reduce(total, op=dist.ReduceOp.SUM)
    return total.item() / (workers * microsteps)


class MetricLog:
    def __init__(self, directory, resume_at=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.history = {}
        for metric in ("train_loss", "val_loss", "val_acc"):
            path = self.directory / f"{metric}.csv"
            rows = {}
            if path.exists() and path.stat().st_size:
                if resume_at is None:
                    raise FileExistsError(f"Refusing to overwrite {path} without a checkpoint")
                with path.open(newline="") as stream:
                    reader = csv.DictReader(stream)
                    if reader.fieldnames != ["iteration", metric]:
                        raise ValueError(f"Unexpected columns in {path}: {reader.fieldnames}")
                    for row in reader:
                        rows[int(row["iteration"])] = float(row[metric])

            rewrite = resume_at is not None and bool(rows) and max(rows) > resume_at
            if rewrite:
                backup = path.with_suffix(".csv.bak")
                version = 1
                while backup.exists():
                    backup = path.with_suffix(f".csv.bak.{version}")
                    version += 1
                shutil.copy2(path, backup)
                rows = {i: value for i, value in rows.items() if i <= resume_at}
            if rewrite or not rows:
                with path.open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["iteration", metric])
                    writer.writerows(rows.items())
            self.history[metric] = rows

    def record(self, metric, iteration, value):
        rows = self.history[metric]
        if iteration in rows:
            return
        with (self.directory / f"{metric}.csv").open("a", newline="") as stream:
            csv.writer(stream).writerow([iteration, value])
        rows[iteration] = value
