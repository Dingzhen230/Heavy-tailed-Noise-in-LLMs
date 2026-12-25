import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from optim.metrics import global_loss
from optim.noise_stats import histogram_values, row_scales, scatter_values
from optim.utils import load_checkpoint, save_checkpoint


def exercise_ranks(rank, folder):
    root = Path(folder)
    dist.init_process_group(
        "gloo",
        store=dist.FileStore(str(root / "rendezvous"), 2),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        loss = torch.tensor(3.0 if rank == 0 else 7.0)
        assert global_loss(loss, 2) == 2.5
        local = torch.tensor([-2.0, 1.0] if rank == 0 else [3.0, -2.0]).reshape(2, 1, 1)
        _, powers, signed = histogram_values(local, [0], 1.5, "cpu", [2.0])
        assert signed.flatten().tolist() == [-2, 1, 3, -2]
        assert powers.flatten().tolist() == [4, 1, 9, 4]
        for swap in (False, True):
            scale = (1.0, 4.0)[rank ^ swap]
            samples = torch.tensor([scale, -scale]).reshape(2, 1, 1)
            mean = torch.ones(1, 1)
            v = row_scales(samples, 2, "cpu")
            torch.testing.assert_close(v[0], v.new_tensor(8.5**0.5 + 1e-8))
            stats = scatter_values(samples, mean, [0], 2)
            torch.testing.assert_close(torch.tensor(stats), torch.tensor([[1.0, 8.5], [1.0, 8.5]]))

        model = DistributedDataParallel(torch.nn.Linear(2, 2))
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        compiled = torch.compile(model, backend="eager")
        before = model.module.weight.detach().clone()
        if rank == 0:
            save_checkpoint(compiled, opt, None, 3, root)
        dist.barrier()
        with torch.no_grad():
            model.module.weight.zero_()
        assert load_checkpoint(model, opt, None, root / "main.pt", "cpu") == 3
        torch.testing.assert_close(model.module.weight, before)
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "Gloo required")
class DistributedTests(unittest.TestCase):
    def test_pooled_statistics_and_compiled_ddp_checkpoint(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            mp.spawn(exercise_ranks, args=(folder,), nprocs=2)


if __name__ == "__main__":
    unittest.main()
