import csv
import io
import json
import math
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from optim import noise, noise_stats
from optim.utils import sample_gradient


class NoiseTests(unittest.TestCase):
    def test_rectangular_rows_and_common_power(self):
        samples = torch.tensor(
            [[[0.0, 3.0], [0.0, 0.0], [4.0, 1.0]], [[0.0, -3.0], [0.0, 0.0], [-4.0, -1.0]]]
        )
        mean = torch.tensor([[3.0, 0.0], [0.0, 4.0], [0.0, 0.0]])
        p = 1.5
        v = [(3**p / 2) ** (1 / p) + 1e-8, 1e-8, ((4**p + 1) / 2) ** (1 / p) + 1e-8]
        scales = noise_stats.row_scales(samples, p, "cpu")
        torch.testing.assert_close(scales, torch.tensor(v, dtype=torch.float64))
        matrix, coordinate = noise_stats.scatter_values(samples, mean, [1], p)
        self.assertAlmostEqual(matrix[0], 7**p)
        self.assertAlmostEqual(matrix[1], (sum(v) * (9 / v[0] + 17 / v[2])) ** (p / 2))
        self.assertAlmostEqual(coordinate[0], 0.0)
        self.assertAlmostEqual(coordinate[1], 3**p)

    def test_pooled_moments_do_not_depend_on_rank_order(self):
        a = torch.tensor([[[1.0], [5.0]], [[-1.0], [-5.0]]], dtype=torch.float64)
        b = torch.tensor([[[4.0], [2.0]], [[-4.0], [-2.0]]], dtype=torch.float64)
        mean = torch.tensor([[2.0], [0.0]], dtype=torch.float64)
        p = 1.6
        pooled = torch.cat((a, b))
        expected = noise_stats.scatter_values(pooled, mean, [0], p)
        v = noise_stats.row_scales(pooled, p, "cpu")
        for local, other in ((a, b), (b, a)):
            peer_sums = torch.cat((other.abs().pow(p).sum((0, 2)), torch.tensor([2.0])))
            matrix = ((other.square().sum(2) / v).sum(1) * v.sum()).pow(p / 2).sum()
            peer_stats = torch.stack(
                (matrix, other[:, 0, 0].abs().pow(p).sum(), matrix.new_tensor(2))
            )
            peer = iter((peer_sums, peer_stats))
            with patch.object(noise_stats, "_sum", side_effect=lambda x, d: x + next(peer)):
                actual = noise_stats.scatter_values(local, mean, [0], p)
            torch.testing.assert_close(torch.tensor(actual), torch.tensor(expected))

    def test_pool_logs_before_reciprocal_and_flag_undefined(self):
        a = torch.tensor([1.0, 2.0, -1.0, -2.0]).view(4, 1, 1)
        b = torch.tensor([1.0, -4.0, -1.0, 4.0]).view(4, 1, 1)
        peer_diff = 4 * math.log(3) - 2 * math.log(4)
        peer = torch.tensor([peer_diff, peer_diff, 4.0], dtype=torch.float64)
        with patch.object(noise_stats, "_sum", side_effect=lambda x, d: x + peer):
            estimates, block = noise_stats.alpha_estimates(a, [0], "cpu")
        self.assertEqual(block, 2)
        for value in estimates:
            self.assertAlmostEqual(value, math.log(2) / (math.log(3) - math.log(8) / 4))
        self.assertEqual(noise_stats.alpha_estimates(a[:3], [0], "cpu"), ([None, None], None))
        self.assertEqual(noise_stats.alpha_estimates(a * 0, [0], "cpu"), ([None, None], 2))

    def test_sample_centering_without_dummy_batch(self):
        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.transformer = torch.nn.Module()
                self.transformer.wte = torch.nn.Embedding(1, 1)

            def forward(self, x, targets):
                return {"loss": self.transformer.wte.weight.sum() * x}

        model = Toy()
        reader = Mock()
        reader.sample_batch.side_effect = [(torch.tensor(x), torch.tensor(0)) for x in (1.0, 3.0)]
        backend = Mock()
        backend.get_raw_model.return_value = model
        backend.get_world_size.return_value = 1
        cfg = SimpleNamespace(device="cpu", layer_type="embedding")
        samples, mean = sample_gradient(cfg, reader, model, nullcontext(), backend, 2)
        self.assertEqual(samples.flatten().tolist(), [-1.0, 1.0])
        self.assertEqual(mean.item(), 2.0)
        self.assertEqual(reader.sample_batch.call_count, 2)
        self.assertIsNone(model.transformer.wte.weight.grad)

        # Peer gradients 5 and 7: the single pooled mean should be 4 on both ranks.
        backend.get_world_size.return_value = 2
        model.no_sync = Mock(return_value=nullcontext())
        reader.sample_batch.side_effect = [(torch.tensor(x), torch.tensor(0)) for x in (1.0, 3.0)]
        with patch("optim.utils.dist.all_reduce", side_effect=lambda x, op: x.add_(12)) as reduce:
            samples, mean = sample_gradient(cfg, reader, model, nullcontext(), backend, 2)
        self.assertEqual(samples.flatten().tolist(), [-3.0, -1.0])
        self.assertEqual(mean.item(), 4.0)
        self.assertEqual(model.no_sync.call_count, 2)
        reduce.assert_called_once()

    def test_invalid_estimate_needs_override(self):
        cfg = SimpleNamespace(device="cpu", layer_type="attention", noise_p=None)
        samples = torch.zeros(4, 1, 1)
        with self.assertRaisesRegex(ValueError, "--noise_p"):
            noise._calibrate(samples, [0], 0, cfg, 1, False, "unused")
        cfg.noise_p = 1.4
        self.assertEqual(
            noise._calibrate(samples, [0], 0, cfg, 1, False, "unused"), (1.4, None, [1.4])
        )
        cfg.noise_p = None
        with patch.object(noise, "alpha_estimates", return_value=([2.1, None], 2)):
            self.assertEqual(
                noise._calibrate(samples, [0], 0, cfg, 1, False, "unused"), (2.1, 2.1, [2.1])
            )

    def test_coordinate_histograms_use_individual_powers_without_filtering(self):
        samples = torch.tensor([[1.0, 2.0, 0.0], [-1.0, -2.0, 0.0]]).reshape(2, 3, 1)
        cfg = SimpleNamespace(device="cpu", noise_p=None)
        estimates = [1.6, 1.8, 0.9, None]
        coords = [1, 0, 2]
        with patch.object(noise, "alpha_estimates", return_value=(estimates, 2)):
            p, _, exponents = noise._calibrate(samples, coords, 0, cfg, 1, False, "unused")
        self.assertEqual(exponents, [1.8, 0.9, 1.6])
        _, powers, residuals = noise_stats.histogram_values(samples, coords, p, "cpu", exponents)
        torch.testing.assert_close(residuals, samples[:, coords, 0].double())
        torch.testing.assert_close(powers, residuals.abs().pow(residuals.new_tensor(exponents)))

    def test_replay_csv_and_final_checkpoint(self):
        cfg = SimpleNamespace(
            device="cpu",
            layer_type="attention",
            opt="test",
            wandb=False,
            iterations=5,
            sample_itr=4,
            sample_coordinates=2,
            acc_steps=3,
            noise_output_dir=".",
            noise_p=1.5,
            noise_steps=[4, 5],
            calibration_samples=4,
            measurement_samples=2,
        )
        samples = torch.tensor([[1.0, 2.0], [2.0, 4.0], [-1.0, -2.0], [-2.0, -4.0]]).reshape(
            4, 2, 1
        )
        mean = torch.tensor([[0.0], [2.0]])
        files = {}

        def capture(path, *args, **kwargs):
            files[path.name] = io.StringIO()
            return nullcontext(files[path.name])

        def read(name):
            return list(csv.reader(files[name].getvalue().splitlines()))

        backend = Mock()
        backend.is_master_process.return_value = True
        backend.get_world_size.return_value = 1
        train = Mock()
        with self.assertWarnsRegex(UserWarning, "outside"), patch.object(
            Path, "open", capture
        ), patch.object(Path, "mkdir"), patch.object(
            noise, "load_checkpoint", side_effect=[4, 5]
        ), patch.object(
            noise, "sample_gradient", return_value=(samples, mean)
        ) as sample, patch.object(
            noise, "single_step"
        ) as advance:
            noise.eval_noise(None, None, {"train": train}, None, cfg, ".", backend, None)
        self.assertEqual([c.args[0] for c in train.set_step.call_args_list], [12, 15])
        self.assertEqual([c.args[-1] for c in sample.call_args_list], [4, 2, 4])
        advance.assert_called_once()
        for step in (4, 5):
            prefix = "opt_test_"
            meta = json.loads(files[f"{prefix}metadata_itr_{step}.json"].getvalue())
            self.assertEqual(meta["p"], 1.5)
            self.assertNotEqual(meta["alpha_raw"], meta["p"])
            self.assertEqual(set(meta["alpha_by_coordinate"]), {"0", "1"})
            for name in ("v", "coordinate-0", "coordinate-1"):
                rows = read(f"{prefix}type_{name}_itr_{step}.csv")
                self.assertEqual(rows[0], ["nabla_norm", "noise_norm", "itr"])
                self.assertEqual([int(row[2]) for row in rows[1:]], list(range(step, 6)))
            for j in (0, 1):
                hist = read(f"{prefix}norm_idx_{j}_itr_{step}.csv")
                self.assertEqual(hist[0], ["norm_val", "residual"])
                self.assertEqual(meta["histogram_p_by_coordinate"][str(j)], 1.5)
                self.assertEqual([float(row[1]) for row in hist[1:]], samples[:, j, 0].tolist())
                for value, raw in hist[1:]:
                    self.assertAlmostEqual(float(value), abs(float(raw)) ** 1.5)
