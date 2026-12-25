import argparse
import io
import math
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

import torch

from config.base import parse_args
from optim.lion import Lion
from optim.muon import DistributedMuon
from optim.nsgd import NSGD
from optim.sign import Signum
from utils import get_opt, get_scheduler


def options(*args):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    return parse_args(parser, ["--device", "cpu", *args], argparse.Namespace())


class MomentumTests(unittest.TestCase):
    def test_zero_gradient_has_no_spurious_update(self):
        for cls, kwargs in ((Signum, {"momentum": 0.9}), (Lion, {}), (NSGD, {"momentum": 0.9})):
            with self.subTest(optimizer=cls.__name__):
                p = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
                p.grad = torch.zeros_like(p)
                opt = cls([p], lr=0.1, weight_decay=0.0, **kwargs)
                opt.step()
                torch.testing.assert_close(p, torch.tensor([1.0, -2.0]))

    def test_first_observed_gradient_and_second_ema(self):
        for cls, kwargs, key, beta in (
            (Signum, {"momentum": 0.9}, "momentum_buffer", 0.9),
            (Lion, {"betas": (0.75, 0.95)}, "exp_avg", 0.95),
        ):
            with self.subTest(optimizer=cls.__name__):
                p = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
                opt = cls([p], lr=0.1, **kwargs)
                opt.step()  # Missing gradients must not initialize state.
                first = torch.tensor([-1.0, 2.0])
                p.grad = first.clone()
                opt.step()
                torch.testing.assert_close(p, torch.tensor([1.1, -2.1]))
                opt.zero_grad(set_to_none=False)
                torch.testing.assert_close(opt.state[p][key], first)
                p.grad = torch.tensor([4.0, -1.0])
                opt.step()
                torch.testing.assert_close(opt.state[p][key], first * beta + p.grad * (1 - beta))
                # Lion uses beta1 for the sign and beta2 for the stored EMA.
                target = [1.0, -2.2] if cls is Lion else [1.2, -2.2]
                torch.testing.assert_close(p, torch.tensor(target))

    def test_nsgd_normalizes_global_momentum_across_groups(self):
        p = torch.nn.Parameter(torch.ones(2))
        q = torch.nn.Parameter(torch.ones(1))
        opt = NSGD([{"params": [p]}, {"params": [q]}], lr=0.1, momentum=0.5)
        p.grad, q.grad = torch.tensor([3.0, 4.0]), torch.tensor([-12.0])
        opt.step()
        torch.testing.assert_close(p, torch.ones_like(p) - 0.1 * p.grad / 13)
        torch.testing.assert_close(q, torch.ones_like(q) - 0.1 * q.grad / 13)
        before = p.detach().clone()
        p.grad, q.grad = torch.tensor([3.0, -4.0]), torch.tensor([4.0])
        opt.step()
        torch.testing.assert_close(opt.state[p]["momentum_buffer"], torch.tensor([3.0, 0.0]))
        torch.testing.assert_close(opt.state[q]["momentum_buffer"], torch.tensor([-4.0]))
        torch.testing.assert_close(p, before - torch.tensor([0.06, 0.0]))


class OptimizerConfigTests(unittest.TestCase):
    def test_default_wsd_update_boundaries(self):
        args = options()
        self.assertEqual(args.scheduler, "wsd")
        peaks = (0.001, 0.002)
        groups = [{"params": [torch.nn.Parameter(torch.ones(1))], "lr": lr} for lr in peaks]
        opt = torch.optim.SGD(groups)
        scheduler = get_scheduler(args, opt, groups)
        for update in range(1, 10001):
            if update <= 1000:
                scale = 0.01 + 0.99 * (update - 1) / 999
            elif update <= 9000:
                scale = 1.0
            else:
                scale = (10000 - update) / 1000
            for group, peak in zip(opt.param_groups, peaks):
                self.assertAlmostEqual(group["lr"], peak * scale, places=14)
            opt.step()
            scheduler.step()

    def test_wsd_phase_overlap(self):
        args = options("--wsd_fract_decay", "0.95")
        opt = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=args.lr)
        with self.assertRaisesRegex(ValueError, "overlap"):
            get_scheduler(args, opt, opt.param_groups)

    def test_linear_warmup_then_cosine_decay(self):
        args = options("--scheduler", "cos", "--final_div_factor", "2")
        groups = [
            {"params": [torch.nn.Parameter(torch.ones(1))], "lr": lr} for lr in (0.001, 0.002)
        ]
        opt = torch.optim.SGD(groups)
        scheduler = get_scheduler(args, opt, groups)
        for step in range(1, 10001):
            if step <= 1000:
                scale = 0.01 + 0.99 * (step - 1) / 999
            else:
                progress = (step - 1000) / 9000
                scale = 0.005 + 0.995 * (1 + math.cos(math.pi * progress)) / 2
            for group, peak in zip(opt.param_groups, (0.001, 0.002)):
                self.assertAlmostEqual(group["lr"], peak * scale, places=14)
            opt.step()
            scheduler.step()

    def test_short_warmup_and_checkpoint_replay(self):
        for warmup in (0, 1):
            args = options("--scheduler", "cos", "--iterations", "5", "--warmup_steps", str(warmup))
            groups = [{"params": [torch.nn.Parameter(torch.ones(1))]}]
            opt = torch.optim.SGD(groups, lr=args.lr)
            scheduler = get_scheduler(args, opt, groups)
            self.assertEqual(opt.param_groups[0]["lr"], args.lr)
            opt.step()
            scheduler.step()
            self.assertLess(opt.param_groups[0]["lr"], args.lr)

        args = options("--scheduler", "cos", "--iterations", "10", "--warmup_steps", "5")
        original = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=args.lr)
        old = torch.optim.lr_scheduler.OneCycleLR(
            original,
            args.lr,
            total_steps=10,
            pct_start=0.5,
            cycle_momentum=False,
            div_factor=100,
            final_div_factor=1,
        )
        groups = [{"params": [torch.nn.Parameter(torch.ones(1))]}]
        opt = torch.optim.SGD(groups, lr=args.lr)
        scheduler = get_scheduler(args, opt, groups)
        opt.load_state_dict(original.state_dict())
        scheduler.load_state_dict(old.state_dict())
        for _ in range(10):
            self.assertEqual(scheduler.get_last_lr(), old.get_last_lr())
            original.step()
            old.step()
            opt.step()
            scheduler.step()

    def test_unknown_optimizer_or_inactive_option_fails(self):
        for args in (("--opt", "soap"), ("--muon_lr_factor", "0.01"), ("--bias", "invalid")):
            with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(
                SystemExit
            ):
                options(*args)
        with self.assertRaisesRegex(ValueError, "Unsupported optimizer"):
            get_opt(argparse.Namespace(opt="soap"), None, [])

    def test_muon_defaults_and_explicit_overrides(self):
        for name, wd, nesterov in (("muon", 0.0, False), ("muonlight", 0.1, True)):
            with self.subTest(name=name):
                args = options("--opt", name)
                self.assertEqual((args.weight_decay, args.nesterov), (wd, nesterov))
                args = options(
                    "--opt",
                    name,
                    "--nesterov",
                    str(not nesterov),
                    "--weight_decay",
                    "0.3",
                    "--bias",
                    "False",
                )
                self.assertFalse(args.bias)
                p = torch.nn.Parameter(torch.ones(2, 2))
                q = torch.nn.Parameter(torch.ones(2))
                groups = [{"params": [p]}, {"params": [q], "weight_decay": 0.0}]
                opt = get_opt(args, None, groups)
                self.assertIsInstance(opt, DistributedMuon)
                self.assertIs(opt.param_groups[0]["nesterov"], not nesterov)
                self.assertEqual([g["weight_decay"] for g in opt.param_groups], [0.3, 0.0])
                self.assertTrue(opt.state[p]["use_muon"])
                self.assertFalse(opt.state[q]["use_muon"])
                p.grad, q.grad = torch.ones_like(p), torch.zeros_like(q)
                with patch(
                    "optim.muon.zeropower_via_newtonschulz5", side_effect=lambda x, steps: x
                ) as ns:
                    opt.step()
                expected = 1.0 if nesterov else 1.0 + args.momentum
                ns_input = torch.full_like(p, expected).bfloat16()
                torch.testing.assert_close(ns.call_args.args[0], ns_input)
                matrix_lr = args.lr * 0.2 * (2**0.5)
                torch.testing.assert_close(p, 1 - args.lr * 0.3 - matrix_lr * ns_input.float())
                torch.testing.assert_close(q, torch.ones_like(q))
        self.assertTrue(options("--nesterov").nesterov)

    def test_all_supported_optimizers_step_and_schedule(self):
        for name, impl in (
            ("adamw", torch.optim.AdamW),
            ("sgd", torch.optim.SGD),
            ("nsgd", NSGD),
            ("signsgd", Signum),
            ("signum", Signum),
            ("lion", Lion),
            ("muon", DistributedMuon),
            ("muonlight", DistributedMuon),
        ):
            with self.subTest(name=name):
                args = options("--opt", name, "--iterations", "10", "--warmup_steps", "2")
                p = torch.nn.Parameter(torch.eye(2))
                groups = [{"params": [p]}]
                opt = get_opt(args, None, groups)
                self.assertIsInstance(opt, impl)
                scheduler = get_scheduler(args, opt, groups)
                self.assertAlmostEqual(opt.param_groups[0]["lr"], args.lr / 100)
                p.grad = torch.eye(2)
                opt.step()
                self.assertLess(p[0, 0].item(), 1.0)
                scheduler.step()
                self.assertAlmostEqual(opt.param_groups[0]["lr"], args.lr)


if __name__ == "__main__":
    unittest.main()
