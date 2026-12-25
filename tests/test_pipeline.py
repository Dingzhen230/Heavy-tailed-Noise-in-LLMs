import contextlib
import csv
import io
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from data.utils import DataReader
from main import main
from optim.metrics import MetricLog
from optim.utils import load_checkpoint
from utils import get_args, get_exp_name


ROOT = Path(__file__).resolve().parents[1]


def arguments(argv):
    with patch.object(sys, "argv", ["main.py", *argv]):
        return get_args()[0]


class LaunchTests(unittest.TestCase):
    def test_exact_batch_and_last_valid_token(self):
        tokens = np.arange(9, dtype=np.uint16)
        reader = DataReader(tokens, batch_size=2, sequence_length=4)
        self.assertEqual(reader.num_batches(), 1)
        self.assertEqual(len(reader), 5)
        self.assertEqual(reader[4][1].tolist(), [5, 6, 7, 8])
        for _ in range(3):
            x, y = reader.sample_batch()
            self.assertEqual(sorted(x[:, 0].tolist()), [0, 4])
            torch.testing.assert_close(y, x + 1)
        with self.assertRaisesRegex(ValueError, "no complete batch"):
            DataReader(tokens[:-1], batch_size=2, sequence_length=4)
        reader = DataReader(tokens[:5], batch_size=2, sequence_length=4, with_replacement=True)
        self.assertEqual(reader.sample_batch()[1].tolist(), [[1, 2, 3, 4]] * 2)

    def test_shared_recipes(self):
        commands = {}
        env = dict(
            os.environ,
            RUN_DIR="./run with spaces",
            NOISE_STEPS="0 4000",
            NPROC_PER_NODE="4",
            TORCHRUN="torchrun",
            NOISE_P="1.5",
        )
        env.pop("SCHEDULER", None)
        for task in ("train", "noise"):
            args = ["bash", f"scripts/{task}.sh", "--dry-run"]
            if task == "noise":
                args.append(env["RUN_DIR"])
            output = subprocess.check_output(args, cwd=ROOT, env=env, text=True)
            commands[task] = {}
            for line in output.splitlines():
                argv = shlex.split(line)
                self.assertIn("--nproc_per_node=4", argv)
                cfg = arguments(argv[argv.index("src/main.py") + 1 :])
                cfg.world_size = 1
                self.assertEqual(cfg.mode, task)
                self.assertEqual(cfg.compile, task == "train")
                self.assertEqual(cfg.seed, 42)
                self.assertEqual((cfg.scheduler, cfg.warmup_steps), ("wsd", 1000))
                self.assertEqual((cfg.wsd_fract_decay, cfg.wsd_final_lr_scale), (0.1, 0.0))
                self.assertEqual(cfg.decay_type, "linear")
                self.assertNotIn("--final_div_factor", argv)
                self.assertEqual(cfg.checkpoint_steps, [0, 2500, 4000, 5000, 7500, 10000])
                if task == "noise":
                    self.assertEqual(cfg.noise_steps, [0, 4000])
                    self.assertEqual(cfg.calibration_samples * 4, 8192)
                    self.assertEqual(cfg.noise_p, 1.5)
                commands[task][cfg.opt] = (
                    cfg.results_base_folder,
                    cfg.experiment_name,
                    get_exp_name(cfg),
                    cfg.iterations,
                    cfg.save_cnt,
                    cfg.beta1,
                    cfg.beta2,
                    cfg.grad_clip,
                    cfg.scheduler,
                    cfg.nesterov,
                    cfg.momentum,
                    cfg.data_seed,
                )
        self.assertEqual(
            set(commands["train"]), {"adamw", "nsgd", "signum", "lion", "muon", "muonlight"}
        )
        self.assertEqual(commands["train"], commands["noise"])
        self.assertIn("wd=0.0", commands["train"]["muon"][2])

    def test_checkpoint_selection(self):
        args = arguments(["--iterations", "10", "--checkpoint_steps", "4", "0", "4", "10"])
        self.assertEqual(args.checkpoint_steps, [0, 4, 10])
        self.assertEqual(args.noise_steps, args.checkpoint_steps)
        args = arguments(["--iterations", "10", "--save_cnt", "3"])
        self.assertEqual(args.noise_steps, [0, 5, 10])
        for flag in ("--checkpoint_steps", "--noise_steps"):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                arguments(["--iterations", "10", flag, "11"])

    def test_legacy_compiled_state(self):
        model = torch.nn.Linear(2, 1)
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        state = {"_orig_mod.module." + k: t.clone() for k, t in model.state_dict().items()}
        checkpoint = {"model": state, "optimizer": opt.state_dict(), "scheduler": None, "itr": 5}
        other = torch.nn.Linear(2, 1)
        with patch.object(torch, "load", return_value=checkpoint):
            self.assertEqual(load_checkpoint(other, opt, None, "unused", "cpu"), 5)
        torch.testing.assert_close(other.weight, model.weight)

    def test_scheduler_mismatch_on_resume(self):
        model = torch.nn.Linear(2, 1)
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        cosine = torch.optim.lr_scheduler.OneCycleLR(opt, 0.01, total_steps=10)
        wsd = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1.0)
        for saved, requested in ((cosine, wsd), (wsd, cosine)):
            with patch.object(torch, "load", return_value={"scheduler": saved.state_dict()}):
                with self.assertRaisesRegex(ValueError, "original schedule"):
                    load_checkpoint(model, opt, requested, "unused", "cpu")

    def test_resume_log_backup_and_no_duplicate_step(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            logs = MetricLog(folder)
            for i in (1, 2, 3):
                logs.record("train_loss", i, 6 - i)
            logs = MetricLog(folder, resume_at=2)
            logs.record("train_loss", 2, 100)
            logs.record("train_loss", 3, 0.5)
            self.assertEqual(logs.history["train_loss"], {1: 5.0, 2: 4.0, 3: 0.5})
            backup = Path(folder) / "train_loss.csv.bak"
            self.assertIn("3,3", backup.read_text())
            with self.assertRaises(FileExistsError):
                MetricLog(folder)

    def test_tiny_training_resume_and_local_noise(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as folder, contextlib.redirect_stdout(
            io.StringIO()
        ):
            root = Path(folder)
            data = root / "c4"
            data.mkdir()
            rng = np.random.default_rng(42)
            for name in ("train", "val"):
                rng.integers(0, 32, size=512, dtype=np.uint16).tofile(data / f"{name}.bin")

            common = [
                "--device",
                "cpu",
                "--model",
                "base",
                "--dataset",
                "c4",
                "--datasets_dir",
                folder,
                "--results_base_folder",
                folder,
                "--opt",
                "signum",
                "--n_layer",
                "1",
                "--n_head",
                "2",
                "--n_embd",
                "8",
                "--sequence_length",
                "8",
                "--vocab_size",
                "32",
                "--batch_size",
                "2",
                "--acc_steps",
                "2",
                "--iterations",
                "4",
                "--warmup_steps",
                "2",
                "--log_interval",
                "1",
                "--eval_interval",
                "2",
                "--eval_batches",
                "1",
                "--checkpoint_steps",
                "0",
                "2",
                "3",
                "4",
                "--latest_ckpt_interval",
                "2",
            ]
            with patch.dict(sys.modules, {"wandb": None, "tiktoken": None}):
                args = arguments(common)
                main(args)
                self.assertTrue((args.exp_dir / "ckpts/itr_3/main.pt").is_file())
                self.assertFalse((args.exp_dir / "ckpts/itr_1").exists())
                train_log = args.csv_dir / "train_loss.csv"
                before = train_log.read_text()
                main(arguments(common))
                self.assertEqual(train_log.read_text(), before)
                self.assertEqual(len(list(csv.DictReader(before.splitlines()))), 4)
                with self.assertRaises(FileExistsError):
                    main(arguments([*common, "--no-auto-resume"]))
                main(arguments([*common, "--resume_from", str(args.exp_dir / "ckpts/itr_2")]))
                self.assertEqual(train_log.read_text(), before)
                main(
                    arguments(
                        [
                            *common,
                            "--mode",
                            "noise",
                            "--noise_steps",
                            "2",
                            "--noise_p",
                            "1.5",
                            "--sample_itr",
                            "2",
                            "--sample_coordinates",
                            "2",
                            "--calibration_samples",
                            "8",
                            "--measurement_samples",
                            "4",
                        ]
                    )
                )
                tables = root / "noise" / "attention"
                self.assertEqual(len(list(tables.glob("*.csv"))), 6)
                rows = (tables / "opt_signum_type_v_itr_2.csv").read_text().splitlines()
                self.assertEqual([row["itr"] for row in csv.DictReader(rows)], ["2", "3"])


if __name__ == "__main__":
    unittest.main()
