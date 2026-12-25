import json
import random
from pathlib import Path

import numpy as np
import torch

import distributed
from data.utils import DataReader
from models.utils import get_model
from optim.base import train
from optim.noise import eval_noise
from utils import get_args, get_data_readers, get_exp_name, get_opt, get_scheduler


def prepare_run(args):
    root = Path(args.results_base_folder)
    args.exp_dir = root / args.experiment_name / get_exp_name(args)
    args.csv_dir = args.exp_dir / "logs"
    if args.mode == "noise":
        if args.resume_from:
            raise ValueError("Use --noise_steps to select training checkpoints in noise mode.")
        args.noise_output_dir = (
            Path(args.noise_output_dir)
            if args.noise_output_dir
            else root / "noise" / args.layer_type
        )
        steps = args.noise_steps or np.linspace(0, args.iterations, args.save_cnt, dtype=int)
        for step in steps:
            path = args.exp_dir / "ckpts" / f"itr_{step}" / "main.pt"
            if not path.is_file():
                raise FileNotFoundError(f"Missing checkpoint: {path}")
        return

    latest = args.exp_dir / "ckpts" / "latest"
    if not args.resume_from and (latest / "main.pt").is_file():
        if not args.auto_resume:
            raise FileExistsError(f"Checkpoint exists at {latest}; choose a new results directory.")
        args.resume_from = str(latest)
    if args.resume_from and not (Path(args.resume_from) / "main.pt").is_file():
        raise FileNotFoundError(f"No main.pt under {args.resume_from}")


def run(args, backend, tracker):
    readers = get_data_readers(args, verbose=backend.is_master_process())
    raw_model = get_model(args).to(args.device)
    model = backend.transform_model(raw_model)
    groups = raw_model.get_parameter_group_specs(config=args)
    parameters = dict(model.named_parameters())
    for group in groups:
        group["params"] = [
            parameters[local_name]
            for name in group["params"]
            for local_name in backend.translate_model_parameter_name_for_node(name)
        ]
    if tracker is not None:
        tracker.log(
            {
                "parameters": raw_model.get_num_params(),
                "optimized_parameters": sum(p.numel() for g in groups for p in g["params"]),
            }
        )
    opt = get_opt(args, model, groups)
    scheduler = get_scheduler(args, opt, groups)
    if args.mode == "train":
        stats = train(model, opt, readers, scheduler, args.exp_dir, backend, args.save_cnt, args)
        if backend.is_master_process():
            stats["args"] = vars(args)
            with (args.exp_dir / "summary.json").open("w", encoding="utf-8") as stream:
                json.dump(stats, stream, indent=2, default=str)
    else:
        source = readers["train"]
        noise_reader = DataReader(
            data_src=source.data if source.keep_in_ram else source.data_path,
            batch_size=1,
            sequence_length=args.sequence_length,
            seed=args.data_seed,
            with_replacement=True,
            auto_shard=True,
            keep_in_ram=args.data_in_ram,
        )
        eval_noise(
            model=model,
            opt=opt,
            datareaders=readers,
            scheduler=scheduler,
            cfg=args,
            exp_dir=args.exp_dir,
            distributed_backend=backend,
            save_cnt=args.save_cnt,
            noise_reader=noise_reader,
        )


def main(args):
    backend = distributed.make_backend_from_args(args)
    tracker = None
    try:
        args = backend.get_adjusted_args_for_process(args)
        args.world_size = backend.get_world_size()
        args.full_eval_at = args.full_eval_at or []
        if "cuda" in args.device:
            torch.cuda.set_device(torch.device(args.device))
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        np.random.seed(args.seed)
        prepare_run(args)

        if backend.is_master_process():
            print(f"{args.mode}: {args.exp_dir}", flush=True)
            if args.wandb:
                import wandb

                prefix = "" if args.wandb_run_prefix == "none" else args.wandb_run_prefix + "_"
                tracker = wandb.init(
                    project=args.wandb_project,
                    entity=args.wandb_entity,
                    name=f"{prefix}{args.mode}_{args.dataset}_{get_exp_name(args)}",
                    config=json.loads(json.dumps(vars(args), default=str)),
                )
                tracker.define_metric("iter")
                for key in ("train/*", "val/*", "lr"):
                    tracker.define_metric(key, step_metric="iter")
        run(args, backend, tracker)
    finally:
        if tracker is not None:
            tracker.finish()
        backend.finalize()


if __name__ == "__main__":
    main(get_args()[0])
