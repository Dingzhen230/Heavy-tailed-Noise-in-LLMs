import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from .metrics import MetricLog, global_loss
from .utils import (
    eval,
    get_batch,
    get_parameter_norms,
    load_checkpoint,
    load_worker_state,
    save_checkpoint,
    save_worker_state,
    unwrap_model,
    visualize_routing,
)


def eval_and_log(tokens, curr_iter, epoch, model, val_reader, type_ctx, cfg, metrics):
    raw_model = unwrap_model(model)
    raw_model.eval()
    full_eval = curr_iter == cfg.iterations or curr_iter in cfg.full_eval_at
    batches = val_reader.num_batches()
    if not full_eval:
        batches = min(batches, cfg.eval_batches)
    val_reader.set_step(0)
    acc, loss, perplexity, aux, routing = eval(
        raw_model,
        val_reader,
        cfg.device,
        max_num_batches=batches,
        ctx=type_ctx,
        moe=cfg.moe,
        get_router_logits=cfg.moe and cfg.plot_router_logits,
        cfg=cfg,
    )
    print(
        f"Eval: iter={curr_iter} epoch={epoch:.3f} loss={loss:.4f} "
        f"perplexity={perplexity:.4f} accuracy={acc:.4f}"
    )
    metrics.record("val_loss", curr_iter, loss)
    metrics.record("val_acc", curr_iter, acc)
    if cfg.wandb:
        import wandb

        prefix = "final-val" if full_eval else "val"
        logs = {
            "tokens": tokens,
            "iter": curr_iter,
            f"{prefix}/loss": loss,
            f"{prefix}/perplexity": perplexity,
            f"{prefix}/acc": acc,
            **aux,
        }
        if cfg.moe and cfg.plot_router_logits:
            logs.update(visualize_routing(routing, cfg))
        if cfg.eval_seq_prefix != "none" and (
            curr_iter % (cfg.eval_interval * 5) == 0 or curr_iter == cfg.iterations
        ):
            text = raw_model.generate_from_string(
                cfg.eval_seq_prefix, max_new_tokens=40, temperature=0.9, top_k=None
            )
            logs["generated-text"] = wandb.Table(
                columns=["itr", "val-pp", "text"], data=[[curr_iter, perplexity, text]]
            )
        wandb.log(logs)
    raw_model.train()


def train(model, opt, datareaders, scheduler, exp_dir, distributed_backend, save_cnt, cfg):
    master = distributed_backend.is_master_process()
    not_compiled_model = model
    if cfg.compile:
        model = torch.compile(model)

    type_ctx = nullcontext()
    if torch.device(cfg.device).type == "cuda" and cfg.dtype != "float32":
        type_ctx = torch.amp.autocast("cuda", dtype=getattr(torch, cfg.dtype))

    curr_iter = 0
    if cfg.resume_from:
        ckpt_dir = Path(cfg.resume_from)
        curr_iter = load_checkpoint(model, opt, scheduler, ckpt_dir / "main.pt", cfg.device)
        load_worker_state(ckpt_dir)
        if not 0 <= curr_iter <= cfg.iterations:
            raise ValueError(f"Checkpoint step {curr_iter} outside the training schedule")
        if master:
            print(f"Resuming at step {curr_iter} from {ckpt_dir}")

    if cfg.weight_average or cfg.exponential_weight_average:
        from .weight_averaging import ExponentialWeightAverager, WeightAverager, eval_ewa, eval_wa

    if cfg.weight_average:
        if curr_iter % cfg.wa_interval:
            raise ValueError("Resume weight averaging at a multiple of --wa_interval")
        weight_averager = WeightAverager(
            not_compiled_model,
            horizon=cfg.wa_horizon,
            interval=cfg.wa_interval,
            save_dir=None if cfg.wa_use_temp_dir else exp_dir / "avgs",
            dtype={
                "float32": torch.float32,
                "float64": torch.float64,
            }[cfg.wa_dtype],
            count=curr_iter,
        )
    if cfg.exponential_weight_average:
        ewa = ExponentialWeightAverager(
            not_compiled_model,
            interval=cfg.ewa_interval,
            decay=cfg.ewa_decay,
            warmup=cfg.warmup_steps if cfg.ewa_after_warmup else 0,
            dtype={
                "float32": torch.float32,
                "float64": torch.float64,
            }[cfg.wa_dtype],
        )

    if distributed_backend.is_master_process() and cfg.log_dynamics:
        from logger.logger import DynamicsLogger
        import yaml

        with open(cfg.dynamics_logger_cfg, "r") as f:
            dlcfg = yaml.safe_load(f)

        # Hooks into optimizer
        dlogger = DynamicsLogger(model, opt, dlcfg, cfg.results_base_folder, wandb=cfg.wandb)
        dlogger.iteration = curr_iter

    substep = curr_iter * cfg.acc_steps
    train_reader, val_reader = datareaders["train"], datareaders["val"]
    train_reader.set_step(substep)
    metrics = MetricLog(cfg.csv_dir, curr_iter if cfg.resume_from else None) if master else None
    ws = distributed_backend.get_world_size()
    tokens_per_step = ws * cfg.acc_steps * cfg.sequence_length * cfg.batch_size
    noise_steps = set(np.linspace(0, cfg.iterations, num=save_cnt, dtype=int))
    grad_norms = []
    model.train()

    while curr_iter <= cfg.iterations:
        destinations = []
        if cfg.permanent_ckpt_interval > 0 and curr_iter % cfg.permanent_ckpt_interval == 0:
            destinations.append(str(curr_iter))
        if cfg.latest_ckpt_interval > 0 and (
            curr_iter % cfg.latest_ckpt_interval == 0 or curr_iter == cfg.iterations
        ):
            destinations.append("latest")
        if curr_iter in noise_steps:
            destinations.append(f"itr_{curr_iter}")
        for name in destinations:
            ckpt_dir = exp_dir / "ckpts" / name
            save_worker_state(ckpt_dir)
            if ws > 1:
                dist.barrier()
            if master:
                save_checkpoint(model, opt, scheduler, curr_iter, ckpt_dir)

        tokens = tokens_per_step * curr_iter
        epoch = tokens / train_reader.num_tokens
        if (
            curr_iter % cfg.eval_interval == 0
            or curr_iter == cfg.iterations
            or curr_iter in cfg.full_eval_at
        ):
            if master:
                eval_and_log(tokens, curr_iter, epoch, model, val_reader, type_ctx, cfg, metrics)

            if curr_iter > cfg.wa_interval and cfg.weight_average:
                eval_wa(
                    curr_iter,
                    not_compiled_model,
                    weight_averager,
                    val_reader,
                    type_ctx,
                    distributed_backend,
                    cfg,
                    full_eval=(curr_iter in cfg.full_eval_at),
                )

            if cfg.exponential_weight_average:
                eval_ewa(
                    curr_iter,
                    not_compiled_model,
                    ewa,
                    val_reader,
                    type_ctx,
                    distributed_backend,
                    cfg,
                    full_eval=(curr_iter in cfg.full_eval_at),
                )

        if curr_iter == cfg.iterations:
            break

        start = time.perf_counter()
        log_step = cfg.log_interval > 0 and (curr_iter + 1) % cfg.log_interval == 0
        if log_step:
            loss_sum = torch.zeros((), device=cfg.device)
        for microstep in range(cfg.acc_steps):
            x, y = get_batch(train_reader, device=cfg.device)
            with distributed_backend.get_context_for_microstep_forward(
                model=not_compiled_model,
                microstep_idx=microstep,
                gradient_accumulation_steps=cfg.acc_steps,
            ):
                with type_ctx:
                    outputs = model(x, targets=y, moe=cfg.moe)
                loss = outputs["loss"]
                if log_step:
                    loss_sum.add_(loss.detach())
                (loss / cfg.acc_steps).backward()

        if cfg.grad_clip:
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            if cfg.wandb and master and cfg.log_interval:
                grad_norms.append(norm.detach())

        lrs = [group["lr"] for group in opt.param_groups]
        opt.step()
        if scheduler is not None:
            scheduler.step()
        opt.zero_grad(set_to_none=True)
        curr_iter += 1

        if cfg.weight_average:
            weight_averager.step(not_compiled_model, master)
        if cfg.exponential_weight_average:
            ewa.step(not_compiled_model, master)

        if log_step:
            train_loss = global_loss(loss_sum, cfg.acc_steps)
            elapsed = time.perf_counter() - start
            if master:
                metrics.record("train_loss", curr_iter, train_loss)
                print(
                    f"Train: iter={curr_iter} loss={train_loss:.4f} "
                    f"iter_dt={elapsed:.2e}s lr={lrs[0]:.2e}"
                )
                if cfg.wandb:
                    import wandb

                    norms = torch.stack(grad_norms) if grad_norms else torch.zeros(1)
                    extra = {}
                    if cfg.log_parameter_norms:
                        extra["model_norm"] = get_parameter_norms(
                            unwrap_model(model), cfg.norm_order
                        )
                    wandb.log(
                        {
                            **extra,
                            "tokens": tokens_per_step * curr_iter,
                            "iter": curr_iter,
                            "train/loss": train_loss,
                            "train/perplexity": float(np.exp(train_loss)),
                            "lr": lrs[0],
                            "iter_dt": elapsed,
                            "max_grad_norm": norms.max().item(),
                            "mean_grad_norm": norms.mean().item(),
                            **{f"train/{k}": v for k, v in outputs["aux_losses"].items()},
                        }
                    )
                    grad_norms.clear()

    return metrics.history if master else {}
