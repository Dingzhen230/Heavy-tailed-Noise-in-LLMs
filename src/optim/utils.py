import math
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist


def get_batch(datareader, device="cpu"):
    x, y = datareader.sample_batch()
    if "cuda" in torch.device(device).type:
        # pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
    else:
        x = x.to(device)
        y = y.to(device)
    return x, y


@torch.no_grad()
def eval(
    model,
    reader,
    device="cpu",
    max_num_batches=24,
    ctx=nullcontext(),
    moe=False,
    get_router_logits=False,
    cfg=None,
):
    assert not model.training

    loss_list_val, acc_list, loss_list_aux_val = [], [], {}
    router_logits = []

    for idx in range(max_num_batches):
        x, y = get_batch(reader, device=device)
        with ctx:
            outputs = model(x, targets=y, get_logits=True, moe=moe)
        val_loss = outputs["loss"]

        loss_list_val.append(val_loss)
        acc_list.append((outputs["logits"].argmax(-1) == y).float().mean())

        # auxiliary losses are optional
        for k, v in outputs["aux_losses"].items():
            loss_list_aux_val[k] = loss_list_aux_val.get(k, [])
            loss_list_aux_val[k].append(v)

        # router logits for MoE visualization
        if get_router_logits:
            # shape [layers, batch_size * sequence_length, num_experts]
            logits = outputs["router_logits"]
            # shape [max_batches, layers, batch_size * sequence_length, num_experts]
            router_logits.append(logits)

    val_acc = torch.stack(acc_list).mean().item()
    val_loss = torch.stack(loss_list_val).mean().item()
    val_perplexity = math.exp(val_loss)
    val_aux_losses = {
        f"val/{k}": torch.stack(v).mean().item() for k, v in loss_list_aux_val.items()
    }

    if get_router_logits:
        # filter out the router logits that are not of the expected shape (happens for the last batch in
        # dataloader has a different batch size than the others)
        if cfg:
            intended_size = cfg.batch_size * cfg.sequence_length
        else:
            intended_size = x.shape[0] * x.shape[1]
        # shape [batches - 1, layers, batch_size * sequence_length, num_experts]
        router_logits = (
            torch.stack(
                [rl for rl in router_logits if rl.shape[1] == intended_size],
                dim=0,
            )
            .detach()
            .cpu()
        )

    return val_acc, val_loss, val_perplexity, val_aux_losses, router_logits


def unwrap_model(model):
    """Return the underlying module for both compiled and eager DDP models."""
    while True:
        if isinstance(model, torch.nn.parallel.DistributedDataParallel):
            model = model.module
        elif hasattr(model, "_orig_mod"):
            model = model._orig_mod
        else:
            return model


def _save_atomic(state, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    temporary = path.with_suffix(".partial")
    torch.save(state, temporary)
    temporary.replace(path)


def save_checkpoint(model, opt, scheduler, itr, ckpt_dir: Path):
    checkpoint = {
        "model": unwrap_model(model).state_dict(),
        "optimizer": opt.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "itr": itr,
    }
    _save_atomic(checkpoint, ckpt_dir / "main.pt")


def load_checkpoint(model, opt, scheduler, ckpt_path, device):
    model = unwrap_model(model)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if scheduler is not None:
        saved = ckpt["scheduler"]
        is_lambda = isinstance(scheduler, torch.optim.lr_scheduler.LambdaLR)
        if saved is None or is_lambda != ("lr_lambdas" in saved):
            raise ValueError(
                "Checkpoint and requested learning-rate schedules differ. "
                "Use the original schedule (SCHEDULER=cos for cosine runs) or a new RUN_DIR."
            )
    state = ckpt["model"]
    expected = model.state_dict().keys()
    while state and state.keys() != expected:
        prefix = next(
            (p for p in ("_orig_mod.", "module.") if all(k.startswith(p) for k in state)), None
        )
        if prefix is None:
            break
        torch.nn.modules.utils.consume_prefix_in_state_dict_if_present(state, prefix)
    model.load_state_dict(state)
    opt.load_state_dict(ckpt["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(ckpt["scheduler"])
    return ckpt["itr"]


def _worker_path(ckpt_dir):
    rank = dist.get_rank() if dist.is_initialized() else 0
    return ckpt_dir / f"worker_{rank}.pt"


def save_worker_state(ckpt_dir: Path):
    state = {
        "rng_torch_cpu": torch.random.get_rng_state(),
        "rng_torch_gpu": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        "rng_np": np.random.get_state(),
        "rng_python": random.getstate(),
    }
    _save_atomic(state, _worker_path(ckpt_dir))


def load_worker_state(ckpt_dir: Path):
    state = torch.load(_worker_path(ckpt_dir), map_location="cpu", weights_only=False)
    torch.random.set_rng_state(state["rng_torch_cpu"])
    if state["rng_torch_gpu"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["rng_torch_gpu"])
    np.random.set_state(state["rng_np"])
    random.setstate(state["rng_python"])


def get_parameter_norms(model, order=2):
    model_norm = 0
    for p in model.parameters():
        param_data = p.detach().data
        if order == float("inf"):
            param_norm = param_data.norm(p=order)
            model_norm = max(model_norm, param_norm.item())
        else:
            param_norm = param_data.norm(p=order)
            model_norm += param_norm.item() ** order

    if order != float("inf"):
        model_norm = model_norm ** (1.0 / order)

    return model_norm


def visualize_routing(router_logits, extra_args):
    import wandb

    # router_logits: [batches, layers, batch_size * sequence_length, num_experts]
    logs = {}

    n_layers = extra_args.n_layer
    num_experts = extra_args.moe_num_experts
    num_experts_per_tok = extra_args.moe_num_experts_per_tok

    # histogram over all logits to see distribution
    logs["router/logits"] = wandb.Histogram(
        router_logits.type(torch.float32).flatten().cpu().numpy()
    )

    # distribution over experts for layer 0, layer n/2, n-1
    for layer in [0, n_layers // 2, n_layers - 1]:
        router_logits_layer = router_logits[:, layer]
        # shape [batches, batch_size * sequence_length, num_experts_per_tok]
        weights, selected_experts = torch.topk(router_logits_layer, num_experts_per_tok, dim=-1)
        # shape [batches, batch_size * sequence_length, num_experts_per_tok, num_experts]
        expert_mask = torch.nn.functional.one_hot(selected_experts, num_experts)
        # For a given token, determine if it was routed to a given expert.
        # Shape: [batches, batch_size * sequence_length, num_experts]
        expert_mask, _ = torch.max(expert_mask, dim=-2)
        # shape [num_experts]
        tokens_per_expert = torch.mean(expert_mask, dim=(0, 1), dtype=torch.float32)
        layer_token_routing = {
            f"router/layer_{layer}_expert_{i}_selection": tokens_per_expert[i].item()
            for i in range(num_experts)
        }
        logs.update(layer_token_routing)
    return logs


# functions for noise analysis


def gradient_target(cfg, model):
    """Select a fixed matrix (and optional row subset) without consuming a batch."""
    if cfg.layer_type == "attention":
        blocks = model.transformer.h
        return blocks[len(blocks) // 2].attn.c_attn.weight, None
    if cfg.layer_type == "embedding":
        weight = model.transformer.wte.weight
        generator = torch.Generator(device="cpu").manual_seed(getattr(cfg, "coordinate_seed", 42))
        rows = torch.randperm(weight.size(0), generator=generator)[:2048]
        return weight, rows.to(weight.device)
    raise ValueError(f"Unknown noise layer: {cfg.layer_type}")


def sample_gradient(cfg, noise_reader, model, type_ctx, distributed_backend, sample_per_rank=128):
    """Return local centered matrix samples on CPU and their pooled mean on device."""
    if sample_per_rank < 1:
        raise ValueError("Sampling requires at least one sequence per rank.")
    model.eval()
    target, rows = gradient_target(cfg, distributed_backend.get_raw_model(model))
    shape = (len(rows) if rows is not None else target.size(0), target.size(1))
    samples = torch.empty((sample_per_rank, *shape), dtype=torch.float32, device="cpu")
    mean = torch.zeros(shape, dtype=torch.float64, device=cfg.device)
    # Each local gradient is one observation. Only its sum is synchronized.
    no_sync = getattr(model, "no_sync", nullcontext)
    for i in range(sample_per_rank):
        model.zero_grad(set_to_none=True)
        x, y = get_batch(noise_reader, device=cfg.device)
        with no_sync():
            with type_ctx:
                loss = model(x, targets=y)["loss"]
            loss.backward()
        if target.grad is None:
            raise RuntimeError(f"No gradient for the requested {cfg.layer_type} matrix.")
        grad = target.grad.detach()
        if rows is not None:
            grad = grad.index_select(0, rows)
        samples[i].copy_(grad)
        mean.add_(grad)

    model.zero_grad(set_to_none=True)
    world_size = distributed_backend.get_world_size()
    if world_size > 1:
        dist.all_reduce(mean, op=dist.ReduceOp.SUM)
    mean = mean.div_(world_size * sample_per_rank).float()
    if not torch.isfinite(mean).all():
        raise FloatingPointError("Non-finite gradient while sampling noise.")
    samples.sub_(mean.cpu())
    return samples, mean


def single_step(model, opt, scheduler, train_reader, type_ctx, distributed_backend, cfg):
    model.train()
    model.zero_grad(set_to_none=True)
    for microstep_idx in range(cfg.acc_steps):
        x, y = get_batch(train_reader, device=cfg.device)
        with distributed_backend.get_context_for_microstep_forward(
            model=model,
            microstep_idx=microstep_idx,
            gradient_accumulation_steps=cfg.acc_steps,
        ):
            with type_ctx:
                outputs = model(x, targets=y, moe=cfg.moe)
            (outputs["loss"] / cfg.acc_steps).backward()
    if cfg.grad_clip != 0.0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
    opt.step()
    if scheduler is not None:
        scheduler.step()
    opt.zero_grad(set_to_none=True)
