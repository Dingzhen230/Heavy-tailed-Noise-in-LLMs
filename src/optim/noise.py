import csv
import json
import random
import re
import warnings
from contextlib import nullcontext
from pathlib import Path

import torch

from .noise_stats import ROW_EPSILON, alpha_estimates, histogram_values, scatter_values
from .utils import load_checkpoint, sample_gradient, single_step


def _calibrate(samples, coordinates, step, cfg, world_size, master, prefix):
    estimates, block = alpha_estimates(samples, coordinates, cfg.device)
    raw = estimates[0]
    override = getattr(cfg, "noise_p", None)
    if override is not None and not 1 < override <= 2:
        raise ValueError("--noise_p must satisfy 1 < p <= 2.")
    p = override if override is not None else raw
    histogram_p = [a if override is None and a is not None and a > 0 else p for a in estimates[1:]]
    in_range = raw is not None and 1 < raw <= 2
    if master:
        metadata = {
            "checkpoint": step,
            "layer_type": cfg.layer_type,
            "shape": list(samples.shape[1:]),
            "coordinates": coordinates,
            "coordinate_seed": getattr(cfg, "coordinate_seed", 42),
            "alpha_raw": raw,
            "alpha_in_range": in_range,
            "alpha_by_coordinate": dict(zip(coordinates, estimates[1:])),
            "histogram_p_by_coordinate": dict(zip(coordinates, histogram_p)),
            "alpha_block_size": block,
            "alpha_null_reason": None,
            "p": p,
            "p_source": "override" if override is not None else "alpha_raw",
            "row_epsilon": ROW_EPSILON,
            "world_size": world_size,
            "calibration_samples_per_rank": len(samples),
            "measurement_samples_per_rank": getattr(cfg, "measurement_samples", 256),
        }
        if None in estimates:
            metadata["alpha_null_reason"] = (
                "no complete nontrivial blocks"
                if block is None
                else "zero norm or undefined reciprocal"
            )
        with Path(f"{prefix}_metadata_itr_{step}.json").open("w") as f:
            json.dump(metadata, f, indent=2, allow_nan=False)
        if not in_range:
            warnings.warn(
                f"Checkpoint {step}: alpha_raw={raw} outside (1, 2]; "
                f"empirical p={p} ({metadata['p_source']})."
            )
    if p is None or p <= 0:
        raise ValueError(f"Checkpoint {step}: alpha_raw={raw}; specify --noise_p in (1, 2].")
    return p, raw, histogram_p


def _write_tables(prefix, step, coordinates, hist, curves, use_wandb, p, alpha):
    if use_wandb:
        import wandb

        log = {"step": step, "p": p, "alpha": alpha}

    def save(name, columns, rows):
        path = Path(f"{prefix}_{name}_itr_{step}.csv")
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(columns)
            writer.writerows(rows)
        if use_wandb:
            log[path.stem] = wandb.Table(columns=columns, data=rows)

    norms, powers, residuals = hist
    save("norm_global", ["norm_val"], norms[:, None].tolist())
    for i, j in enumerate(coordinates):
        rows = torch.stack((powers[:, i], residuals[:, i]), dim=1)
        save(f"norm_idx_{j}", ["norm_val", "residual"], rows.tolist())
    for key, curve in zip(["v"] + [f"coordinate-{j}" for j in coordinates], curves):
        save(f"type_{key}", ["nabla_norm", "noise_norm", "itr"], curve)
    if use_wandb:
        wandb.log(log)


def eval_noise(
    model,
    opt,
    datareaders,
    scheduler,
    cfg,
    exp_dir,
    distributed_backend,
    noise_reader,
):
    """Measure each checkpoint and up to sample_itr - 1 subsequent training states."""
    sample_itr = cfg.sample_itr
    sample_idx_num = cfg.sample_coordinates
    if sample_itr < 1 or sample_idx_num < 1:
        raise ValueError("sample_itr and sample_coordinates must be positive.")
    train_reader = datareaders["train"]
    master = distributed_backend.is_master_process()
    world_size = distributed_backend.get_world_size()
    output = Path(cfg.noise_output_dir)
    if master:
        output.mkdir(parents=True, exist_ok=True)
    prefix = output / ("opt_" + re.sub(r"[^a-zA-Z0-9_-]", "_", cfg.opt))
    type_ctx = nullcontext()
    if torch.device(cfg.device).type == "cuda" and cfg.dtype != "float32":
        type_ctx = torch.amp.autocast("cuda", dtype=getattr(torch, cfg.dtype))

    for step in cfg.noise_steps:
        if not 0 <= step <= cfg.iterations:
            raise ValueError(f"Noise checkpoint {step} is outside [0, {cfg.iterations}].")
        checkpoint = Path(exp_dir) / "ckpts" / f"itr_{step}" / "main.pt"
        loaded = load_checkpoint(model, opt, scheduler, checkpoint, cfg.device)
        if loaded != step:
            raise ValueError(
                f"Checkpoint {checkpoint} reports iteration {loaded}, expected {step}."
            )
        train_reader.set_step(step * cfg.acc_steps)
        # Keep the noise reader advancing independently of the replayed training reader.
        stop = min(step + sample_itr, cfg.iterations + 1)
        for itr in range(step, stop):
            if itr != step:
                single_step(model, opt, scheduler, train_reader, type_ctx, distributed_backend, cfg)
            count = cfg.calibration_samples if itr == step else cfg.measurement_samples
            samples, mean = sample_gradient(
                cfg, noise_reader, model, type_ctx, distributed_backend, count
            )
            if itr == step:
                rng = random.Random(getattr(cfg, "coordinate_seed", 42))
                coordinates = rng.sample(range(mean.numel()), min(sample_idx_num, mean.numel()))
                p, alpha, histogram_p = _calibrate(
                    samples, coordinates, step, cfg, world_size, master, prefix
                )
                hist = histogram_values(samples, coordinates, p, cfg.device, histogram_p)
                curves = [[] for _ in range(1 + len(coordinates))]
            values = scatter_values(samples, mean, coordinates, p)
            for curve, (x, y) in zip(curves, values):
                curve.append([x, y, itr])
            del samples, mean

        if master:
            _write_tables(prefix, step, coordinates, hist, curves, cfg.wandb, p, alpha)
