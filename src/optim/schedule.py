import math

import numpy as np
from torch.optim.lr_scheduler import OneCycleLR


class LinearWarmupLR(OneCycleLR):
    """Warm up linearly to the peak, then apply the requested decay curve."""

    def __init__(self, optimizer, max_lr, total_steps, warmup_steps, decay, final_div_factor):
        self.warmup_steps = max(1, warmup_steps)
        super().__init__(
            optimizer,
            max_lr=max_lr,
            total_steps=total_steps,
            pct_start=self.warmup_steps / total_steps,
            anneal_strategy=decay,
            cycle_momentum=False,
            div_factor=100,
            final_div_factor=final_div_factor,
        )

    def get_lr(self):
        if self.last_epoch >= self.total_steps:
            return [group["min_lr"] for group in self.optimizer.param_groups]
        if self.last_epoch >= self.warmup_steps:
            return super().get_lr()
        # Update 1 uses the initial rate; update warmup_steps uses the peak.
        t = self.last_epoch / (self.warmup_steps - 1) if self.warmup_steps > 1 else 1.0
        return [
            (1 - t) * group["initial_lr"] + t * group["max_lr"]
            for group in self.optimizer.param_groups
        ]

    def load_state_dict(self, state_dict):
        # Existing OneCycleLR checkpoints retain their original warmup on replay.
        super().load_state_dict({"warmup_steps": 0, **state_dict})


def cos_inf_schedule(n_iterations, n_warmup, div_factor, final_div_factor, n_inf):
    """Cosine annealing with warmup and _constant_ final_lr after cycle ended.
    Args:
        n_iterations: total number of iterations
        n_warmup: number of warmup iterations
        div_factor: initial division factor for warmup
        final_div_factor: final division factor for final lr
        n_inf: number of iterations for the final lr (constant lr after cycle ended)
    Returns:
        schedule: a function that takes the current iteration and
        returns the multiplicative factor for the learning rate
    """
    max_lr = 1.0
    base_lr = max_lr / div_factor
    final_lr = base_lr / final_div_factor

    n_anneal_steps = n_iterations - n_inf

    def schedule(step):
        if step < n_warmup:
            return (step / n_warmup) + (1 - step / n_warmup) / div_factor
        elif step < n_anneal_steps:
            t = (step - n_warmup) / (n_anneal_steps - n_warmup)
            lr = final_lr + 0.5 * (max_lr - final_lr) * (1 + np.cos(np.pi * t))
            return lr
        else:
            return final_lr

    return schedule


def wsd_schedule(
    n_iterations,
    final_lr_factor=0.0,
    n_warmup=1000,
    init_div_factor=100,
    fract_decay=0.1,
    decay_type="linear",
):
    """Return WSD multipliers for LambdaLR, which calls schedule(0) before update 1."""
    if not 0 <= n_warmup < n_iterations:
        raise ValueError("Warmup steps must be in [0, iterations)")
    if not 0 <= fract_decay <= 1:
        raise ValueError("wsd_fract_decay must be in [0, 1]")
    if not 0 <= final_lr_factor <= 1:
        raise ValueError("wsd_final_lr_scale must be in [0, 1]")
    if decay_type == "exp" and final_lr_factor == 0:
        raise ValueError("Exponential decay requires a positive wsd_final_lr_scale")

    decay_steps = int(fract_decay * n_iterations)
    stable_end = n_iterations - decay_steps
    if n_warmup > stable_end:
        raise ValueError("WSD warmup and decay phases overlap")

    def schedule(step):
        update = step + 1
        if update < n_warmup:
            progress = step / (n_warmup - 1)
            return (1 - progress) / init_div_factor + progress
        if update <= stable_end or not decay_steps:
            return 1.0
        if update >= n_iterations:
            return final_lr_factor

        progress = (update - stable_end) / decay_steps
        if decay_type == "linear":
            scale = 1 - progress
        elif decay_type == "exp":
            return final_lr_factor**progress
        elif decay_type in ("cosine", "miror_cosine"):
            scale = (1 + math.cos(math.pi * progress)) / 2
            if decay_type == "miror_cosine":
                scale = 2 * (1 - progress) - scale
        elif decay_type == "square":
            scale = 1 - progress**2
        elif decay_type == "sqrt":
            scale = 1 - math.sqrt(progress)
        else:
            raise ValueError(f"Unknown WSD decay type: {decay_type}")
        return final_lr_factor + (1 - final_lr_factor) * scale

    return schedule
