"""Muon with an auxiliary AdamW update for DDP-replicated parameters.

Sources:
https://github.com/KellerJordan/modded-nanogpt
https://github.com/KellerJordan/Muon/tree/master
https://github.com/toothacher17/Megatron-LM/tree/moonshot/distributedmuon-impl
https://github.com/MoonshotAI/Moonlight
"""

import math

import torch


def zeropower_via_newtonschulz5(G, steps):
    """Approximate the polar factor with a fixed number of quintic iterations."""
    assert len(G.shape) == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G
    if G.size(0) > G.size(1):
        X = X.T

    # Ensure spectral norm is at most 1
    X = X / (X.norm() + 1e-7)
    # Perform the NS iterations
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A  # adapted from suggestion by @jxbz, @leloykun, and @YouJiacheng
        X = a * X + B @ X

    if G.size(0) > G.size(1):
        X = X.T
    return X


def adjust_lr_wd_for_muon(lr, matched_adamw_rms, param_shape):
    A, B = param_shape[:2]
    adjusted_ratio = math.sqrt(max(A, B)) * matched_adamw_rms
    adjusted_lr = lr * adjusted_ratio
    return adjusted_lr


class DistributedMuon(torch.optim.Optimizer):
    """Apply Muon to small-row matrices and AdamW to the remaining parameters.

    DDP synchronizes gradients before step(). Each rank updates its complete
    local model. The 10,000-row cutoff sends GPT token embeddings to AdamW
    and learned position embeddings to Muon.
    """

    def __init__(
        self,
        param_groups,
        lr=2e-2,
        weight_decay=0.1,
        matched_adamw_rms=0.2,
        momentum=0.95,
        nesterov=True,
        ns_steps=5,
        adamw_betas=(0.95, 0.95),
        adamw_eps=1e-8,
    ):
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            matched_adamw_rms=matched_adamw_rms,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            adamw_betas=adamw_betas,
            adamw_eps=adamw_eps,
        )

        if lr < 0 or weight_decay < 0 or not 0 <= momentum < 1:
            raise ValueError("Expected nonnegative lr and weight_decay, and momentum in [0, 1)")
        if ns_steps < 1:
            raise ValueError("Muon requires at least one Newton-Schulz iteration")
        if not all(0 <= beta < 1 for beta in adamw_betas):
            raise ValueError("AdamW betas must be in [0, 1)")
        super().__init__(param_groups, defaults)
        for group in self.param_groups:
            for p in group["params"]:
                self.state[p]["use_muon"] = p.ndim == 2 and p.size(0) < 10000

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            group["step"] = group.get("step", 0) + 1
            step = group["step"]
            beta1, beta2 = group["adamw_betas"]
            scale = (1 - beta1**step) / math.sqrt(1 - beta2**step)

            for p in group["params"]:
                grad = p.grad
                if grad is None:
                    continue

                state = self.state[p]
                if state["use_muon"]:
                    if "muon_buffer" not in state:
                        state["muon_buffer"] = torch.zeros_like(grad)
                    buf = state["muon_buffer"]
                    buf.mul_(momentum).add_(grad)
                    ns_input = grad.add(buf, alpha=momentum) if group["nesterov"] else buf
                    update = zeropower_via_newtonschulz5(
                        ns_input.bfloat16(), steps=group["ns_steps"]
                    )
                    step_lr = adjust_lr_wd_for_muon(lr, group["matched_adamw_rms"], p.shape)
                else:
                    if "adamw_exp_avg" not in state:
                        state["adamw_exp_avg"] = torch.zeros_like(grad)
                        state["adamw_exp_avg_sq"] = torch.zeros_like(grad)
                    avg = state["adamw_exp_avg"]
                    avg_sq = state["adamw_exp_avg_sq"]
                    avg.lerp_(grad, 1 - beta1)
                    avg_sq.lerp_(grad.square(), 1 - beta2)
                    update = avg / (group["adamw_eps"] + avg_sq.sqrt())
                    step_lr = lr / scale

                # The original recipe applies decay at the base group rate.
                p.mul_(1 - lr * group["weight_decay"])
                p.add_(update, alpha=-step_lr)
        return loss
