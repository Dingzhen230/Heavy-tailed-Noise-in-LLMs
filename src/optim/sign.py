import torch


class Signum(torch.optim.Optimizer):
    """Sign of the gradient EMA, initialized with the first observed gradient."""

    def __init__(self, params, lr=1e-3, momentum=0, weight_decay=0, nesterov=False):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0 <= momentum < 1:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if weight_decay < 0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if nesterov and not momentum:
            raise ValueError("Nesterov momentum requires positive momentum")
        super().__init__(
            params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay, nesterov=nesterov)
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr, beta = group["lr"], group["momentum"]
            for p in group["params"]:
                grad = p.grad
                if grad is None:
                    continue
                if group["weight_decay"]:
                    p.mul_(1 - lr * group["weight_decay"])

                state = self.state[p]
                state["step"] = state.get("step", 0) + 1
                if beta:
                    # m0 = g1 implies m1 = g1. Do not alias the gradient buffer.
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = grad.clone()
                    else:
                        state["momentum_buffer"].mul_(beta).add_(grad, alpha=1 - beta)
                    buf = state["momentum_buffer"]
                    grad = grad.add(buf, alpha=beta) if group["nesterov"] else buf
                p.add_(grad.sign(), alpha=-lr)
        return loss
