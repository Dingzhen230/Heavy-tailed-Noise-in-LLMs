import torch


class NSGD(torch.optim.Optimizer):
    """Normalize the full momentum vector after the gradient EMA (Algorithm 5)."""

    def __init__(self, params, lr=1e-3, momentum=0, weight_decay=0):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0 <= momentum < 1:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if weight_decay < 0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        updates = []
        for group in self.param_groups:
            beta = group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = p.grad.clone()
                else:
                    state["momentum_buffer"].lerp_(p.grad, 1 - beta)
                updates.append((p, state["momentum_buffer"], group))

        if updates:
            lengths = torch.stack([torch.linalg.vector_norm(m) for _, m, _ in updates])
            norm = torch.linalg.vector_norm(lengths)
            denominator = torch.where(norm == 0, torch.ones_like(norm), norm)
            for p, momentum, group in updates:
                lr = group["lr"]
                if group["weight_decay"]:
                    p.mul_(1 - lr * group["weight_decay"])
                p.addcdiv_(momentum, denominator, value=-lr)
        return loss
