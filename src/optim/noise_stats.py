"""Empirical gradient-noise statistics. Samples stay on CPU; reduce only summaries."""

import math

import torch
import torch.distributed as dist


ROW_EPSILON = 1e-8


def _sum(values, device):
    if dist.is_initialized() and dist.get_world_size() > 1:
        values = values.to(device)
        dist.all_reduce(values, op=dist.ReduceOp.SUM)
    return values.cpu()


def _chunks(samples):
    # Bound scratch memory independently of the number of sampled gradients.
    return samples.split(max(1, 4_000_000 // samples[0].numel()))


def alpha_estimates(samples, coordinates, device):
    """One log-norm estimate for the full matrix, followed by one per coordinate."""
    flat = samples.flatten(1)
    count = len(flat)
    block = next((m for m in range(math.isqrt(count), 1, -1) if count % m == 0), None)
    if block is None:
        return [None] * (1 + len(coordinates)), None

    def log_norms(x):
        norms = torch.linalg.vector_norm(x, dim=1, keepdim=True)
        return torch.cat((norms, x[:, coordinates].abs()), dim=1).log()

    # Each rank uses complete equal-sized blocks. Zero norms make the
    # corresponding log estimator undefined; do not replace them by epsilon.
    differences = torch.zeros(1 + len(coordinates), dtype=torch.float64)
    for group in flat.split(block):
        block_sum = torch.zeros(flat.shape[1], dtype=torch.float64)
        for chunk in _chunks(group):
            x = chunk.double()
            block_sum.add_(x.sum(dim=0))
            differences.sub_(log_norms(x).sum(dim=0))
        differences.add_(log_norms(block_sum[None])[0], alpha=block)
    pooled = _sum(torch.cat((differences, differences.new_tensor([count]))), device)
    ratios = pooled[:-1] / (pooled[-1] * math.log(block))
    estimates = [1 / r if math.isfinite(r) and r != 0 else None for r in ratios.tolist()]
    return estimates, block


def histogram_values(samples, coordinates, p, device, histogram_p):
    """Gather norms and signed residuals, then compute each coordinate's error power."""
    flat = samples.flatten(1)
    norms = torch.cat([torch.linalg.vector_norm(x.double(), ord=p, dim=1) for x in _chunks(flat)])
    values = torch.cat((norms[:, None], flat[:, coordinates]), dim=1)
    if dist.is_initialized() and dist.get_world_size() > 1:
        values = values.to(device)
        gathered = [torch.empty_like(values) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered, values)
        values = torch.cat(gathered)
    values = values.cpu()
    residuals = values[:, 1:]
    powers = residuals.abs().pow(residuals.new_tensor(histogram_p))
    if not torch.isfinite(powers).all():
        raise FloatingPointError("Non-finite coordinate histogram; check the estimated powers.")
    return values[:, 0], powers, residuals


def row_scales(samples, p, device, eps=ROW_EPSILON):
    """Pool raw absolute powers before taking a root, including every matrix row."""
    b, m, n = samples.shape
    sums = torch.zeros(m + 1, dtype=torch.float64)
    sums[-1] = b * n
    for chunk in _chunks(samples):
        powers = chunk.abs().double().pow_(p)
        sums[:-1].add_(powers.sum(dim=(0, 2)))
    pooled = _sum(sums, device)
    return (pooled[:-1] / pooled[-1]).pow_(1 / p).add_(eps)


def scatter_values(samples, mean, coordinates, p):
    """Return (gradient power, noise moment) for the matrix and each coordinate."""
    v = row_scales(samples, p, mean.device)
    # Appendix F.5: use the same pooled row scales in both factors.
    weights = v.sum() / v
    sums = torch.zeros(2 + len(coordinates), dtype=torch.float64)
    sums[-1] = len(samples)
    for chunk in _chunks(samples):
        squared_rows = chunk.double().square().sum(dim=2)
        sums[0] += (squared_rows @ weights).pow_(p / 2).sum()
    selected = samples.flatten(1)[:, coordinates].double()
    sums[1:-1] = selected.abs().pow_(p).sum(dim=0)
    pooled = _sum(sums, mean.device)
    y = pooled[:-1] / pooled[-1]
    x = (
        torch.cat(
            (
                torch.linalg.matrix_norm(mean, ord="nuc").reshape(1),
                mean.flatten()[coordinates].abs(),
            )
        )
        .cpu()
        .double()
        .pow_(p)
    )
    values = torch.stack((x, y), dim=1)
    if not torch.isfinite(values).all():
        raise FloatingPointError(f"Non-finite noise statistic with p={p}; check --noise_p.")
    return values.tolist()
