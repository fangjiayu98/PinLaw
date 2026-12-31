"""Marginal CRPS for a mixture on the mapped, pre-observation scale."""

import torch
from refresh import forecast_score


class _Intervals(torch.autograd.Function):
    @staticmethod
    def forward(ctx, src, ix):
        ctx.save_for_backward(ix)
        ctx.n = src.shape[-1]
        return src.gather(-1, ix)

    @staticmethod
    def backward(ctx, delta):
        (ix,) = ctx.saved_tensors
        return torch.stack([(delta * (ix == i)).sum(-1) for i in range(ctx.n)], dim=-1), None


def interval(src, ix):
    return _Intervals.apply(src, ix)


class _Permutation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, p, ix):
        ctx.save_for_backward(ix)
        return p.gather(-1, ix)

    @staticmethod
    def backward(ctx, grad):
        (ix,) = ctx.saved_tensors
        return grad.gather(-1, ix.argsort(-1)), None


def _cross_absolute(law, values, prob):
    """E|C-D| from the integrated CDF of C at all discrete outcomes D."""
    levels = law["a"].contiguous()
    values = values.contiguous()
    # One lookup per atom across all leads. Keep the history [B,C,J].
    order = torch.searchsorted(levels, values.flatten(-2), right=False).view_as(values)
    j = levels.size(-1)
    prefix = values.new_ones(j, j + 1).triu(1)
    preceding = interval(law["w"] @ prefix, order)
    removed = interval(law["integ"] @ prefix, order)
    z = (values - law["m"].unsqueeze(-1)) / law["b"].unsqueeze(-1)
    t = z + 2.0 * preceding - law["total"].unsqueeze(-1)
    # Only G from refresh.primitives is needed here. Use the same derivative
    # at zero. The left CDF is a valid subgradient at a historical level.
    v = law["v"].unsqueeze(-1)
    positive = t >= 0.0
    tail = 0.5 * torch.exp(torch.where(positive, -t, t)) * torch.where(positive, 1.0 + v, 1.0 - v)
    integrated = torch.where(positive, t - v, 0.0) + tail - removed
    absolute = law["stdmean"].unsqueeze(-1) - z + 2.0 * integrated
    return law["b"] * (prob * absolute).sum(-1)


def mixed_crps(law, values, prob, g, y):
    """Return [B,C,H] scores. g is the probability of the discrete law.

    law is the result of refresh.distribution. values contains mapped paths
    [B,C,H,K]. prob sums to one over K and may be shared over leads.
    The two components must be on the same scale before any outer bounds.
    """
    continuous = forecast_score(law, y)
    half_cc = law["b"] * law["spread"]
    # Integrate F_D(1-F_D) across successive atoms. Repeated values give
    # zero-length intervals. No panel of all K by K distances is needed.
    order = values.detach().argsort(dim=-1, stable=True)
    atoms = _Permutation.apply(values, order)
    p = _Permutation.apply(prob.expand_as(values), order)
    k = values.size(-1)
    cdf = p @ p.new_ones(k, k - 1).triu()
    half_dd = (atoms.diff(dim=-1) * cdf * (1.0 - cdf)).sum(-1)
    discrete = (prob * (values - y.unsqueeze(-1)).abs()).sum(-1) - half_dd
    cross = _cross_absolute(law, values, prob)
    # CRPS of a mixture includes a negative between-component energy term.
    return (1.0 - g) * continuous + g * discrete - g * (1.0 - g) * (cross - half_cc - half_dd)
