"""Training-only tools for a primed GQA surrounded by six converted GDN mixers."""

from collections import defaultdict
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn.utils import parametrize

from ..gqa_priming import FrozenGDN, PrimedTimeMix


@torch.no_grad()
def projected_head_deltas(student_features, student_o, teacher_features, teacher_o, heads):
    """Subtract the two gated head outputs in the common residual-stream coordinates.

    Pass the actual input to each O projection (after any activation cast) and
    its [hidden, heads * width] weight. This assumes bias-free O projections.
    """
    if heads < 1 or student_features.shape != teacher_features.shape:
        raise ValueError("expected matching features and a positive number of heads")
    width, remainder = divmod(student_features.size(-1), heads)
    if remainder or not width or teacher_o.shape != student_o.shape:
        raise ValueError("incompatible head or projection dimensions")
    if student_o.ndim != 2 or student_o.size(1) != heads * width:
        raise ValueError("expected [hidden, heads * width] output weights")
    with torch.autocast(student_features.device.type, enabled=False):

        def project(features, weight):
            return torch.einsum(
                "...hd,ohd->h...o",
                features.float().unflatten(-1, (heads, width)),
                weight.float().unflatten(-1, (heads, width)),
            )

        return project(teacher_features, teacher_o) - project(student_features, student_o)


@torch.no_grad()
def head_packets(student_mix, teacher_mix, head_deltas, suffix):
    """Carry projected head corrections through a fixed nonlinear suffix.

    head_deltas[h] is the difference between the teacher and student gated head
    features after their respective O column blocks. suffix takes a replacement
    central mixer output, applies the residual/FFN and the remaining layers
    with the same captured input/state, and returns the window exit.
    """
    count = len(head_deltas)
    if (
        not count
        or head_deltas.shape[1:] != student_mix.shape
        or teacher_mix.shape != student_mix.shape
    ):
        raise ValueError("expected H head deltas matching the two mixer outputs")
    start, end = suffix(student_mix), suffix(teacher_mix)
    delta = head_deltas.float()
    delta = delta + (teacher_mix.float() - student_mix.float() - delta.sum(0)) / count
    pieces = torch.zeros((count, *end.shape), device=end.device, dtype=torch.float32)
    for order in (range(count), reversed(range(count))):
        mix, previous = student_mix.float(), start.float()
        for step, head in enumerate(order):
            mix = mix + delta[head]
            current = (
                end.float() if step + 1 == count else suffix(mix.to(student_mix.dtype)).float()
            )
            pieces[head] += (current - previous) * 0.5
            previous = current
    return pieces


@torch.no_grad()
def head_allocation(scores, energy):
    """Balance the pilot's squared-gradient affinities against per-head packet energy.

    scores[i,h] sums squared gradients w.r.t. layer i's coefficients of the
    inner product of window exit and unit-norm packet h. A zero-energy head
    carries no signal and is split uniformly.
    """
    if scores.ndim != 2 or scores.size(0) != 7 or energy.shape != (scores.size(1),):
        raise ValueError("expected seven rows of head scores and one energy per head")
    if not (scores.isfinite().all() and energy.isfinite().all()):
        raise ValueError("nonfinite scores or energy")
    if (scores < 0).any() or (energy < 0).any() or not energy.numel():
        raise ValueError("expected nonnegative scores and energies for at least one head")
    active = energy > 0
    allocation = torch.full_like(scores, 1 / 7, dtype=torch.float32)
    if not active.any():
        return allocation
    mass = energy[active].double()
    mass = mass / mass.sum()
    a = scores[:, active].double().clamp_min(1e-12).log()
    a = a - a.mean(1, keepdim=True) - a.mean(0, keepdim=True) + a.mean()
    transport = (a / a.std().clamp_min(1e-4)).clamp(-5, 5).exp()
    for _ in range(150):
        transport = transport / transport.sum(1, keepdim=True) / 7
        transport = transport / transport.sum(0, keepdim=True) * mass
    if (transport.sum(1) - 1 / 7).abs().max() > 1e-5:
        raise ValueError("head allocation did not meet layer marginals")
    allocation[:, active] = (transport / mass).float()
    return allocation


@torch.no_grad()
def teacher_bases(attention, heads, head_dim, rank=8):
    """Right singular directions for R,W,K,V,a,g in the teacher input coordinates."""
    q, g = attention.q_proj.weight.detach().float().reshape(heads, 2, head_dim, -1).unbind(1)
    q, g = q.flatten(0, 1), g.flatten(0, 1)
    k, v = attention.k_proj.weight.float(), attention.v_proj.weight.float()

    def stack(x, y):
        return torch.cat((x / x.norm().clamp_min(1e-12), y / y.norm().clamp_min(1e-12)))

    bases = {}
    if rank < 1:
        raise ValueError("rank must be positive")
    for route, matrix in zip("rwkvag", (q, stack(q, k), k, v, stack(k, v), g), strict=True):
        if min(matrix.shape) < 7 * rank:
            raise ValueError(f"{route} is too small for seven groups of rank {rank}")
        width = min(min(matrix.shape), 8 * rank)
        bases[route] = torch.svd_lowrank(matrix, q=width, niter=3)[2][:, : 7 * rank].contiguous()
    return bases


def _routes(m):
    if isinstance(m, PrimedTimeMix):
        rows = torch.arange(m.q_proj.out_features, device=m.q_proj.weight.device)
        q, g = rows.reshape(m.heads, 2, m.width).unbind(1)
        return (
            (m.q_proj, q.flatten()),
            (m.decay.down, None),
            (m.k_proj, None),
            (m.v_proj, None),
            (m.erase.down, None),
            (m.q_proj, g.flatten()),
        )
    if isinstance(m, FrozenGDN):
        shell = m.shell
        proj = shell.in_proj_qkv
        r, k, v = torch.arange(proj.out_features, device=proj.weight.device).split(
            (shell.key_dim, shell.key_dim, shell.value_dim)
        )
        return (
            (proj, r),
            (shell.in_proj_a, None),
            (proj, k),
            (proj, v),
            (shell.in_proj_b, None),
            (shell.in_proj_z, None),
        )
    raise TypeError("expected the primed center or a converted FrozenGDN shell")


class _Factor(nn.Module):
    def __init__(self, rows, left, right):
        super().__init__()
        self.register_buffer("rows", rows)
        self.register_buffer("left", left)
        self.register_buffer("right", right)
        self.coeff = nn.Parameter(left.new_zeros(left.size(1), right.size(1)))


class _RowUpdates(nn.ModuleList):
    def forward(self, weight):
        with torch.autocast(weight.device.type, enabled=False):
            result = weight.float()
            for part in self:
                result = result.index_add(0, part.rows, part.left @ part.coeff @ part.right.T)
        return result.to(weight.dtype)


@contextmanager
def fit_routes(mixers, bases, mode):
    """Fit zero-initialized C matrices on frozen mixers; fold on successful exit.

    center uses all seven groups on the center; distributed uses one per layer.
    After folding center, neighbors uses the six remaining positions. As an
    equal-budget control, center_extra fits cross-direction pairs on the center.
    """
    mixers = tuple(mixers)
    if len(mixers) != 7 or not isinstance(mixers[3], PrimedTimeMix):
        raise ValueError("supply a complete seven-mixer window with its GQA at index 3")
    if any(not isinstance(m, FrozenGDN) for i, m in enumerate(mixers) if i != 3):
        raise ValueError("the six neighbors must be converted GDN mixers")
    if any(p.requires_grad for m in mixers for p in m.parameters()):
        raise ValueError("freeze the student before installing the trainable coefficients")
    if mode not in {"center", "distributed", "neighbors", "center_extra"}:
        raise ValueError(f"unknown fitting mode {mode!r}")
    updates = defaultdict(_RowUpdates)
    coeffs = [[] for _ in mixers]
    for i, m in enumerate(mixers):
        if mode in {"center", "center_extra"} and i != 3 or mode == "neighbors" and i == 3:
            continue
        groups = range(7) if mode in {"center", "center_extra"} else (i,)
        for route, (linear, rows) in zip("rwkvag", _routes(m), strict=True):
            if parametrize.is_parametrized(linear, "weight"):
                raise ValueError("fold existing route updates first")
            w = linear.weight.detach().float()
            if rows is None:
                rows = torch.arange(w.size(0), device=w.device)
            basis = bases[route].detach().to(w)
            if (
                basis.ndim != 2
                or basis.size(0) != w.size(1)
                or not basis.size(1)
                or basis.size(1) % 7
            ):
                raise ValueError(f"invalid teacher basis for route {route}")
            if len(rows) < basis.size(1) // 7:
                raise ValueError(f"too few receiving rows for {route}")
            for group in groups:
                if mode == "center_extra" and group == 3:
                    continue
                right = basis[:, group::7]
                left_basis = basis[:, (group + 1) % 7 :: 7] if mode == "center_extra" else right
                left = torch.linalg.qr(w[rows] @ left_basis, mode="reduced")[0]
                factor = _Factor(rows, left, right)
                updates[linear].append(factor)
                coeffs[i].append(factor.coeff)
    installed = []
    fold = False
    try:
        for linear, update in updates.items():
            parametrize.register_parametrization(linear, "weight", update)
            installed.append(linear)
        yield coeffs
        fold = True
    finally:
        for linear in reversed(installed):
            parametrize.remove_parametrizations(linear, "weight", leave_parametrized=fold)


def window_loss(prediction, initial, restored_center, teacher):
    """Historical 2B pilot loss for batches [original rows; prefix-swapped rows]."""
    if prediction.ndim != 3 or len(prediction) < 2 or len(prediction) % 2 or prediction.size(1) < 2:
        raise ValueError("expected paired [2*B,T,D] window exits")
    if any(t.shape != prediction.shape for t in (initial, restored_center, teacher)):
        raise ValueError("all window exits must have the same shape")

    def response(x):
        a, b = x.chunk(2)
        return (a - b)[:, x.size(1) // 2 :]

    p = prediction.float()
    s, c, t = (v.detach().float() for v in (initial, restored_center, teacher))
    scale = (c - s).square().sum().clamp_min(1e-6)
    endpoint = ((p - c).square().sum() + (p - t).square().sum()) / (2 * scale)
    history = response(p - c).square().sum() / response(s - c).square().sum().clamp_min(1e-6)
    return endpoint + 0.25 * history
