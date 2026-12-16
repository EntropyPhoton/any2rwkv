"""CPU regression tests for folding, head conservation, and the center/neighbor controls."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from any2rwkv.qwen2rwkv.qwen3_5.align.seven_tmix import (
    fit_routes,
    head_allocation,
    head_packets,
    projected_head_deltas,
    teacher_bases,
    window_loss,
)
from any2rwkv.qwen2rwkv.qwen3_5.gqa_priming import FrozenGDN, PrimedTimeMix


class Shell(nn.Module):
    # Tiny projection fixture with the same packed Q/K/V boundary as the GDN shell.
    _source_activations = _wkv_inputs = _source_boundary = nn.Module.forward

    def __init__(self):
        super().__init__()
        self.key_dim = self.value_dim = 8
        self.in_proj_qkv = nn.Linear(16, 24, bias=False)
        self.in_proj_a = nn.Linear(16, 2, bias=False)
        self.in_proj_b = nn.Linear(16, 2, bias=False)
        self.in_proj_z = nn.Linear(16, 8, bias=False)


@pytest.fixture
def window():
    torch.manual_seed(4)
    src = nn.Module()
    for key, size in (("q_proj", 32), ("k_proj", 8), ("v_proj", 8), ("o_proj", 16)):
        setattr(src, key, nn.Linear(16, size, bias=False))
    src.q_norm, src.k_norm = nn.RMSNorm(8), nn.RMSNorm(8)
    cfg = SimpleNamespace(
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        hidden_size=16,
        attention_dropout=0.0,
        rope_parameters={"rope_theta": 10000.0},
    )
    center = PrimedTimeMix(src, cfg, rank=2, backend="reference")
    mixers = nn.ModuleList([center if i == 3 else FrozenGDN(Shell()) for i in range(7)])
    return mixers.requires_grad_(False), teacher_bases(src, 2, 8, rank=1)


@pytest.mark.parametrize(
    "mode,count", [("center", 42), ("distributed", 42), ("neighbors", 36), ("center_extra", 36)]
)
def test_route_scope_and_fold(window, mode, count):
    mixers, bases = window
    initial = deepcopy(mixers.state_dict())
    # Keep each recorded Linear reference even while its weight is parametrized.
    layers = {n: m for n, m in mixers.named_modules() if isinstance(m, nn.Linear)}
    with fit_routes(mixers, bases, mode) as slots:
        coeffs = [p for slot in slots for p in slot]
        assert len(coeffs) == count and all(p.shape == (1, 1) for p in coeffs)
        assert {id(p) for p in coeffs} == {id(p) for p in mixers.parameters() if p.requires_grad}
        for n, m in layers.items():
            torch.testing.assert_close(m.weight, initial[n + ".weight"], atol=0, rtol=0)
        loss = sum(m.weight.square().sum() for m in layers.values())
        grads = torch.autograd.grad(loss, coeffs)
        assert all(g.isfinite().all() for g in grads)
        with torch.no_grad():
            for p in coeffs:
                p.fill_(0.3)
        expected = {n: m.weight.detach().clone() for n, m in layers.items()}
    after = mixers.state_dict()
    assert after.keys() == initial.keys()
    assert not any(p.requires_grad for p in mixers.parameters())
    for n, m in layers.items():
        assert torch.equal(m.weight, expected[n])
    changed = {k for k in initial if not torch.equal(initial[k], after[k])}
    assert changed
    for k in changed:
        assert "o_proj" not in k and "heads." not in k
        assert mode != "neighbors" or not k.startswith("3.")
        assert mode not in ("center", "center_extra") or k.startswith("3.")
    with pytest.raises(RuntimeError, match="abort"):
        with fit_routes(mixers, bases, mode) as slots:
            with torch.no_grad():
                next(p for slot in slots for p in slot).fill_(1.0)
            raise RuntimeError("abort")
    assert all(torch.equal(v, mixers.state_dict()[k]) for k, v in after.items())


def test_packets_and_marginals():
    torch.manual_seed(12)
    x = torch.randn(2, 4, 16)
    delta = 0.1 * torch.randn(8, *x.shape)
    y = x + delta.sum(0) + 1e-6

    def suffix(h):
        return h + torch.sin(h)

    packets = head_packets(x, y, delta, suffix)
    torch.testing.assert_close(packets.sum(0), suffix(y) - suffix(x))
    energy = packets.flatten(1).square().sum(1)
    energy[0] = 0
    shares = head_allocation(torch.rand(7, 8), energy)
    torch.testing.assert_close(shares.sum(0), torch.ones(8))
    torch.testing.assert_close(shares @ (energy / energy.sum()), torch.full((7,), 1 / 7))


def test_window_objective():
    initial = torch.randn(6, 8, 4)
    target = initial.roll(1, 0)
    p = initial.clone().requires_grad_()
    loss = window_loss(p, initial, target, target)
    torch.testing.assert_close(loss, torch.tensor(1.25))
    assert torch.autograd.grad(loss, p)[0].isfinite().all()
    assert window_loss(target, initial, target, target).item() == 0


def test_heads_keep_their_own_output_projection():
    torch.manual_seed(93)
    s, t = torch.randn(2, 3, 8), torch.randn(2, 3, 8)
    so, to = torch.randn(5, 8), torch.randn(5, 8)
    parts = projected_head_deltas(s, so, t, to, heads=4)
    assert parts.shape == (4, 2, 3, 5)
    torch.testing.assert_close(parts.sum(0), t @ to.T - s @ so.T)
    torch.testing.assert_close(parts[2], t[..., 4:6] @ to[:, 4:6].T - s[..., 4:6] @ so[:, 4:6].T)
