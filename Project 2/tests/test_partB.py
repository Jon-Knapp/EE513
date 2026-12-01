"""Known-answer tests for the Part B pieces: packing, the noise model, the VST, the network shape."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip("torch")
import p2_partB as B  # noqa: E402

RNG = np.random.default_rng(2026)


def test_pack_unpack_round_trip():
    m = RNG.random((40, 60))
    p = B.pack(m)
    assert p.shape == (4, 20, 30)
    assert np.array_equal(B.unpack(p), m)
    assert np.array_equal(p[0], m[0::2, 0::2]) and np.array_equal(p[3], m[1::2, 1::2])


def test_sigma_map_matches_poisson_gaussian():
    K, rn, span = 2.0, 3.5, 3400.0
    x = np.full((4, 8, 8), 0.2)
    expected = np.sqrt(K * 0.2 * span + rn ** 2) / span
    assert np.allclose(B.sigma_map(x, K, rn, span), expected)
    assert np.allclose(B.sigma_map(-x, K, rn, span), rn / span)      # below black: read noise only


def test_anscombe_round_trip_and_unit_variance():
    K, rn, span = 2.0, 3.5, 3400.0
    x = np.linspace(0.01, 0.9, 50)
    assert np.allclose(B.inv_anscombe(B.anscombe(x, K, rn, span), K, rn, span), x)
    e = 0.3 * span / K
    noisy = (RNG.poisson(e, 200000) * K + RNG.normal(0, rn, 200000)) / span
    assert abs(B.anscombe(noisy, K, rn, span).std() - 1) < 0.03


def test_network_is_residual_and_shape_preserving():
    net = B.Denoiser()
    for p in net.body[-1].parameters():
        torch.nn.init.zeros_(p)                     # last layer zero -> predicted noise zero
    x = torch.rand(1, 8, 33, 47)
    y = net(x)
    assert y.shape == (1, 4, 33, 47)
    assert torch.equal(y, x[:, :4])


def test_parameter_count():
    n = sum(p.numel() for p in B.Denoiser().parameters())
    assert n == 8 * 32 * 9 + 32 + 5 * (32 * 32 * 9 + 32) + 32 * 4 * 9 + 4
