"""Known-answer tests for the Project 2 ISP. Run from the Project 2 folder:  pytest -q tests"""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, shift

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import isp  # noqa: E402

RNG = np.random.default_rng(513)


def smooth_rgb(h=64, w=96):
    return np.clip(np.dstack([gaussian_filter(RNG.random((h, w)), 2) for _ in range(3)]), 0, 1)


@pytest.mark.parametrize("method", ["bilinear", "mhc"])
def test_constant_image_exact(method):
    m = np.full((40, 60), 0.3)
    out = isp.DEMOSAIC[method](m)
    assert np.abs(out - 0.3).max() < 1e-12


@pytest.mark.parametrize("method", ["bilinear", "mhc"])
def test_measured_sites_unchanged(method):
    rgb = smooth_rgb()
    m = isp.mosaic_rggb(rgb)
    out = isp.DEMOSAIC[method](m)
    r, gr, gb, b = isp.bayer_masks(m.shape)
    for mask, c in ((r, 0), (gr, 1), (gb, 1), (b, 2)):
        assert np.array_equal(out[..., c][mask], m[mask])


def test_mosaic_round_trip():
    rgb = smooth_rgb()
    m = isp.mosaic_rggb(rgb)
    assert np.array_equal(m[0::2, 0::2], rgb[0::2, 0::2, 0])
    assert np.array_equal(m[1::2, 1::2], rgb[1::2, 1::2, 2])
    q = isp.quarter_res(m)
    assert q.shape == (32, 48, 3)
    assert np.allclose(q[..., 1], 0.5 * (m[0::2, 1::2] + m[1::2, 0::2]))


def test_bilinear_commutes_with_white_balance():
    """Bilinear interpolates each channel from its own sites, so the WB order cannot matter."""
    m = isp.mosaic_rggb(smooth_rgb())
    g = np.array([2.1, 1.0, 2.7])
    before = isp.demosaic_bilinear(isp.white_balance_mosaic(m, g))
    after = isp.demosaic_bilinear(m) * g
    assert np.abs(before - after).max() < 1e-12


def test_mhc_matches_colour_demosaicing_interior():
    cd = pytest.importorskip("colour_demosaicing")
    m = isp.mosaic_rggb(smooth_rgb())
    mine = isp.demosaic_mhc(m)
    theirs = cd.demosaicing_CFA_Bayer_Malvar2004(m, "RGGB")
    assert np.abs(mine - theirs)[4:-4, 4:-4].max() < 1e-12


def test_to_rggb_puts_red_top_left():
    tile = np.array([["B", "G"], ["G", "R"]])
    full = np.tile(tile, (4, 4))
    assert "".join(isp.to_rggb(full, "BGGR")[:2, :2].ravel()) == "RGGB"


def test_black_level_endpoints():
    assert isp.black_level(np.array([528.0]), 528.0)[0] == 0.0
    assert isp.black_level(np.array([isp.SAT_DN]), 528.0)[0] == 1.0
    assert isp.black_level(np.array([4095.0]), 528.0)[0] == 1.0          # clipped at saturation
    assert isp.black_level(np.array([520.0]), 528.0)[0] < 0              # noise below black kept


def test_defect_correction_fixes_spike_only():
    m = np.full((20, 20), 100.0)
    m[10, 10] = 4000.0
    mask = np.zeros_like(m, bool); mask[10, 10] = True
    out = isp.correct_defects(m, mask)
    assert out[10, 10] == 100.0
    assert np.array_equal(np.delete(out.ravel(), 210), np.delete(m.ravel(), 210))


def test_hot_pixel_finder():
    darks = RNG.normal(528, 2, (8, 40, 40))
    darks[:, 7, 9] += 60
    hot, _ = isp.find_hot_pixels(darks)
    assert hot[7, 9] and hot.sum() == 1


@pytest.mark.parametrize("shape", [(40, 60), (41, 61)])
def test_uniform_flat_gives_unit_gain(shape):
    flat = np.ones((50, 70, 3))
    g = isp.shading_gain_mosaic(flat, shape)
    assert g.shape == shape and np.allclose(g, 1.0)


def test_shading_gain_is_per_channel():
    flat = np.ones((50, 70, 3)) * np.array([0.5, 1.0, 0.25])
    g = isp.shading_gain_mosaic(flat, (40, 60))
    assert np.allclose(g[0::2, 0::2], 2.0) and np.allclose(g[1::2, 1::2], 4.0) and np.allclose(g[0::2, 1::2], 1.0)


def test_tone_curve_and_encoding():
    x = np.linspace(0, 4, 200)
    t = isp.tone_curve(x)
    assert np.all(np.diff(t) > 0) and abs(t[-1] - 1) < 1e-12 and t[0] == 0
    assert isp.srgb_encode(np.array([0.0]))[0] == 0 and abs(isp.srgb_encode(np.array([1.0]))[0] - 1) < 1e-12


def test_ccm_scaled_to_unit_luminance():
    m = isp.camera_to_srgb_matrix()
    y = np.array([0.2126, 0.7152, 0.0722]) @ (m @ np.ones(3))
    assert abs(y - 1) < 0.02        # a balanced neutral comes out near Y = 1 in linear sRGB


def test_pipeline_uniform_in_uniform_out():
    """A uniform gray mosaic must leave the pipeline uniform: no stage may invent structure."""
    m = np.full((64, 96), 1500.0)
    cal = isp.Calib(black=528.0, wb_gains=np.ones(3), exposure=0.5, nlm_sigma=0.01)
    out = isp.run_pipeline(m, cal)
    assert out.std(axis=(0, 1)).max() < 1e-6


def test_pipeline_idempotent_stages():
    """Tone curve off, matrix off, everything linear: the pipeline must be deterministic, and
    running it twice gives bit-identical output."""
    m = 528 + 3000 * isp.mosaic_rggb(smooth_rgb())
    cal = isp.Calib(black=528.0, exposure=1.0, nlm_sigma=0.01)
    a, b = isp.run_pipeline(m, cal), isp.run_pipeline(m, cal)
    assert np.array_equal(a, b)


def test_phase_shift_and_alignment():
    a = gaussian_filter(RNG.random((1600, 2100)), 3)
    b = shift(a, (0.3, -0.2), order=3, mode="nearest")
    dx, dy = isp.phase_shift(a, b)
    assert abs(dx + 0.2) < 0.1 and abs(dy - 0.3) < 0.1


def test_noise_sigma_estimate():
    x = 0.4 + RNG.normal(0, 0.02, (300, 400, 3))
    assert abs(isp.noise_sigma(x) / 0.02 - 1) < 0.05


def test_pooled_psnr_known_value():
    ref = np.zeros((64, 96, 3)); est = ref + 0.01
    sse, n = isp.tile_sse(est, ref, None, 2, 2, 0)
    assert abs(isp.pooled_psnr(sse, n) - 40.0) < 1e-9
