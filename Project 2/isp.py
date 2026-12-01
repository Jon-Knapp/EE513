"""A raw-to-display image signal processor for the iPhone 16 Pro Max main camera (EE 513, Project 2).

Every stage is written here, driven by constants measured in Project 1 (and the Project 2 dark
frames). The pipeline runs on a Bayer mosaic in DN and returns display sRGB:

    black level and saturation -> defective pixels -> lens shading (per Bayer channel)
    -> white balance (in the mosaic) -> demosaic (bilinear or Malvar-He-Cutler)
    -> denoise (non-local means) -> color matrix (camera -> XYZ D50 -> linear sRGB D65)
    -> exposure -> tone curve -> sRGB encoding -> unsharp mask

`run_pipeline` takes a `Stages` object so that any stage can be removed or moved for the ablation.
The two demosaicers are the ones written and verified in Homework 5, unchanged.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import rawpy
from scipy.ndimage import correlate, median_filter

# ----------------------------------------------------------------------------------- constants
SAT_DN = 3940.0                       # Project 1 / HW4: green sites pile up from 3950 DN
BLACK_FILE_DN = 528.0                 # BlackLevel tag
LENS_ID = "iPhone 16 Pro Max back camera 6.765mm f/1.78"

# Project 1 (Color and Accuracy, HW4), LED round, chart A: white-balanced camera RGB -> XYZ, fitted
# against ColorChecker24 (After November 2014), whose reference white is D50. Rows X, Y, Z.
M_CAM_TO_XYZ_P1 = np.array([[1.2270, 1.1585, 0.1343],
                            [0.0330, 2.8268, -0.2076],
                            [0.0941, -1.3918, 3.4595]])
WB_GAINS_P1_LED = np.array([1.3655, 1.0, 3.5293])     # ColorChecker patch 22 under the LED

# XYZ (D50) -> linear sRGB (D65), Bradford-adapted (Lindbloom).
XYZ_D50_TO_SRGB = np.array([[3.1338561, -1.6168667, -0.4906146],
                            [-0.9787684, 1.9161415, 0.0334540],
                            [0.0719453, -0.2289914, 1.4052427]])


def camera_to_srgb_matrix(m_cam_to_xyz=M_CAM_TO_XYZ_P1):
    """3x3 matrix from white-balanced camera RGB to linear sRGB. Scaled so that a balanced
    neutral (R = G = B = 1) has luminance Y = 1, which the Project 1 fit leaves arbitrary."""
    m = m_cam_to_xyz / m_cam_to_xyz[1].sum()
    return XYZ_D50_TO_SRGB @ m


# ------------------------------------------------------------------------------------ raw input
OFFSETS = {"RGGB": (0, 0), "GRBG": (0, 1), "GBRG": (1, 0), "BGGR": (1, 1)}


def read_raw(path):
    """Bayer mosaic in DN (float64, file coordinates), CFA string, per-site black tile, metadata."""
    with rawpy.imread(str(path)) as r:
        if r.raw_pattern is None or r.raw_image_visible.ndim != 2:
            raise ValueError(f"{Path(path).name} is not a Bayer mosaic (ProRAW?)")
        mosaic = r.raw_image_visible.astype(np.float64)
        pattern = r.raw_pattern.copy()
        desc = r.color_desc.decode()
        black = np.asarray(r.black_level_per_channel, float)
        wb = np.asarray(r.camera_whitebalance, float)
        flip = r.sizes.flip
    cfa = "".join(desc[pattern[i, j]] for i in range(2) for j in range(2))
    black_tile = np.array([[black[pattern[i, j]] for j in range(2)] for i in range(2)])
    as_shot = np.array([wb[0] / wb[1], 1.0, wb[2] / wb[1]])        # camera's own neutral, as gains
    return {"mosaic": mosaic, "cfa": cfa, "black": black_tile, "as_shot_gains": as_shot, "flip": flip,
            "path": str(path), **exif_summary(path)}


def exif_summary(path):
    """Lens, ISO, exposure time and software from the DNG's own tags (tifffile, as in Project 1)."""
    import tifffile
    with tifffile.TiffFile(str(path)) as t:
        p = t.pages[0]
        exif = p.tags["ExifTag"].value if "ExifTag" in p.tags else {}
        def tag(name):
            return exif.get(name, p.tags[name].value if name in p.tags else None)
        iso = tag("ISOSpeedRatings") or tag("PhotographicSensitivity")
        exp = tag("ExposureTime")
        return {"lens": tag("LensModel"),
                "iso": int(iso[0] if isinstance(iso, (tuple, list)) else iso) if iso else None,
                "exposure_s": (exp[0] / exp[1]) if isinstance(exp, (tuple, list)) else exp,
                "software": tag("Software")}


def orient(img, flip):
    """Rotate an image (sensor orientation) for display, following LibRaw's flip code:
    0 none, 3 180 degrees, 5 90 degrees counter-clockwise, 6 90 degrees clockwise."""
    return {0: img, 3: np.rot90(img, 2), 5: np.rot90(img, 1), 6: np.rot90(img, -1)}[flip]


def to_rggb(x, cfa):
    """Shift a mosaic (or a same-sized mask) so its top-left site is red; trim to even size."""
    dy, dx = OFFSETS[cfa]
    x = x[dy:, dx:]
    h, w = (s // 2 * 2 for s in x.shape[:2])
    return x[:h, :w]


def bayer_masks(shape):
    """Boolean masks of an RGGB mosaic: red, green in a red row, green in a blue row, blue."""
    r = np.zeros(shape, bool); r[0::2, 0::2] = True
    gr = np.zeros(shape, bool); gr[0::2, 1::2] = True
    gb = np.zeros(shape, bool); gb[1::2, 0::2] = True
    b = np.zeros(shape, bool); b[1::2, 1::2] = True
    return r, gr, gb, b


def quarter_res(m_rggb):
    """RGGB mosaic -> quarter-resolution RGB: red site, mean of the two greens, blue site."""
    return np.dstack([m_rggb[0::2, 0::2], 0.5 * (m_rggb[0::2, 1::2] + m_rggb[1::2, 0::2]),
                      m_rggb[1::2, 1::2]])


def mosaic_rggb(rgb):
    """Keep one color per pixel in an RGGB pattern (the re-mosaic of the ground-truth construction)."""
    out = np.empty(rgb.shape[:2], dtype=rgb.dtype)
    out[0::2, 0::2] = rgb[0::2, 0::2, 0]
    out[0::2, 1::2] = rgb[0::2, 1::2, 1]
    out[1::2, 0::2] = rgb[1::2, 0::2, 1]
    out[1::2, 1::2] = rgb[1::2, 1::2, 2]
    return out


# ------------------------------------------------------------------------- stage 1: black level
def black_level(m_dn, black, sat=SAT_DN):
    """Subtract the black level and divide by the span to saturation: 0 = black, 1 = saturation.
    `black` is a scalar or an array the size of the mosaic. Values are not clipped below 0 (noise
    around black stays zero-mean); anything at or above saturation is clipped to 1."""
    return np.minimum((m_dn - black) / (sat - black), 1.0)


def no_black_level(m_dn, black, sat=SAT_DN):
    """The ablation's wrong version: divide by saturation, never subtract the black level."""
    return np.minimum(m_dn / sat, 1.0)


# ------------------------------------------------------------------ stage 2: defective pixels
def find_hot_pixels(dark_mosaics, k=8.0):
    """Hot pixels from a stack of dark frames (file coordinates). A site is hot if its mean over
    the frames exceeds the median of its own color plane by more than k robust s.d. of that plane's
    per-pixel means. Returns the mask and the per-plane threshold in DN."""
    mean = np.mean(dark_mosaics, axis=0)
    hot = np.zeros(mean.shape, bool)
    thr = {}
    for i in range(2):
        for j in range(2):
            p = mean[i::2, j::2]
            med = np.median(p)
            sd = 1.4826 * np.median(np.abs(p - med))
            hot[i::2, j::2] = p > med + k * sd
            thr[(i, j)] = (float(med), float(sd))
    return hot, thr


def find_dead_pixels(flat_mosaic_norm, frac=0.5):
    """Dead / stuck-low sites from a flat white frame (black-subtracted, file coordinates): below
    `frac` times the median of the 5 x 5 same-color neighborhood. Only meaningful where the flat is
    well exposed."""
    dead = np.zeros(flat_mosaic_norm.shape, bool)
    for i in range(2):
        for j in range(2):
            p = flat_mosaic_norm[i::2, j::2]
            ref = median_filter(p, size=5, mode="mirror")
            dead[i::2, j::2] = (p < frac * ref) & (ref > 0.05)
    return dead


def correct_defects(m, mask):
    """Replace flagged sites with the median of their 8 same-color neighbors (2 px away).
    Works on any Bayer pattern because same-color neighbors are always 2 px away."""
    if not mask.any():
        return m.copy()
    out = m.copy()
    pad = np.pad(m, 2, mode="reflect")
    ys, xs = np.nonzero(mask)
    offs = [(-2, -2), (-2, 0), (-2, 2), (0, -2), (0, 2), (2, -2), (2, 0), (2, 2)]
    neigh = np.stack([pad[ys + 2 + dy, xs + 2 + dx] for dy, dx in offs])
    nmask = np.stack([np.pad(mask, 2, mode="reflect")[ys + 2 + dy, xs + 2 + dx] for dy, dx in offs])
    neigh = np.where(nmask, np.nan, neigh)                     # don't borrow from other bad sites
    out[ys, xs] = np.nanmedian(neigh, axis=0)
    return out


# ---------------------------------------------------------------------- stage 3: lens shading
def flat_field_from_white(white_raw, sat=SAT_DN, smooth=0.01, region=0.05):
    """Project 1 (HW4) flat field: the LED white sheet at quarter resolution (file tiles, so R, mean
    G, B of each 2 x 2 tile), Gaussian-smoothed (sigma 1% of the width), each channel divided by
    its own center. Returns an (H/2, W/2, 3) map of relative illumination."""
    m = white_raw["mosaic"]
    sites = {"R": [], "G": [], "B": []}
    for i in range(2):
        for j in range(2):
            c = white_raw["cfa"][2 * i + j]
            sites[c].append((m[i::2, j::2] - white_raw["black"][i, j]) / (sat - white_raw["black"][i, j]))
    q = np.dstack([sites["R"][0], 0.5 * (sites["G"][0] + sites["G"][1]), sites["B"][0]])
    sigma = smooth * q.shape[1]
    q = np.dstack([cv2.GaussianBlur(q[..., k], (0, 0), sigma) for k in range(3)])
    h, w = q.shape[:2]
    s = int(region * min(h, w))
    center = q[(h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2].reshape(-1, 3).mean(axis=0)
    return q / center


def shading_gain_mosaic(flat_q, shape):
    """Per-site gain (1 / relative illumination) for an RGGB mosaic of `shape`, resampling each
    channel of the smooth flat field to that mosaic's channel-plane size."""
    h, w = shape
    planes = [cv2.resize(1.0 / flat_q[..., k], ((w + 1) // 2, (h + 1) // 2), interpolation=cv2.INTER_LINEAR)
              for k in range(3)]
    g = np.empty(shape)
    g[0::2, 0::2] = planes[0][:(h + 1) // 2, :(w + 1) // 2]
    g[0::2, 1::2] = planes[1][:(h + 1) // 2, :w // 2]
    g[1::2, 0::2] = planes[1][:h // 2, :(w + 1) // 2]
    g[1::2, 1::2] = planes[2][:h // 2, :w // 2]
    return g


# ---------------------------------------------------------------------- stage 4: white balance
def white_balance_mosaic(m, gains):
    """Gains applied in the RGGB mosaic, before interpolation, so demosaicing sees balanced data."""
    x = m.copy()
    x[0::2, 0::2] *= gains[0]
    x[0::2, 1::2] *= gains[1]
    x[1::2, 0::2] *= gains[1]
    x[1::2, 1::2] *= gains[2]
    return x


def white_balance_rgb(rgb, gains):
    return rgb * np.asarray(gains)


# ------------------------------------------------------------------------- stage 5: demosaic
# Homework 5, unchanged: bilinear by normalized convolution; MHC = bilinear + zero-sum Laplacian.
K_G = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]]) / 4
K_RB = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 4


def demosaic_bilinear(m):
    r, gr, gb, b = bayer_masks(m.shape)
    out = np.empty(m.shape + (3,))
    for c, (mask, k) in enumerate(((r, K_RB), (gr | gb, K_G), (b, K_RB))):
        num = correlate(np.where(mask, m, 0.0), k, mode="constant", cval=0.0)
        den = correlate(mask.astype(float), k, mode="constant", cval=0.0)
        out[..., c] = num / den
    return out


ALPHA, BETA, GAMMA = 1 / 2, 5 / 8, 3 / 4
LAP_PLUS = np.array([[0, 0, -1, 0, 0], [0, 0, 0, 0, 0], [-1, 0, 4, 0, -1], [0, 0, 0, 0, 0],
                     [0, 0, -1, 0, 0]]) / 4
LAP_G = np.array([[0, 0, 1 / 2, 0, 0], [0, -1, 0, -1, 0], [-1, 0, 5, 0, -1], [0, -1, 0, -1, 0],
                  [0, 0, 1 / 2, 0, 0]]) / 5
CORRECTIONS = {"G at R or B": ALPHA * LAP_PLUS, "row": BETA * LAP_G, "column": BETA * LAP_G.T,
               "R at B / B at R": GAMMA * LAP_PLUS}


def demosaic_mhc(m):
    r, gr, gb, b = bayer_masks(m.shape)
    out = demosaic_bilinear(m)
    c = {name: correlate(m, k, mode="mirror") for name, k in CORRECTIONS.items()}
    out[..., 0] += gr * c["row"] + gb * c["column"] + b * c["R at B / B at R"]
    out[..., 1] += (r | b) * c["G at R or B"]
    out[..., 2] += gb * c["row"] + gr * c["column"] + r * c["R at B / B at R"]
    return out


DEMOSAIC = {"bilinear": demosaic_bilinear, "mhc": demosaic_mhc}


# ---------------------------------------------------------------------------- stage 6: denoise
def noise_sigma(img):
    """Gaussian noise s.d. of an image, mean over channels, by Immerkaer's method (1996): the
    mean absolute response to a Laplacian-difference kernel that cancels planar structure."""
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], float)
    img = img if img.ndim == 3 else img[..., None]
    h, w = img.shape[:2]
    s = [np.abs(correlate(img[..., c].astype(np.float64), k)[1:-1, 1:-1]).sum() for c in range(img.shape[2])]
    return float(np.mean(s) * np.sqrt(np.pi / 2) / (6 * (w - 2) * (h - 2)))


def denoise_nlm(rgb, sigma=None, h_factor=0.8, patch_size=5, patch_distance=6):
    """Non-local means (Buades et al.) on linear, white-balanced camera RGB, all three channels
    sharing one set of patch weights. sigma defaults to a wavelet estimate from the image itself."""
    from skimage.restoration import denoise_nl_means
    x = rgb.astype(np.float32)
    if sigma is None:
        sigma = noise_sigma(x)
    return denoise_nl_means(x, h=h_factor * sigma, sigma=sigma, patch_size=patch_size,
                            patch_distance=patch_distance, fast_mode=True, channel_axis=-1).astype(np.float64)


# ------------------------------------------------------------- stages 7-10: color, tone, encode
def apply_matrix(rgb, m):
    return rgb @ m.T


def tone_curve(x, white=4.0):
    """Extended Reinhard, per channel: linear near black, rolls highlights off, maps `white` to 1."""
    x = np.maximum(x, 0.0)
    return x * (1 + x / white ** 2) / (1 + x)


def srgb_encode(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def unsharp_mask(x, radius=1.0, amount=0.5):
    """x + amount * (x - Gaussian(x)), sigma = radius px, per channel; result clipped to [0, 1]."""
    blur = np.dstack([cv2.GaussianBlur(x[..., k], (0, 0), radius) for k in range(x.shape[2])])
    return np.clip(x + amount * (x - blur), 0, 1)


def auto_exposure(linear_srgb, target=0.18, pct=50.0, max_gain=64.0):
    """Gain that puts the median luminance at `target` (mid-gray) in linear sRGB."""
    y = linear_srgb @ np.array([0.2126, 0.7152, 0.0722])
    return float(min(target / max(np.percentile(y, pct), 1e-6), max_gain))


# ------------------------------------------------------------------------------- the pipeline
@dataclass
class Stages:
    """Which stages run, and where. The default is the correct pipeline."""
    black_level: bool = True
    defects: bool = True
    shading: bool = True
    wb: str = "before_demosaic"        # "before_demosaic" | "after_demosaic" | "none"
    demosaic: str = "mhc"              # "mhc" | "bilinear"
    denoise: str = "linear"            # "linear" (NLM after demosaic) | "raw" (learned, before shading)
                                       # | "display" (NLM after encoding) | "none"
    ccm: str = "before_tone"           # "before_tone" | "after_tone" | "none"
    tone: bool = True
    sharpen: bool = True

    def replace(self, **kw):
        return dataclasses.replace(self, **kw)


@dataclass
class Calib:
    """Everything the pipeline needs that isn't in the mosaic itself."""
    black: object = BLACK_FILE_DN                # scalar or mosaic-sized array (DN)
    sat: float = SAT_DN
    defect_mask: np.ndarray | None = None        # RGGB-aligned, mosaic-sized
    shading_gain: np.ndarray | None = None       # RGGB-aligned, mosaic-sized
    wb_gains: np.ndarray = field(default_factory=lambda: WB_GAINS_P1_LED.copy())
    ccm: np.ndarray = field(default_factory=camera_to_srgb_matrix)
    exposure: float | None = None                # None = auto
    nlm_sigma: float | None = None               # None = estimated from the image
    raw_denoiser: object = None                  # callable: normalized RGGB mosaic -> denoised (Part B)
    sharpen_radius: float = 1.0
    sharpen_amount: float = 0.5


def run_pipeline(m_dn, cal: Calib, st: Stages = Stages(), keep=False, timer=None, keep_slice=None):
    """RGGB mosaic in DN -> display sRGB in [0, 1]. With keep=True also returns a dict of every
    intermediate (for figures), cut to `keep_slice` if given. `timer`, if given, is called as
    timer(stage_name, seconds)."""
    import time
    inter = {}
    t0 = [time.perf_counter()]

    def tick(name, x):
        if timer is not None:
            t = time.perf_counter(); timer(name, t - t0[0]); t0[0] = t
        if keep:
            inter[name] = (x[keep_slice] if keep_slice is not None else x).copy()

    x = m_dn.astype(np.float64)
    if st.defects and cal.defect_mask is not None:
        x = correct_defects(x, cal.defect_mask)
    tick("defects", x)
    x = black_level(x, cal.black, cal.sat) if st.black_level else no_black_level(x, cal.black, cal.sat)
    tick("black_level", x)
    if st.denoise == "raw":
        x = cal.raw_denoiser(x)
        tick("denoise_raw", x)
    if st.shading and cal.shading_gain is not None:
        x = x * cal.shading_gain
    tick("shading", x)
    if st.wb == "before_demosaic":
        x = white_balance_mosaic(x, cal.wb_gains)
    tick("white_balance", x)
    x = DEMOSAIC[st.demosaic](x)
    tick("demosaic", x)
    if st.wb == "after_demosaic":
        x = white_balance_rgb(x, cal.wb_gains)
    if st.denoise == "linear":
        x = denoise_nlm(x, sigma=cal.nlm_sigma)
    tick("denoise", x)
    if st.ccm == "before_tone":
        x = apply_matrix(x, cal.ccm)
    tick("color_matrix", x)
    gain = cal.exposure if cal.exposure is not None else auto_exposure(x)
    x = x * gain
    if st.tone:
        x = tone_curve(x)
    if st.ccm == "after_tone":
        x = apply_matrix(x, cal.ccm)
    x = srgb_encode(x)
    tick("tone_and_encode", x)
    if st.denoise == "display":
        x = np.clip(denoise_nlm(x), 0, 1)
    if st.sharpen:
        x = unsharp_mask(x, cal.sharpen_radius, cal.sharpen_amount)
    tick("sharpen", x)
    return (x, inter) if keep else x


def minimal_raw_path(m_dn, cal: Calib):
    """The detector's 'minimally processed raw' version: black level, shading, white balance,
    demosaic (bilinear), and nothing else; encoded with sRGB's transfer curve only so the detector
    sees a display-range image (no matrix, no tone curve, no denoise, no sharpening)."""
    st = Stages(defects=False, demosaic="bilinear", denoise="none", ccm="none", tone=False, sharpen=False)
    return run_pipeline(m_dn, cal, st)


# ------------------------------------------------------------------------------------ metrics
def psnr(est, ref, peak=1.0):
    mse = float(np.mean((np.asarray(est, float) - np.asarray(ref, float)) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(peak ** 2 / mse)


def tiles(shape, n_rows, n_cols, margin):
    """Slices of an n_rows x n_cols grid over the image, `margin` px excluded at the frame edge."""
    h, w = shape[:2]
    ys = np.linspace(margin, h - margin, n_rows + 1).astype(int)
    xs = np.linspace(margin, w - margin, n_cols + 1).astype(int)
    return [(slice(ys[i], ys[i + 1]), slice(xs[j], xs[j + 1])) for i in range(n_rows) for j in range(n_cols)]


def tiled_psnr(est, ref, n_rows=6, n_cols=8, margin=8, peak=1.0):
    """PSNR per tile (array) and over the whole middle of the frame."""
    per = np.array([psnr(est[s], ref[s], peak) for s in tiles(ref.shape, n_rows, n_cols, margin)])
    mid = (slice(margin, -margin), slice(margin, -margin))
    return per, psnr(est[mid], ref[mid], peak)


def tile_sse(est, ref, valid=None, n_rows=6, n_cols=8, margin=8, min_valid=0.5):
    """Sum of squared errors and pixel count per tile, over valid pixels only (tiles less than
    `min_valid` valid are dropped). Pool them with pooled_psnr."""
    err = ((np.asarray(est, float) - np.asarray(ref, float)) ** 2).sum(axis=-1) if np.ndim(ref) == 3 else \
        (np.asarray(est, float) - np.asarray(ref, float)) ** 2
    nch = ref.shape[2] if np.ndim(ref) == 3 else 1
    valid = np.ones(ref.shape[:2], bool) if valid is None else valid
    sse, n = [], []
    for s in tiles(ref.shape, n_rows, n_cols, margin):
        v = valid[s]
        if v.mean() < min_valid:
            continue
        sse.append(err[s][v].sum()); n.append(v.sum() * nch)
    return np.array(sse), np.array(n)


def pooled_psnr(sse, n, peak=1.0):
    return 10 * np.log10(peak ** 2 / (sse.sum() / n.sum()))


def bootstrap_psnr(sse_list, n, peak=1.0, reps=2000, seed=513):
    """Pooled PSNR of each method and its bootstrap s.d. over tiles; the same resamples for every
    method, so differences between methods are paired. Returns (values, sds, resampled values)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(n), size=(reps, len(n)))
    vals = np.array([pooled_psnr(s, n, peak) for s in sse_list])
    boots = np.array([[10 * np.log10(peak ** 2 / (s[i].sum() / n[i].sum())) for i in idx] for s in sse_list])
    return vals, boots.std(axis=1, ddof=1), boots


def robust_sd(x):
    x = np.asarray(x).ravel()
    return 1.4826 * float(np.median(np.abs(x - np.median(x))))


# ---------------------------------------------------------------------------- burst handling
def phase_shift(a, b, crop=(1500, 2000)):
    """Sub-pixel shift of plane b relative to a (OpenCV phase correlation, Hann window), measured
    on a centered crop whose size needs no DFT padding (Homework 7: the 2016-wide plane pads to
    2025 and reports 0.5 px for an image against itself). Inputs are copied: phaseCorrelate
    multiplies them by the window in place."""
    h, w = a.shape
    ch, cw = crop
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    a_ = np.ascontiguousarray(a[y0:y0 + ch, x0:x0 + cw], dtype=np.float64).copy()
    b_ = np.ascontiguousarray(b[y0:y0 + ch, x0:x0 + cw], dtype=np.float64).copy()
    win = cv2.createHanningWindow((cw, ch), cv2.CV_64F)
    (dx, dy), _ = cv2.phaseCorrelate(a_, b_, win)
    return dx, dy                     # content of b is displaced by (+dx, +dy) relative to a


def align_mosaic(m, dx, dy):
    """Undo a sub-pixel displacement (dx, dy), in color-plane px, of a Bayer mosaic by shifting each
    of its four color planes on its own (cubic spline), so no two colors are ever mixed."""
    from scipy.ndimage import shift
    out = np.empty_like(m, dtype=np.float64)
    for i in range(2):
        for j in range(2):
            out[i::2, j::2] = shift(m[i::2, j::2].astype(np.float64), (-dy, -dx), order=3, mode="nearest")
    return out
