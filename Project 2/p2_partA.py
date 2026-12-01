"""Project 2, Part A: ground truth from the bursts, demosaicing scores, and the stage ablation.

    python p2_partA.py            (from the Project 2 folder; ~10 min on a laptop CPU)

Reads   Project 2 Captures/Bursts/ISO */*.DNG, Project 2 Captures/Dark Frames/*.DNG,
        ../Project 1/Homework 4 Image Captures/LED/white.DNG (the Project 1 flat field)
Writes  cache/ (averaged bursts, defect map), figures/p2_*.png, and the Part A sections of
        project2_checks.json.
"""

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import isp

HERE = Path(__file__).resolve().parent
CAP = HERE / "Project 2 Captures"
P1 = HERE.parent / "Project 1"
CACHE = HERE / "cache"
FIG = HERE / "figures"
CHECKS = HERE / "project2_checks.json"
ISOS = (50, 200, 2500)
FLIP = 6                    # LibRaw flip of every burst frame (portrait); set from the files in main()
TILE_GRID = (6, 8)          # tiles for the crop-to-crop spread, quarter-resolution frame
MARGIN = 8                  # px excluded at the frame edge (border rule of the demosaicers)


def log(*a):
    print(*a, flush=True)


def update_checks(**sections):
    d = json.loads(CHECKS.read_text()) if CHECKS.exists() else {}
    d.update(sections)
    CHECKS.write_text(json.dumps(d, indent=2))


def pm(a):
    """[mean, s.d.] of an array, as plain floats."""
    a = np.asarray(a, float)
    return [float(a.mean()), float(a.std(ddof=1))]


# --------------------------------------------------------------------------- 1. captures in
def burst_files(iso):
    return sorted((CAP / "Bursts" / f"ISO {iso}").glob("*.DNG"))


def dark_files_by_iso():
    out = {}
    for f in sorted((CAP / "Dark Frames").glob("*.DNG")):
        out.setdefault(isp.exif_summary(f)["iso"], []).append(f)
    return out


def calibration_from_darks():
    """Per-site black level and hot pixels for each ISO, from the dark frames at that ISO and
    exposure; dead pixels from the Project 1 LED white sheet. Cached."""
    path = CACHE / "darks.npz"
    if path.exists():
        z = np.load(path, allow_pickle=True)
        return z["info"].item(), {int(k[4:]): z[k] for k in z.files if k.startswith("hot_")}, z["dead"]
    darks = dark_files_by_iso()
    info, hot = {}, {}
    for iso, files in sorted(darks.items()):
        stack = np.stack([isp.read_raw(f)["mosaic"] for f in files])
        cfa = isp.read_raw(files[0])["cfa"]
        black = {cfa[2 * i + j] + str(i * 2 + j): float(stack[:, i::2, j::2].mean()) for i in range(2) for j in range(2)}
        h, thr = isp.find_hot_pixels(stack)
        diff = stack[0] - stack[1]
        info[iso] = {"files": [f.name for f in files], "n_frames": len(files),
                     "exposure_s": isp.exif_summary(files[0])["exposure_s"],
                     "black_dn_per_site": black, "black_dn_mean": float(stack.mean()),
                     "read_noise_dn": float(np.std(diff) / np.sqrt(2)),     # plain s.d.: a MAD of integer differences is quantized
                     "hot_pixels": int(h.sum()), "hot_threshold_k_sigma": 8.0}
        hot[iso] = h
        log(f"  darks ISO {iso}: {len(files)} frames, black {stack.mean():.2f} DN, "
            f"temporal noise {info[iso]['read_noise_dn']:.2f} DN, hot pixels {h.sum()}")
    white = isp.read_raw(P1 / "Homework 4 Image Captures" / "LED" / "white.DNG")
    wnorm = isp.black_level(white["mosaic"], isp.BLACK_FILE_DN)
    dead = isp.find_dead_pixels(wnorm)
    log(f"  dead / stuck-low pixels in the Project 1 LED white sheet: {dead.sum()}")
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(path, info=np.array(info, dtype=object), dead=dead,
                        **{f"hot_{iso}": h for iso, h in hot.items()})
    return info, hot, dead


def average_burst(iso):
    """Mean of every frame of one burst, in DN, file coordinates, each frame aligned to frame 1.
    The shift is measured on one green plane by phase correlation and undone on each of the four
    color planes separately (isp.align_mosaic), so colors are never mixed. Cached."""
    path = CACHE / f"burst_ISO{iso}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=True)
        return z["mean"].astype(np.float64), z["meta"].item()
    files = burst_files(iso)
    first = isp.read_raw(files[0])
    gy, gx = [(i, j) for i in range(2) for j in range(2) if first["cfa"][2 * i + j] == "G"][0]
    g0 = first["mosaic"][gy::2, gx::2]
    acc = np.zeros_like(first["mosaic"])
    shifts, lens, isos, exps = [], set(), set(), set()
    frame1 = first["mosaic"].copy()
    frame2 = None
    for k, f in enumerate(files):
        r = first if k == 0 else isp.read_raw(f)
        lens.add(r["lens"]); isos.add(r["iso"]); exps.add(r["exposure_s"])
        if k == 1:
            frame2 = r["mosaic"].copy()
        dx, dy = isp.phase_shift(g0, r["mosaic"][gy::2, gx::2])
        shifts.append((2 * dx, 2 * dy))                         # green-plane px -> full-res px
        acc += r["mosaic"] if k == 0 else isp.align_mosaic(r["mosaic"], dx, dy)
    assert lens == {isp.LENS_ID}, f"ISO {iso}: lens_id check failed: {lens}"
    assert len(isos) == 1 and len(exps) == 1, f"ISO {iso}: settings changed within the burst"
    mean = acc / len(files)
    sh = np.array(shifts)
    meta = {"files": [f.name for f in files], "n_frames": len(files), "iso": isos.pop(), "exposure_s": exps.pop(),
            "lens": isp.LENS_ID, "cfa": first["cfa"], "software": first["software"],
            "as_shot_gains": first["as_shot_gains"].tolist(),
            "shift_full_res_px": sh.tolist(), "max_shift_px": float(np.hypot(*sh.T).max()),
            "median_shift_px": float(np.median(np.hypot(*sh.T)[1:]))}
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(path, mean=mean.astype(np.float32), frame1=frame1.astype(np.uint16),
                        frame2=frame2.astype(np.uint16), meta=np.array(meta, dtype=object))
    log(f"  ISO {iso}: {len(files)} frames averaged; shift vs frame 1 median {meta['median_shift_px']:.3f} px, "
        f"largest {meta['max_shift_px']:.3f} px (full-resolution px)")
    return mean, meta


def burst_frame(iso, which=1):
    z = np.load(CACHE / f"burst_ISO{iso}.npz", allow_pickle=True)
    return z[f"frame{which}"].astype(np.float64)


# --------------------------------------------------------------------- 2. residual noise
def residual_noise(iso, meta, black):
    """Single-frame noise from the difference of frames 1 and 2 (green sites, robust s.d. / sqrt 2,
    pixels near saturation excluded), and what is left in the N-frame mean: sigma / sqrt(N)."""
    f1, f2 = burst_frame(iso, 1), burst_frame(iso, 2)
    cfa = meta["cfa"]
    gy, gx = [(i, j) for i in range(2) for j in range(2) if cfa[2 * i + j] == "G"][0]
    a, b = f1[gy::2, gx::2], f2[gy::2, gx::2]
    ok = (a < isp.SAT_DN - 50) & (b < isp.SAT_DN - 50)
    d = (a - b)[ok]
    sigma = isp.robust_sd(d) / np.sqrt(2)
    # spread of the estimate: the same statistic over 16 independent blocks of the frame
    hh, ww = a.shape
    blocks = [isp.robust_sd((a - b)[i * hh // 4:(i + 1) * hh // 4, j * ww // 4:(j + 1) * ww // 4]
                            [ok[i * hh // 4:(i + 1) * hh // 4, j * ww // 4:(j + 1) * ww // 4]]) / np.sqrt(2)
              for i in range(4) for j in range(4)]
    n = meta["n_frames"]
    span = isp.SAT_DN - black
    return {"single_frame_sigma_dn": [sigma, float(np.std(blocks, ddof=1))],
            "reference_residual_sigma_dn": [sigma / np.sqrt(n), float(np.std(blocks, ddof=1)) / np.sqrt(n)],
            "reference_residual_fraction_of_full_scale": sigma / np.sqrt(n) / span,
            "reduction_db": 10 * np.log10(n), "mean_signal_dn": float(np.mean(a[ok]) - black)}


# ------------------------------------------------------------------- 3. calibrated pieces
def rggb_black(black_info, cfa, shape):
    """Mosaic-sized black level from the per-site dark-frame means, in RGGB coordinates."""
    vals = list(black_info.values())                       # site order (0,0), (0,1), (1,0), (1,1)
    tile = np.array([[vals[0], vals[1]], [vals[2], vals[3]]])
    full = np.tile(tile, (shape[0] // 2 + 2, shape[1] // 2 + 2))
    return isp.to_rggb(full, cfa)[:shape[0], :shape[1]]


def linear_truth(avg_dn, cfa, black_full, defects, flat_q=None):
    """Averaged burst -> defects corrected -> RGGB -> black level -> (shading) -> quarter-resolution
    RGB (R site, mean G, B site). Linear camera RGB, 1 = saturation, nothing interpolated."""
    m = isp.correct_defects(avg_dn, defects)
    m = isp.to_rggb(m, cfa)
    m = isp.black_level(m, black_full)
    if flat_q is not None:
        m = m * isp.shading_gain_mosaic(flat_q, m.shape)
    q = isp.quarter_res(m)
    return q[: q.shape[0] // 2 * 2, : q.shape[1] // 2 * 2]       # even, so it can be re-mosaicked


def valid_mask(truth_noshade, level=0.95, grow=3):
    """Pixels whose reference is not near saturation (any channel), grown by `grow` px: a clipped
    value is not a measurement, and an interpolator reaches 2 px."""
    from scipy.ndimage import binary_dilation
    return ~binary_dilation(truth_noshade.max(axis=2) >= level, iterations=grow)


# --------------------------------------------------------------------- 4. demosaic scores
def score_demosaic(truth_lin, gains, valid):
    """Re-mosaic the quarter-resolution truth, demosaic it with each method and each white-balance
    order, score in linear camera RGB (peak 1 = saturation). PSNR is pooled over the tiles' squared
    error; the uncertainty is a bootstrap over tiles, paired between methods."""
    mos = isp.mosaic_rggb(truth_lin)
    keys, sse, est, ssim_tiles = [], [], {}, {}
    for method in ("bilinear", "mhc"):
        f = isp.DEMOSAIC[method]
        before = f(isp.white_balance_mosaic(mos, gains)) / gains      # WB before demosaic, undone to score
        after = f(mos)                                                 # unbalanced demosaic
        for order, e in (("wb_before", before), ("wb_after", after)):
            s, n = isp.tile_sse(e, truth_lin, valid, *TILE_GRID, MARGIN)
            keys.append(f"{method}_{order}"); sse.append(s); est[f"{method}_{order}"] = e
            ssim_tiles[f"{method}_{order}"] = tile_ssim(e, truth_lin, valid)
    vals, sds, boots = isp.bootstrap_psnr(sse, n)
    out = {k: {"psnr": [float(v), float(d)], "boot": b, "est": est[k], "ssim": pm(ssim_tiles[k])}
           for k, v, d, b in zip(keys, vals, sds, boots)}
    tile_psnr = {k: 10 * np.log10(n / s) for k, s in zip(keys, sse)}
    d = tile_psnr["mhc_wb_before"] - tile_psnr["bilinear_wb_before"]
    out["frac_tiles_mhc_better"] = float(np.mean(d > 0))
    out["n_tiles"] = int(len(n))
    return out


def tile_ssim(est, ref, valid):
    """SSIM (Wang et al. 2004; skimage, 7 x 7 window, data range 1) in linear camera RGB, averaged
    over the valid pixels of each tile: one value per tile."""
    from skimage.metrics import structural_similarity
    _, smap = structural_similarity(np.clip(est, 0, 1), np.clip(ref, 0, 1), data_range=1.0, channel_axis=-1, full=True)
    smap = smap.mean(axis=2)
    vals = []
    for sl in isp.tiles(ref.shape, *TILE_GRID, MARGIN):
        v = valid[sl]
        if v.mean() >= 0.5:
            vals.append(smap[sl][v].mean())
    return np.array(vals)


def paired(out, a, b):
    """a − b (pooled dB) and its paired bootstrap s.d."""
    d = out[a]["boot"] - out[b]["boot"]
    return [out[a]["psnr"][0] - out[b]["psnr"][0], float(d.std(ddof=1))]


# ------------------------------------------------------------------------- 5. ablation
ABLATION = [
    ("Full pipeline (MHC, correct order)", {}),
    ("Black level not subtracted", {"black_level": False}),
    ("Lens shading not corrected", {"shading": False}),
    ("White balance after demosaicing", {"wb": "after_demosaic"}),
    ("Bilinear instead of MHC", {"demosaic": "bilinear"}),
    ("No denoising", {"denoise": "none"}),
    ("Denoising after tone curve and encoding", {"denoise": "display"}),
    ("Color matrix after the tone curve", {"ccm": "after_tone"}),
    ("No color matrix", {"ccm": "none"}),
    ("No sharpening", {"sharpen": False}),
    ("Defective pixels not corrected", {"defects": False}),
]


def display_truth(truth_lin, cal):
    """The reference through the rest of the correct pipeline: WB, matrix, exposure, tone, sRGB.
    No demosaicing (nothing is missing), no denoising (it is the clean average), no sharpening."""
    x = isp.white_balance_rgb(truth_lin, cal.wb_gains)
    x = isp.apply_matrix(x, cal.ccm) * cal.exposure
    return isp.srgb_encode(isp.tone_curve(x))


def ablation_input(frame_dn, cfa, defects, correct):
    """One raw frame -> (defects corrected or not) -> quarter-resolution DN -> re-mosaicked. The
    test input has the real single-frame noise and black level, on the grid the truth lives on."""
    m = isp.correct_defects(frame_dn, defects) if correct else frame_dn
    q = isp.quarter_res(isp.to_rggb(m, cfa))
    return isp.mosaic_rggb(q[: q.shape[0] // 2 * 2, : q.shape[1] // 2 * 2])


def run_ablation(iso, frame_dn, truth_lin, valid, cfa, black_full, defects, flat_q, gains, keep_sl=None):
    qb = isp.quarter_res(black_full)
    qblack = isp.mosaic_rggb(qb[: qb.shape[0] // 2 * 2, : qb.shape[1] // 2 * 2])
    shape = qblack.shape
    cal = isp.Calib(black=qblack, shading_gain=isp.shading_gain_mosaic(flat_q, shape), wb_gains=gains)
    lin_ref = isp.apply_matrix(isp.white_balance_rgb(truth_lin, gains), cal.ccm)
    cal.exposure = isp.auto_exposure(lin_ref)
    ref = display_truth(truth_lin, cal)
    inputs = {c: ablation_input(frame_dn, cfa, defects, c) for c in (True, False)}
    names, sse, outs = [], [], {}
    for name, change in ABLATION:
        st = isp.Stages().replace(**change)
        t = time.perf_counter()
        out = isp.run_pipeline(inputs[st.defects], cal, st)
        s, n = isp.tile_sse(out, ref, valid, *TILE_GRID, MARGIN)
        names.append(name); sse.append(s)
        if keep_sl is not None:
            outs[name] = out[keep_sl].copy()
        del out
        log(f"    ISO {iso}  {name:42s} {isp.pooled_psnr(s, n):6.2f} dB  {time.perf_counter() - t:.1f} s")
    vals, sds, boots = isp.bootstrap_psnr(sse, n)
    rows = []
    for k, (name, change) in enumerate(ABLATION):
        d = boots[k] - boots[0]
        rows.append({"change": name, "stages": change, "psnr_db": [float(vals[k]), float(sds[k])],
                     "delta_db": [float(vals[k] - vals[0]), float(d.std(ddof=1))]})
    return rows, (ref[keep_sl] if keep_sl is not None else None), outs, cal, int(len(n))


# --------------------------------------------------------------------------- 6. figures
def disp_lin(x, gains, gain):
    """Display transform for linear camera RGB intermediates (figures only)."""
    return isp.srgb_encode(isp.tone_curve(isp.apply_matrix(isp.white_balance_rgb(x, gains), isp.camera_to_srgb_matrix()) * gain))


def fig_demosaic(truth_lin, scores, gains, gain, iso):
    bil, mhc = scores["bilinear_wb_before"]["est"], scores["mhc_wb_before"]["est"]
    eb, em = np.abs(bil - truth_lin).sum(2), np.abs(mhc - truth_lin).sum(2)
    B, H = 16, 20
    def bm(x):
        h, w = x.shape[0] // B * B, x.shape[1] // B * B
        return x[:h, :w].reshape(h // B, B, w // B, B).mean(axis=(1, 3))
    Eb, Em = bm(eb), bm(em)
    inner = np.zeros_like(Eb, bool); inner[3:-3, 3:-3] = True
    sat = truth_lin.max(axis=2) - truth_lin.min(axis=2)
    S = bm(sat / np.maximum(truth_lin.max(axis=2), 1e-3))
    picks = []
    for score in (np.where(inner, Eb - Em, -np.inf), np.where(inner & (S > np.percentile(S[inner], 80)), Em - Eb, -np.inf)):
        by, bx = np.unravel_index(np.argmax(score), score.shape)
        picks.append((by * B + B // 2, bx * B + B // 2))
    fig, axes = plt.subplots(2, 5, figsize=(13, 5.6))
    vmax = max(eb[max(0, y - H):y + H, max(0, x - H):x + H].max() for y, x in picks)
    for row, (cy, cx) in enumerate(picks):
        sl = (slice(cy - H, cy + H), slice(cx - H, cx + H))
        for ax, img, t in zip(axes[row, :3], (truth_lin, bil, mhc), ("reference (burst average)", "bilinear", "Malvar–He–Cutler")):
            ax.imshow(isp.orient(disp_lin(img[sl], gains, gain), FLIP), interpolation="nearest"); ax.set_title(t, fontsize=9)
        for ax, e, t in zip(axes[row, 3:], (eb[sl], em[sl]), ("|bilinear − ref|", "|MHC − ref|")):
            im = ax.imshow(isp.orient(e, FLIP), cmap="magma", vmin=0, vmax=vmax, interpolation="nearest")
            ax.set_title(f"{t}  (sum {e.sum():.2f})", fontsize=9)
        axes[row, 0].set_ylabel(["MHC helps most", "MHC hurts most\n(saturated color)"][row] + f"\nrow {cy}, col {cx}", fontsize=9)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=axes[:, 3:], shrink=0.7, label="|error| summed over R, G, B")
    fig.suptitle(f"ISO {iso} averaged-burst reference, {2 * H} × {2 * H} quarter-resolution px, nearest-neighbor magnification", fontsize=10)
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "p2_demosaic_crops.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    return picks


ABL_H = 90


def fig_ablation_crops(ref, outs, iso):
    names = ["Full pipeline (MHC, correct order)", "Black level not subtracted", "White balance after demosaicing",
             "No denoising", "Color matrix after the tone curve", "No sharpening"]
    sl = (slice(None), slice(None))
    fig, axes = plt.subplots(1, len(names) + 1, figsize=(2.1 * (len(names) + 1), 2.6))
    axes[0].imshow(isp.orient(ref[sl], FLIP)); axes[0].set_title("reference", fontsize=8)
    for ax, n in zip(axes[1:], names):
        ax.imshow(isp.orient(outs[n][sl], FLIP)); ax.set_title(n.replace(" (MHC, correct order)", "").replace("after the", "after\nthe")
                                             .replace("after demosaicing", "after\ndemosaicing").replace("not subtracted", "not\nsubtracted"), fontsize=8)
    for ax in axes:
        ax.axis("off")
    fig.savefig(FIG / "p2_ablation_crops.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def fig_pipeline_stages(iso, cfa, black_full, defects, flat_q, gains, crop_center):
    """Fig. 1: one crop of a full-resolution frame after each stage, and the per-stage timing."""
    frame = burst_frame(iso, 1)
    m = isp.to_rggb(frame, cfa)
    cal = isp.Calib(black=black_full, defect_mask=isp.to_rggb(defects, cfa),
                    shading_gain=isp.shading_gain_mosaic(flat_q, m.shape), wb_gains=gains)
    cy, cx = crop_center
    H = 160
    sl = (slice(2 * cy - H, 2 * cy + H), slice(2 * cx - H, 2 * cx + H))
    times = {}
    t0 = time.perf_counter()
    out, inter = isp.run_pipeline(m, cal, keep=True, keep_slice=sl, timer=lambda n, s: times.__setitem__(n, s))
    total = time.perf_counter() - t0
    gain = cal.exposure or isp.auto_exposure(isp.apply_matrix(inter["denoise"], cal.ccm))
    def show_mosaic(x, wb):
        rgb = np.zeros(x.shape + (3,))
        r, gr, gb, b = isp.bayer_masks(x.shape)
        g = np.ones(3) if wb else gains
        for c, mk in ((0, r), (1, gr | gb), (2, b)):
            rgb[..., c][mk] = x[mk] * g[c]
        return isp.srgb_encode(isp.tone_curve(rgb * gain))
    off = sl[0].start % 2, sl[1].start % 2
    assert off == (0, 0)
    panels = [("raw mosaic (DN / 4095)", np.repeat((m[sl] / 4095.0)[..., None], 3, 2)),
              ("black level, defects", show_mosaic(inter["black_level"], False)),
              ("lens shading", show_mosaic(inter["shading"], False)),
              ("white balance (mosaic)", show_mosaic(inter["white_balance"], True)),
              ("demosaic (MHC)", isp.srgb_encode(isp.tone_curve(inter["demosaic"] * gain))),
              ("non-local means", isp.srgb_encode(isp.tone_curve(inter["denoise"] * gain))),
              ("color matrix", isp.srgb_encode(isp.tone_curve(inter["color_matrix"] * gain))),
              ("tone curve + sRGB", inter["tone_and_encode"]),
              ("unsharp mask", inter["sharpen"])]
    fig, axes = plt.subplots(1, len(panels), figsize=(2.0 * len(panels), 2.4))
    for ax, (t, img) in zip(axes, panels):
        ax.imshow(isp.orient(np.clip(img, 0, 1), FLIP), interpolation="nearest"); ax.set_title(t, fontsize=7.5); ax.axis("off")
    fig.savefig(FIG / "p2_pipeline_stages.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    from PIL import Image
    Image.fromarray((isp.orient(np.clip(out, 0, 1), FLIP) * 255 + 0.5).astype(np.uint8)).save(FIG / f"p2_full_ISO{iso}_frame1.jpg", quality=92)
    return {k: v * 1000 for k, v in times.items()}, total * 1000, out.shape


# ----------------------------------------------------------- 7. why MHC doesn't win here
def demosaic_noise_fit():
    """MSE(MHC) - MSE(bilinear) against the reference's own noise variance, over the six
    references (three averages, three single frames). Both methods' errors include the reference's
    noise filtered by their weights, so the difference should be linear in sigma^2; the intercept is
    the difference at zero noise, i.e. the interpolation alone. Reads and updates the checks file."""
    C = json.loads(CHECKS.read_text())
    rows = [r for r in C["demosaic"] if r["wb"] == "wb_before" and r["method"] in ("bilinear", "mhc")]
    X, Y, pts = [], [], []
    for iso in ISOS:
        nz = C["burst_noise"][str(iso)]
        span = isp.SAT_DN - C["darks"][str(iso)]["black_dn_mean"]
        for ref, sig in (("averaged burst", nz["reference_residual_sigma_dn"][0]), ("single frame", nz["single_frame_sigma_dn"][0])):
            p = {r["method"]: r["psnr_db"][0] for r in rows if r["iso"] == iso and r["reference"] == ref}
            d = 10 ** (-p["mhc"] / 10) - 10 ** (-p["bilinear"] / 10)
            X.append((sig / span) ** 2); Y.append(d); pts.append({"iso": iso, "reference": ref, "sigma_dn": sig, "mse_diff": d})
    X, Y = np.array(X), np.array(Y)
    A_ = np.vstack([np.ones_like(X), X]).T
    coef = np.linalg.lstsq(A_, Y, rcond=None)[0]
    s2 = ((Y - A_ @ coef) ** 2).sum() / (len(Y) - 2)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(A_.T @ A_)))
    base = 10 ** (-[r for r in rows if r["iso"] == 50 and r["reference"] == "averaged burst" and r["method"] == "bilinear"][0]["psnr_db"][0] / 10)
    fit = {"model": "MSE_mhc - MSE_bil = D + c * sigma_ref^2 (sigma as a fraction of full scale)",
           "D_mse": [float(coef[0]), float(se[0])], "c": [float(coef[1]), float(se[1])],
           "D_in_db_at_iso50_bilinear_level": float(10 * np.log10((base + coef[0]) / base)),
           "D_in_db_se": float(10 * np.log10((base + coef[0] + se[0]) / base) - 10 * np.log10((base + coef[0]) / base)),
           "points": pts}
    C["demosaic_noise_fit"] = fit
    CHECKS.write_text(json.dumps(C, indent=2))
    log(f"   MSE(MHC) − MSE(bilinear) = {coef[0]:.2e} ± {se[0]:.1e} + ({coef[1]:.3f} ± {se[1]:.3f}) σ²;"
        f" at zero reference noise MHC is {fit['D_in_db_at_iso50_bilinear_level']:+.2f} dB worse than bilinear")
    return fit


# ------------------------------------------------------------------------------- main
def main():
    global FLIP
    t_all = time.perf_counter()
    FLIP = isp.read_raw(burst_files(50)[0])["flip"]
    log("1. Dark frames and defective pixels")
    dinfo, hot, dead = calibration_from_darks()
    white = isp.read_raw(P1 / "Homework 4 Image Captures" / "LED" / "white.DNG")
    flat_q = isp.flat_field_from_white(white)
    log(f"   flat field corner / center (R, G, B): {np.round(flat_q[20, 20], 3).tolist()}")

    log("2. Bursts: lens check, shift, average")
    demo_rows, abl_all, noise, bursts = [], {}, {}, {}
    for iso in ISOS:
        avg, meta = average_burst(iso)
        bursts[iso] = meta
        cfa = meta["cfa"]
        defects = hot[iso] | dead
        black_full = rggb_black(dinfo[iso]["black_dn_per_site"], cfa, isp.to_rggb(avg, cfa).shape)
        noise[iso] = residual_noise(iso, meta, dinfo[iso]["black_dn_mean"])
        log(f"   ISO {iso}: single-frame σ {noise[iso]['single_frame_sigma_dn'][0]:.2f} DN at {noise[iso]['mean_signal_dn']:.0f} DN mean; "
            f"reference σ/√{meta['n_frames']} = {noise[iso]['reference_residual_sigma_dn'][0]:.2f} DN")
        gains = np.array(meta["as_shot_gains"])
        truth0 = linear_truth(avg, cfa, black_full, defects)            # demosaicing: no shading gain
        valid = valid_mask(truth0)
        truth = linear_truth(avg, cfa, black_full, defects, flat_q)     # ablation: the full linear front end

        log(f"3. Demosaicing scores, ISO {iso} ({valid.mean():.1%} of pixels away from saturation)")
        sc = score_demosaic(truth0, gains, valid)
        # the Homework 5 trap, repeated on this scene: a single-frame reference
        single = linear_truth(burst_frame(iso, 1), cfa, black_full, defects)
        sc1 = score_demosaic(single, gains, valid)
        for ref_name, s in (("averaged burst", sc), ("single frame", sc1)):
            for k in ("bilinear_wb_before", "mhc_wb_before", "bilinear_wb_after", "mhc_wb_after"):
                demo_rows.append({"iso": iso, "reference": ref_name, "method": k.split("_")[0],
                                  "wb": k.split("_", 1)[1], "psnr_db": s[k]["psnr"], "ssim": s[k]["ssim"], "n_tiles": s["n_tiles"]})
            dm = paired(s, "mhc_wb_before", "bilinear_wb_before")
            dw = paired(s, "mhc_wb_before", "mhc_wb_after")
            demo_rows.append({"iso": iso, "reference": ref_name, "method": "mhc_minus_bilinear", "wb": "wb_before",
                              "psnr_db": dm, "frac_tiles_mhc_better": s["frac_tiles_mhc_better"]})
            demo_rows.append({"iso": iso, "reference": ref_name, "method": "mhc_wb_before_minus_after", "wb": "",
                              "psnr_db": dw})
            log(f"   {ref_name:15s}: bilinear {s['bilinear_wb_before']['psnr'][0]:.2f}, MHC {s['mhc_wb_before']['psnr'][0]:.2f} dB "
                f"(MHC − bilinear {dm[0]:+.2f} ± {dm[1]:.2f}; MHC better in {s['frac_tiles_mhc_better']:.0%} of tiles); "
                f"MHC with WB after demosaicing {s['mhc_wb_after']['psnr'][0]:.2f} ({-dw[0]:+.2f} ± {dw[1]:.2f})")
        if iso == 50:
            gain_disp = isp.auto_exposure(isp.apply_matrix(isp.white_balance_rgb(truth0, gains), isp.camera_to_srgb_matrix()))
            picks = fig_demosaic(truth0, sc, gains, gain_disp, iso)

        log(f"4. Ablation, ISO {iso} (test input: frame 1 of the burst)")
        cy, cx = picks[0]
        ksl = (slice(cy - ABL_H, cy + ABL_H), slice(cx - ABL_H, cx + ABL_H)) if iso == 2500 else None
        rows, ref, outs, cal, ntiles = run_ablation(iso, burst_frame(iso, 1), truth, valid, cfa, black_full, defects, flat_q, gains, ksl)
        abl_all[iso] = rows
        for r in rows:
            log(f"      {r['change']:42s} {r['psnr_db'][0]:6.2f} ± {r['psnr_db'][1]:.2f}   Δ {r['delta_db'][0]:+6.2f} ± {r['delta_db'][1]:.2f}")
        if iso == 2500:
            fig_ablation_crops(ref, outs, iso)
        del avg, truth, truth0, single, sc, sc1, outs, ref
        import gc; gc.collect()

    log("5. Fig. 1 and per-stage time on one full-resolution frame (ISO 50)")
    meta50 = bursts[50]
    black50 = rggb_black(dinfo[50]["black_dn_per_site"], meta50["cfa"], isp.to_rggb(burst_frame(50, 1), meta50["cfa"]).shape)
    times, total, shape = fig_pipeline_stages(50, meta50["cfa"], black50, hot[50] | dead, flat_q,
                                              np.array(meta50["as_shot_gains"]), picks[0])
    log("   " + ", ".join(f"{k} {v:.0f} ms" for k, v in times.items()) + f"; total {total / 1000:.1f} s for {shape[1]} × {shape[0]}")

    import platform, os
    def ser_rows(rows):
        return rows
    update_checks(
        constants={"saturation_dn": isp.SAT_DN, "black_dn_file": isp.BLACK_FILE_DN,
                   "wb_gains": isp.WB_GAINS_P1_LED.tolist(), "wb_gains_note":
                   "ColorChecker gains are valid under the Project 1 LED only; every scene here uses the DNG's as-shot neutral as gains, with the Project 1 matrix carried over (as in Project 1 items 11-12)",
                   "ccm_cam_to_xyz": isp.M_CAM_TO_XYZ_P1.tolist(), "ccm_cam_to_srgb": isp.camera_to_srgb_matrix().tolist(),
                   "flat_field": "Project 1 HW4 LED white sheet, quarter resolution, Gaussian sigma 1% of width, per channel / center",
                   "flat_corner_over_center_rgb": np.round(flat_q[20, 20], 4).tolist()},
        darks={str(k): v for k, v in dinfo.items()} | {"dead_pixels_from_led_white": int(dead.sum())},
        bursts={str(k): {kk: vv for kk, vv in v.items() if kk != "shift_full_res_px"} for k, v in bursts.items()},
        burst_noise={str(k): v for k, v in noise.items()},
        demosaic=demo_rows,
        demosaic_setup={"reference": "2x2 quarter resolution of the averaged burst (defects corrected, black level and shading applied), re-mosaicked RGGB",
                        "score_space": "linear camera RGB, 1 = saturation, WB applied before demosaicing and undone for scoring",
                        "tiles": f"{TILE_GRID[0]} x {TILE_GRID[1]} tiles of the quarter-resolution frame, {MARGIN} px border and pixels within 3 px of a reference value >= 0.95 excluded; PSNR pooled over tiles, ± is a 2000-resample bootstrap s.d. over tiles (paired for differences)"},
        ablation_by_iso={str(k): ser_rows(v) for k, v in abl_all.items()},
        ablation_setup={"reference": "averaged burst, 2x2 quarter resolution, through WB, matrix, fixed exposure, tone curve and sRGB (no demosaic, denoise or sharpening)",
                        "input": "frame 1 of the same burst, defects corrected (unless ablated), 2x2 quarter resolution in DN, re-mosaicked RGGB",
                        "score_space": "display sRGB, peak 1; exposure gain fixed from the reference so no variant can re-expose itself",
                        "tiles": "same tiles and mask as demosaicing; delta = variant − full, paired bootstrap s.d."},
        stage_times_container={"hardware": f"{platform.processor() or platform.machine()}, {os.cpu_count()} threads (cloud container, not Jon's PC)",
                               "size": f"{shape[1]} x {shape[0]}", "ms": times, "total_ms": total},
    )
    log("6. MHC − bilinear against the reference's own noise")
    demosaic_noise_fit()
    log(f"done in {(time.perf_counter() - t_all) / 60:.1f} min; wrote {CHECKS.name}")


if __name__ == "__main__":
    sys.exit(main())
