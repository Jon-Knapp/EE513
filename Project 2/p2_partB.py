"""Project 2, Part B: a learned denoiser trained on synthetic noise from the measured noise model,
evaluated against non-local means on real held-out burst pairs.

    python p2_partB.py              (after p2_partA.py; ~25 min on a laptop CPU)
    python p2_partB.py --lpips      (adds LPIPS; needs torchmetrics and one-time AlexNet weights)

Domain: the packed raw mosaic (R, Gr, Gb, B planes at half resolution), black-subtracted and
divided by the span to saturation, before shading and white balance. Every value there is one
sensor site, so the Poisson-Gaussian model applies to each one independently, and this is where a
phone ISP denoises.

Ground truth: the aligned burst average with the test frame left out (N - 1 frames).
Test input: frame 1 of the same burst, the alignment reference, so it needs no resampling.
Training: left 70% of each averaged burst + synthetic noise. Testing: right 30%, real noise.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

import isp
import p2_partA as A

HERE = Path(__file__).resolve().parent
CACHE, FIG, MODELS = HERE / "cache", HERE / "figures", HERE / "models"
CHECKS = HERE / "project2_checks.json"
ISOS = (50, 200, 2500)
SPLIT = 0.70                    # columns left of this fraction train, right of it test
P1_K, P1_K_SE = 0.246, 0.021    # Project 1: conversion gain at ISO 50, DN/e-
P1_RN_E, P1_RN_E_SE = 6.9, 0.6  # Project 1: read noise, e-
TILES = (8, 2)                  # test tiles over the held-out strip
log = A.log


# ------------------------------------------------------------------------- data in packed form
def pack(m_rggb):
    """RGGB mosaic -> (4, H/2, W/2): R, Gr, Gb, B."""
    return np.stack([m_rggb[0::2, 0::2], m_rggb[0::2, 1::2], m_rggb[1::2, 0::2], m_rggb[1::2, 1::2]])


def unpack(p):
    h, w = p.shape[1:]
    m = np.empty((2 * h, 2 * w), p.dtype)
    m[0::2, 0::2], m[0::2, 1::2], m[1::2, 0::2], m[1::2, 1::2] = p
    return m


def packed_rgb(p):
    """Packed planes -> quarter-resolution camera RGB (R, mean of greens, B) for display/LPIPS."""
    return np.dstack([p[0], 0.5 * (p[1] + p[2]), p[3]])


def burst_pair(iso, dinfo, hot, dead):
    """(reference, test frame, saturation mask, meta) in packed, normalized form."""
    z = np.load(CACHE / f"burst_ISO{iso}.npz", allow_pickle=True)
    meta = z["meta"].item()
    n = meta["n_frames"]
    mean, f1 = z["mean"].astype(np.float64), z["frame1"].astype(np.float64)
    ref_dn = (n * mean - f1) / (n - 1)                  # average of frames 2..N: independent of the test frame
    defects = hot[iso] | dead
    cfa = meta["cfa"]
    black = A.rggb_black(dinfo[iso]["black_dn_per_site"], cfa, isp.to_rggb(mean, cfa).shape)
    span = isp.SAT_DN - black
    def norm(m):
        return pack((isp.to_rggb(isp.correct_defects(m, defects), cfa) - black) / span)
    ref, noisy, full = norm(ref_dn), norm(f1), norm(mean)
    sat = pack(isp.to_rggb(np.maximum(f1, ref_dn), cfa)) >= isp.SAT_DN - 60
    from scipy.ndimage import binary_dilation
    valid = ~binary_dilation(sat.any(axis=0), iterations=3)
    return ref, noisy, full, valid, meta, float(span.mean())


# ---------------------------------------------------------------------------- noise model
def baseline_exposure(path):
    import tifffile
    with tifffile.TiffFile(str(path)) as t:
        v = t.pages[0].tags.get(50730)
        return 0.0 if v is None else v.value[0] / v.value[1]


def noise_models(dinfo, pairs):
    """Per ISO: the Project 1 model carried to that ISO, and the same quantities measured directly
    from the burst (photon transfer on frame 1 minus frame 2, binned by the burst mean).

    Carrying K: the DNG's BaselineExposure says how much of the ISO is digital (a rendering hint);
    the rest is sensor gain, so K(ISO) = K(50) * (ISO / 2^BaselineExposure) / 50. Read noise in DN
    at each ISO comes from that ISO's dark frames (plain s.d. of a difference, / sqrt 2)."""
    out = {}
    for iso in ISOS:
        f = A.burst_files(iso)[0]
        be = baseline_exposure(f)
        sensor_iso = iso / 2 ** be
        K = P1_K * sensor_iso / 50
        darks = A.dark_files_by_iso()[iso]
        d0, d1 = isp.read_raw(darks[0])["mosaic"], isp.read_raw(darks[1])["mosaic"]
        rn_dn = float(np.std(d0 - d1) / np.sqrt(2))
        # photon transfer from the burst itself, on the green sites
        z = np.load(CACHE / f"burst_ISO{iso}.npz", allow_pickle=True)
        mean, f1, f2 = (z[k].astype(np.float64) for k in ("mean", "frame1", "frame2"))
        cfa = pairs[iso][4]["cfa"]
        gy, gx = [(i, j) for i in range(2) for j in range(2) if cfa[2 * i + j] == "G"][0]
        mu = mean[gy::2, gx::2] - dinfo[iso]["black_dn_mean"]
        diff = (f1 - f2)[gy::2, gx::2]
        # flatness: leave out edges, where the 0.1-0.4 px shift between frames leaks signal
        gyy, gxx = np.gradient(mean[gy::2, gx::2])
        flat = np.hypot(gyy, gxx) < np.percentile(np.hypot(gyy, gxx), 40)
        bins = np.percentile(mu[flat & (mu < 3000)], np.linspace(1, 99, 25))
        xs, vs = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            sel = flat & (mu >= lo) & (mu < hi)
            if sel.sum() > 2000:
                xs.append(mu[sel].mean()); vs.append((isp.robust_sd(diff[sel]) ** 2) / 2)
        xs, vs = np.array(xs), np.array(vs)
        Kb, c = np.polyfit(xs, vs, 1, w=1 / vs)
        pred = K * xs + rn_dn ** 2
        out[iso] = {"baseline_exposure_ev": be, "sensor_iso": sensor_iso,
                    "K_carried_dn_per_e": [K, P1_K_SE * sensor_iso / 50], "read_noise_dark_dn": rn_dn,
                    "read_noise_dark_e": rn_dn / K,
                    "K_burst_ptc_dn_per_e": float(Kb), "offset_burst_ptc_dn2": float(c),
                    "ptc_points": {"mean_dn": xs.tolist(), "var_dn2": vs.tolist()},
                    "model_over_measured_var_median": float(np.median(pred / vs))}
        log(f"   ISO {iso}: BaselineExposure {be:+.3f} EV -> sensor ISO {sensor_iso:.0f}; K carried {K:.3f} DN/e-, "
            f"burst PTC {Kb:.3f}; read noise {rn_dn:.2f} DN ({rn_dn / K:.1f} e-); model / measured variance, "
            f"median over levels {out[iso]['model_over_measured_var_median']:.2f}")
    return out


def sigma_map(x, K, rn_dn, span):
    """Noise s.d. of each normalized site predicted by the Poisson-Gaussian model, from the signal
    level x (normalized; negative values treated as 0)."""
    return np.sqrt(K * np.maximum(x, 0) * span + rn_dn ** 2) / span


# -------------------------------------------------------------------------------- network
class Denoiser(nn.Module):
    """DnCNN-style residual stack: 8 inputs (4 noisy planes + 4 noise-s.d. planes), `depth` 3 x 3
    convolutions with ReLU, 4 outputs = the predicted noise; output = input - predicted noise."""

    def __init__(self, width=32, depth=7):
        super().__init__()
        layers = [nn.Conv2d(8, width, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(depth - 2):
            layers += [nn.Conv2d(width, width, 3, padding=1), nn.ReLU(inplace=True)]
        layers += [nn.Conv2d(width, 4, 3, padding=1)]
        self.body = nn.Sequential(*layers)

    def forward(self, x):            # x: (N, 8, H, W)
        return x[:, :4] - self.body(x)


def model_input(noisy, K, rn_dn, span):
    return np.concatenate([noisy, sigma_map(noisy, K, rn_dn, span)]).astype(np.float32)


def synth_batch(cleans, models, rng, batch=16, patch=64):
    """Random patches of the clean training strips, random brightness, random flips/rotation (the
    same on all four planes), Poisson-Gaussian noise at a random level between the ISO 50 and
    ISO 2500 models (log-uniform in K)."""
    ks = np.array([m["K"] for m in models.values()]); rs = np.array([m["rn"] for m in models.values()])
    xs, ys = [], []
    for _ in range(batch):
        c = cleans[rng.integers(len(cleans))]
        _, h, w = c.shape
        y, x = rng.integers(0, h - patch), rng.integers(0, w - patch)
        p = c[:, y:y + patch, x:x + patch] * rng.uniform(0.25, 1.2)
        if rng.random() < 0.5:
            p = p[:, :, ::-1]
        p = np.rot90(p, rng.integers(4), axes=(1, 2))
        t = rng.uniform(0, 1)
        K = float(np.exp(np.log(ks.min()) + t * (np.log(ks.max()) - np.log(ks.min()))))
        rn = float(np.interp(K, np.sort(ks), rs[np.argsort(ks)]))
        span = models[50]["span"]
        e = np.maximum(p, 0) * span / K                                   # electrons
        noisy = (rng.poisson(e) * K + rng.normal(0, rn, e.shape)) / span
        xs.append(model_input(noisy, K, rn, span)); ys.append(p.astype(np.float32))
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.ascontiguousarray(np.stack(ys)))


def train(cleans, models, seed, steps, lr=1e-3):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Denoiser()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    losses, t0 = [], time.perf_counter()
    for step in range(steps):
        x, y = synth_batch(cleans, models, rng)
        loss = torch.mean(torch.abs(net(x) - y))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        losses.append(float(loss))
        if step % 250 == 0 or step == steps - 1:
            log(f"     seed {seed} step {step:5d}  L1 {np.mean(losses[-50:]):.5f}  {time.perf_counter() - t0:.0f} s")
    return net, losses, time.perf_counter() - t0


@torch.no_grad()
def run_net(net, noisy, K, rn, span):
    x = torch.from_numpy(model_input(noisy, K, rn, span))[None]
    return net(x)[0].numpy().astype(np.float64)


# ----------------------------------------------------------------------- classical baseline
def anscombe(x, K, rn, span):
    """Generalized Anscombe transform for Poisson-Gaussian data in normalized units: unit variance."""
    e = x * span / K
    s = rn / K
    return 2 * np.sqrt(np.maximum(e + 3 / 8 + s ** 2, 0))


def inv_anscombe(y, K, rn, span):
    s = rn / K
    e = (y / 2) ** 2 - 3 / 8 - s ** 2               # algebraic inverse
    return e * K / span


def nlm_vst(noisy, K, rn, span, h_factor):
    """Non-local means on the four planes jointly, in the variance-stabilized domain (noise s.d. 1),
    so the method knows the same noise model the network was trained with."""
    from skimage.restoration import denoise_nl_means
    y = anscombe(noisy, K, rn, span).transpose(1, 2, 0).astype(np.float32)
    d = denoise_nl_means(y, h=h_factor * 1.0, sigma=1.0, patch_size=5, patch_distance=6, fast_mode=True, channel_axis=-1)
    return inv_anscombe(d.transpose(2, 0, 1).astype(np.float64), K, rn, span)


def nlm_plain(noisy, gains):
    """The Part A pipeline's setting: NLM on white-balanced data, sigma estimated from the image."""
    g = np.array([gains[0], 1, 1, gains[2]])[:, None, None]
    x = (noisy * g).transpose(1, 2, 0)
    return isp.denoise_nlm(x).transpose(2, 0, 1) / g


# ------------------------------------------------------------------------------- scoring
def strip(p, left):
    w = p.shape[-1]
    c = int(SPLIT * w)
    return p[..., :c] if left else p[..., c:]


def score(est, ref, valid):
    """Pooled PSNR over tiles of the held-out strip (all four planes, peak 1 = saturation), and SSIM
    per tile (mean of the four planes, 7 x 7 window)."""
    from skimage.metrics import structural_similarity
    e, r = est.transpose(1, 2, 0), ref.transpose(1, 2, 0)
    sse, n = isp.tile_sse(e, r, valid, *TILES, margin=8)
    _, smap = structural_similarity(np.clip(e, 0, 1), np.clip(r, 0, 1), data_range=1.0, channel_axis=-1, full=True)
    smap = smap.mean(axis=2)
    ssim = [smap[s][valid[s]].mean() for s in isp.tiles(r.shape, *TILES, 8) if valid[s].mean() >= 0.5]
    return sse, n, np.array(ssim)


def display(p, gains, gain):
    """Packed linear -> display sRGB (for figures and LPIPS)."""
    rgb = packed_rgb(p) * np.asarray(gains)
    return isp.srgb_encode(isp.tone_curve(isp.apply_matrix(rgb, isp.camera_to_srgb_matrix()) * gain))


def lpips_tiles(ests, ref, valid, gains, gain):
    """LPIPS (AlexNet, torchmetrics) per tile of the display rendering; None if unavailable."""
    try:
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
        metric = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True)
    except Exception as e:                                   # no torchmetrics, or no weights offline
        log(f"   LPIPS unavailable here ({type(e).__name__}: {str(e)[:80]})")
        return None
    rd = display(ref, gains, gain)
    out = {}
    for name, est in ests.items():
        ed = display(est, gains, gain)
        vals = []
        for s in isp.tiles(rd.shape, *TILES, 8):
            if valid[s].mean() < 0.5:
                continue
            a = torch.from_numpy(np.ascontiguousarray(ed[s].transpose(2, 0, 1)))[None].float()
            b = torch.from_numpy(np.ascontiguousarray(rd[s].transpose(2, 0, 1)))[None].float()
            vals.append(float(metric(a.clamp(0, 1), b.clamp(0, 1))))
        out[name] = A.pm(vals)
    return out


# ------------------------------------------------------------------------------- figures
# ---------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lpips", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[513, 2026])
    ap.add_argument("--eval-only", action="store_true", help="load models/denoiser_seed*.pt instead of training")
    args = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    A.FLIP = isp.read_raw(A.burst_files(50)[0])["flip"]
    FIG.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)
    t_all = time.perf_counter()

    log("1. Burst pairs (packed raw, normalized)")
    dinfo, hot, dead = A.calibration_from_darks()
    pairs = {iso: burst_pair(iso, dinfo, hot, dead) for iso in ISOS}

    log("2. Noise model: Project 1 carried to each ISO, checked against each burst")
    nm = noise_models(dinfo, pairs)
    models = {iso: {"K": nm[iso]["K_carried_dn_per_e"][0], "rn": nm[iso]["read_noise_dark_dn"], "span": pairs[iso][5]}
              for iso in ISOS}

    log("3. Training on synthetic noise (left 70% of each averaged burst)")
    cleans = [strip(pairs[iso][2], left=True).astype(np.float32) for iso in ISOS]
    nets, train_info = {}, {}
    if args.eval_only:
        train_info = {int(k): v for k, v in json.loads(CHECKS.read_text())["denoise_setup"]["train"].items()}
        args.steps = next(iter(train_info.values()))["steps"]
    for seed in args.seeds:
        if args.eval_only:
            net = Denoiser(); net.load_state_dict(torch.load(MODELS / f"denoiser_seed{seed}.pt")); nets[seed] = net.eval()
            continue
        net, losses, secs = train(cleans, models, seed, args.steps)
        torch.save(net.state_dict(), MODELS / f"denoiser_seed{seed}.pt")
        nets[seed] = net.eval()
        train_info[seed] = {"steps": args.steps, "seconds": secs, "final_loss": float(np.mean(losses[-100:])),
                            "loss_curve": [float(np.mean(losses[i:i + 50])) for i in range(0, len(losses), 50)]}
    n_params = sum(p.numel() for p in nets[args.seeds[0]].parameters())
    log(f"   {n_params:,} parameters")

    log("4. Evaluation on real held-out pairs (right 30%)")
    rows, failures, lp_all = [], None, {}
    for iso in ISOS:
        ref, noisy, _, valid, meta, span = pairs[iso]
        K, rn = models[iso]["K"], models[iso]["rn"]
        gains = np.array(meta["as_shot_gains"])
        R, Nz, V = strip(ref, False), strip(noisy, False), strip(valid, False)
        # tune the classical method's one parameter on the TRAINING strip of the real pair
        Rl, Nl, Vl = strip(ref, True), strip(noisy, True), strip(valid, True)
        rs = slice(400, 900)
        best = max(((h, isp.pooled_psnr(*score(nlm_vst(Nl[:, rs, :600], K, rn, span, h), Rl[:, rs, :600], Vl[rs, :600])[:2]))
                    for h in (0.5, 0.7, 0.9, 1.1, 1.4)), key=lambda t: t[1])
        ests = {"noisy": Nz, "NLM (plain, Part A setting)": nlm_plain(Nz, gains),
                "NLM (VST, tuned)": nlm_vst(Nz, K, rn, span, best[0])}
        for seed, net in nets.items():
            ests[f"learned seed {seed}"] = run_net(net, Nz, K, rn, span)
        ests["learned"] = ests[f"learned seed {args.seeds[0]}"]
        # mismatch: the same network told the wrong noise level
        for f in (0.5, 2.0):
            ests[f"learned, noise map x{f}"] = run_net_scaled(nets[args.seeds[0]], Nz, K, rn, span, f)
        names = list(ests)
        sc = {k: score(v, R, V) for k, v in ests.items()}
        n = sc["noisy"][1]
        vals, sds, boots = isp.bootstrap_psnr([sc[k][0] for k in names], n)
        gain = isp.auto_exposure(isp.apply_matrix(packed_rgb(R) * gains, isp.camera_to_srgb_matrix()))
        lp = lpips_tiles({k: ests[k] for k in ("noisy", "NLM (VST, tuned)", "NLM (plain, Part A setting)", "learned")},
                         R, V, gains, gain) if args.lpips else None
        lp_all[iso] = lp
        base = names.index("NLM (VST, tuned)")
        for k, name in enumerate(names):
            d = boots[k] - boots[base]
            row = {"iso": iso, "method": name, "psnr_db": [float(vals[k]), float(sds[k])],
                   "minus_nlm_vst_db": [float(vals[k] - vals[base]), float(d.std(ddof=1))],
                   "ssim": A.pm(sc[name][2]), "lpips": (lp or {}).get(name)}
            rows.append(row)
            log(f"   ISO {iso:4d}  {name:30s} PSNR {vals[k]:6.2f} ± {sds[k]:.2f}  vs NLM-VST {vals[k] - vals[base]:+6.2f} ± {d.std(ddof=1):.2f}"
                f"  SSIM {row['ssim'][0]:.4f}" + (f"  LPIPS {row['lpips'][0]:.4f}" if row["lpips"] else ""))
        rows.append({"iso": iso, "method": "_nlm_h_factor", "value": best[0]})
        if iso == 2500:
            fig_compare(R, ests, gains, gain, iso)

    log("5. ONNX export")
    onnx_info = export_onnx(nets[args.seeds[0]], pairs[2500], models[2500])

    resid = {iso: {"reference_frames": pairs[iso][4]["n_frames"] - 1,
                   "residual_sigma_dn": json.loads(CHECKS.read_text())["burst_noise"][str(iso)]["single_frame_sigma_dn"][0]
                   / np.sqrt(pairs[iso][4]["n_frames"] - 1)} for iso in ISOS}
    C = json.loads(CHECKS.read_text())
    keep = {k: C[k] for k in ("denoise_synthetic_check",) if k in C}
    C.update(keep)
    C.update({"noise_model": {str(k): v for k, v in nm.items()},
              "denoise_setup": {"domain": "packed raw (R, Gr, Gb, B planes), black-subtracted, / span to saturation, before shading and WB",
                                "reference": "aligned average of frames 2..N (test frame excluded)", "test": "frame 1 (alignment reference, not resampled)",
                                "train_region": f"left {SPLIT:.0%} of each averaged burst (all N frames)", "test_region": f"right {1 - SPLIT:.0%}",
                                "tiles": f"{TILES[0]} x {TILES[1]} tiles of the held-out strip; PSNR pooled, bootstrap s.d.; SSIM mean ± s.d. over tiles",
                                "reference_residual": {str(k): v for k, v in resid.items()},
                                "params": n_params, "train": {str(k): v for k, v in train_info.items()},
                                "architecture": "DnCNN-style, 7 conv 3x3 layers, 32 channels, ReLU, residual; input 4 noisy planes + 4 noise-s.d. planes",
                                "training": f"{args.steps} steps x 16 patches of 64 x 64 packed px, Adam lr 1e-3 cosine, L1; Poisson-Gaussian noise, K log-uniform between the ISO 50 and ISO 2500 values, brightness x U(0.25, 1.2), flips/rotations",
                                "n_training_pairs": args.steps * 16},
              "denoise_eval": rows, "onnx": onnx_info})
    CHECKS.write_text(json.dumps(C, indent=2, default=float))
    log(f"done in {(time.perf_counter() - t_all) / 60:.1f} min; next: python p2_partB_diag.py (synthetic-noise check, failure crops)")


@torch.no_grad()
def run_net_scaled(net, noisy, K, rn, span, f):
    x = model_input(noisy, K, rn, span)
    x[4:] *= f
    return net(torch.from_numpy(x)[None])[0].numpy().astype(np.float64)


def fig_compare(R, ests, gains, gain, iso, H=64):
    """Training-curve-free sanity figure: one textured crop from the held-out strip, all methods."""
    c = R.shape[2] // 2
    r0 = R.shape[1] // 2
    sl = (slice(None), slice(r0 - H, r0 + H), slice(c - H, c + H))
    keys = ["noisy", "NLM (plain, Part A setting)", "NLM (VST, tuned)", "learned"]
    fig, axes = plt.subplots(1, 5, figsize=(13, 3))
    for ax, (t, p) in zip(axes, [("reference", R)] + [(k, ests[k]) for k in keys]):
        ax.imshow(np.clip(isp.orient(display(p[sl], gains, gain), A.FLIP), 0, 1), interpolation="nearest")
        ax.set_title(t, fontsize=8.5); ax.axis("off")
    fig.savefig(FIG / "p2_denoise_compare.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def export_onnx(net, pair, model):
    """Export with free height and width; check onnxruntime against PyTorch on the held-out strip."""
    import onnxruntime as ort
    path = MODELS / "denoiser.onnx"
    dummy = torch.zeros(1, 8, 64, 64)
    try:
        torch.onnx.export(net, (dummy,), str(path), input_names=["x"], output_names=["y"], dynamo=True,
                          dynamic_shapes={"x": {2: torch.export.Dim("h"), 3: torch.export.Dim("w")}})
    except Exception as e:
        log(f"   dynamo export failed ({type(e).__name__}); using the TorchScript exporter")
        torch.onnx.export(net, (dummy,), str(path), input_names=["x"], output_names=["y"], dynamo=False,
                          dynamic_axes={"x": {2: "h", 3: "w"}, "y": {2: "h", 3: "w"}}, opset_version=17)
    x = model_input(strip(pair[1], False), model["K"], model["rn"], model["span"])[None]
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    y_ort = sess.run(None, {"x": x})[0]
    with torch.no_grad():
        y_pt = net(torch.from_numpy(x)).numpy()
    diff = float(np.abs(y_ort - y_pt).max())
    eps = float(np.finfo(np.float32).eps * np.abs(y_pt).max())
    log(f"   {path.name}: max |ONNX − PyTorch| on the {x.shape[2]} × {x.shape[3]} held-out strip = {diff:.2e} ({diff / eps:.1f} eps × max|y|)")
    return {"file": path.name, "max_abs_diff": diff, "eps_units": diff / eps, "test_shape": list(x.shape)}


if __name__ == "__main__":
    sys.exit(main())
