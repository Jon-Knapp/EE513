"""Project 2, Part B diagnosis: why the learned denoiser trails non-local means, and where it fails.

    python p2_partB_diag.py         (after p2_partB.py; loads the trained models, no training)

1. Same held-out strip, same methods, but SYNTHETIC noise from the training model instead of the
   real frame. If the network wins here and loses on real noise, the gap is the noise model, not
   the network.
2. Two crops from the held-out strip with the most and the least real detail. For each method:
   'kept'     = how much of the reference's own Laplacian detail is in the output (projection gain)
   'invented' = Laplacian energy in the output that is not the reference's, / the reference's
   Laplacian energy. The reference (a 15-frame average) is the arbiter of what was really there.
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.ndimage import laplace, gaussian_filter

import isp
import p2_partA as A
import p2_partB as B

HERE = Path(__file__).resolve().parent
CHECKS = HERE / "project2_checks.json"
log = A.log


def load_nets(seeds):
    nets = {}
    for s in seeds:
        n = B.Denoiser(); n.load_state_dict(torch.load(HERE / "models" / f"denoiser_seed{s}.pt")); nets[s] = n.eval()
    return nets


def detail_stats(est, ref):
    hr = np.stack([laplace(c) for c in ref]); he = np.stack([laplace(c) for c in est])
    a = float((he * hr).sum() / (hr * hr).sum())
    resid = he - a * hr
    return {"kept": a, "invented": float((resid ** 2).sum() / (hr ** 2).sum()),
            "mottle": float(np.mean(np.stack([gaussian_filter(c, 2) - gaussian_filter(c, 8) for c in (est - ref)]) ** 2))}


def main():
    A.FLIP = isp.read_raw(A.burst_files(50)[0])["flip"]
    C = json.loads(CHECKS.read_text())
    seeds = [int(k) for k in C["denoise_setup"]["train"]]
    nets = load_nets(seeds)
    h_best = {r["iso"]: r["value"] for r in C["denoise_eval"] if r["method"] == "_nlm_h_factor"}
    dinfo, hot, dead = A.calibration_from_darks()
    rng = np.random.default_rng(7)
    synth_rows, crops = [], {}
    for iso in B.ISOS:
        ref, noisy, _, valid, meta, span = B.burst_pair(iso, dinfo, hot, dead)
        nm = C["noise_model"][str(iso)]
        K, rn = nm["K_carried_dn_per_e"][0], nm["read_noise_dark_dn"]
        R, V = B.strip(ref, False), B.strip(valid, False)
        e = np.maximum(R, 0) * span / K
        Ns = (rng.poisson(e) * K + rng.normal(0, rn, e.shape)) / span          # the training generator
        ests = {"noisy": Ns, "NLM (VST, tuned)": B.nlm_vst(Ns, K, rn, span, h_best[iso])}
        for s, net in nets.items():
            ests[f"learned seed {s}"] = B.run_net(net, Ns, K, rn, span)
        names = list(ests)
        sc = {k: B.score(v, R, V) for k, v in ests.items()}
        vals, sds, boots = isp.bootstrap_psnr([sc[k][0] for k in names], sc["noisy"][1])
        base = names.index("NLM (VST, tuned)")
        for k, name in enumerate(names):
            d = boots[k] - boots[base]
            synth_rows.append({"iso": iso, "method": name, "psnr_db": [float(vals[k]), float(sds[k])],
                               "minus_nlm_vst_db": [float(vals[k] - vals[base]), float(d.std(ddof=1))]})
            log(f"   synthetic noise, ISO {iso:4d}  {name:22s} {vals[k]:6.2f} ± {sds[k]:.2f}  vs NLM {vals[k] - vals[base]:+.2f} ± {d.std(ddof=1):.2f}")
        if iso == 2500:
            Nz = B.strip(noisy, False)
            real = {"noisy frame": Nz, "NLM (VST, tuned)": B.nlm_vst(Nz, K, rn, span, h_best[iso]),
                    "learned": B.run_net(nets[seeds[0]], Nz, K, rn, span)}
            crops = fig_failure(R, real, V, np.array(meta["as_shot_gains"]), iso)
    C["denoise_synthetic_check"] = synth_rows
    C["learned_failure"] = crops
    CHECKS.write_text(json.dumps(C, indent=2, default=float))


def fig_failure(R, ests, V, gains, iso, H=40):
    """Rows: the held-out crop with the most real detail, and the flattest one (the wall)."""
    hf = np.stack([laplace(gaussian_filter(c, 1.0)) for c in R]).__pow__(2).sum(0)
    B_ = 2 * H
    def bm(x):
        h, w = x.shape[0] // B_ * B_, x.shape[1] // B_ * B_
        return x[:h, :w].reshape(h // B_, B_, w // B_, B_).mean(axis=(1, 3))
    Hm, Vm = bm(hf), bm(V.astype(float))
    ok = Vm > 0.98
    picks = {"most detail": np.unravel_index(np.argmax(np.where(ok, Hm, -np.inf)), Hm.shape),
             "flattest": np.unravel_index(np.argmin(np.where(ok, Hm, np.inf)), Hm.shape)}
    gain = isp.auto_exposure(isp.apply_matrix(B.packed_rgb(R) * gains, isp.camera_to_srgb_matrix()))
    fig, axes = plt.subplots(2, 4, figsize=(11, 6))
    out = {}
    for row, (label, (by, bx)) in enumerate(picks.items()):
        sl = (slice(None), slice(by * B_, by * B_ + B_), slice(bx * B_, bx * B_ + B_))
        stats = {k: detail_stats(v[sl], R[sl]) for k, v in ests.items()}
        out[label] = {"rows": [int(by * B_), int(by * B_ + B_)], "cols_in_strip": [int(bx * B_), int(bx * B_ + B_)], "stats": stats}
        for ax, (t, p) in zip(axes[row], [("reference (15-frame mean)", R)] + list(ests.items())):
            ax.imshow(np.clip(isp.orient(B.display(p[sl], gains, gain), A.FLIP), 0, 1), interpolation="nearest"); ax.axis("off")
            s = stats.get(t)
            ax.set_title(t + (f"\nkept {s['kept']:.2f}, invented {s['invented']:.2f}" if s else f"\n{label}"), fontsize=8.5)
        log(f"   {label}: " + "; ".join(f"{k}: kept {s['kept']:.2f}, invented {s['invented']:.2f}, mottle {s['mottle']:.2e}" for k, s in stats.items()))
    fig.suptitle(f"ISO {iso}, held-out strip, {B_} × {B_} packed px (= {2 * B_} × {2 * B_} sensor px). kept: share of the reference's "
                 "Laplacian detail in the output; invented: Laplacian energy not in the reference, / the reference's", fontsize=8.5)
    fig.savefig(HERE / "figures" / "p2_learned_failure.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out


if __name__ == "__main__":
    sys.exit(main())
