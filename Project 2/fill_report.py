"""Write the measured numbers and draft text into Project 2 Report IEEE.ipynb (cells matched by id).
Placeholders that only Jon can fill (video link, resume line, AI-use wording, open questions) are
left in [brackets]."""

import json
import sys
from pathlib import Path

SRC, DST = Path(sys.argv[1]), Path(sys.argv[2])
C = json.loads((Path(__file__).resolve().parent / "project2_checks.json").read_text())
nb = json.loads(SRC.read_text(encoding="utf-8"))
cells = {c["id"]: c for c in nb["cells"]}


SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
def sci(x):
    m, e = f"{x:.1e}".split("e")
    return f"{m} × 10{str(int(e)).translate(SUP)}"


def setsrc(cid, text):
    cells[cid]["source"] = text.strip("\n").splitlines(keepends=True)
    if cells[cid]["cell_type"] == "code":
        cells[cid]["outputs"] = []; cells[cid]["execution_count"] = None


det = {r["version"]: r for r in C.get("detector", [])}
dinfo = C.get("detector_info", {})
def dv(v, key, f="{:.3f}"):
    x = det.get(v, {}).get(key)
    return "[ ]" if x is None else (f"{f.format(x[0])} ± {f.format(x[1])}" if isinstance(x, list) else str(x))
e2e = C["end_to_end"]
lat = [r for r in C["latency"] if "12 MP" in r["size"] and "ExecutionProvider" not in r["hardware"]][0]
gpu = [r for r in C["latency"] if "ExecutionProvider" in r["hardware"]]
_rt = lat.get("runtime") or (C.get("latency_hardware", "").split("; ")[1] if "; " in C.get("latency_hardware", "") else None)
ort_txt = (f"{_rt} (its DirectML build, which runs on both CPU and GPU)" if gpu else _rt) if _rt else "onnxruntime"
hist = C.get("latency_history")
hist_txt = (" " + hist["text"]) if hist else ""
gpu_abs = f" and {gpu[0]['ms'][0]:.1f} ± {gpu[0]['ms'][1]:.1f} ms on the GPU" if gpu else ""
gpu_txt = (f"On the GPU ({gpu[0]['hardware'].replace('DmlExecutionProvider', 'DirectML')}) the same frame takes {gpu[0]['ms'][0]:.1f} ± {gpu[0]['ms'][1]:.1f} ms, and its output matches the CPU's to {sci(gpu[0].get('max_abs_diff_vs_cpu', float('nan')))}."
           if gpu else "I had no GPU execution provider, so these are CPU figures only.")

Q = C.get("quantization")
q_abs, q_vi = "", ""
if Q:
    qq = {(r["iso"], r["model"]): r for r in Q["quality"]}
    def qd(iso, m):
        v = qq[(iso, m)]["minus_float_db"]; return f"{-v[0]:.2f} ± {v[1]:.2f}"
    ql = Q["latency_cpu"]
    sp_full, sp_inner = ql["int8_full"]["speedup"], ql["int8_inner"]["speedup"]
    costs = [-qq[(i, "int8_full")]["minus_float_db"][0] for i in (50, 200, 2500)]
    q_abs = (f" Quantized to 8 bits it loses {min(costs):.1f}–{max(costs):.1f} dB and runs {sp_full[0]:.1f}× faster on the CPU.")
    step = Q["files"]["int8_full"].get("input_scale")
    span = 3940 - 527.4
    step_txt = (f" The input is rounded to steps of {step:.4f} of full scale ({step * span:.0f} DN, an added noise of {step * span / 12 ** 0.5:.1f} DN r.m.s.), "
                "less than 1% of the variance of ISO 2500's single-frame noise (43 DN) but about 4% of ISO 50's (20 DN), so the cost falls as ISO rises."
                if step else " The cost falls as ISO rises, because 8-bit rounding of the input matters less next to more noise.")
    lp_txt = ""
    if qq[(2500, "int8_full")].get("lpips"):
        lp_txt = (f" LPIPS moves from {qq[(2500, 'float')]['lpips'][0]:.3f} to {qq[(2500, 'int8_full')]['lpips'][0]:.3f} at ISO 2500 "
                  f"and from {qq[(50, 'float')]['lpips'][0]:.3f} to {qq[(50, 'int8_full')]['lpips'][0]:.3f} at ISO 50.")
    q_vi = (f"**8-bit quantization of the exported model.** Static INT8 quantization in onnxruntime (QDQ format, per-channel weights, "
            f"MinMax calibration on 18 real crops from the training strips, never the held-out one) shrinks the model from "
            f"{Q['files']['float']['bytes'] / 1024:.0f} kB to {Q['files']['int8_full']['bytes'] / 1024:.0f} kB. Fully 8-bit, it costs "
            f"{qd(50, 'int8_full')}, {qd(200, 'int8_full')} and {qd(2500, 'int8_full')} dB of PSNR at ISO 50, 200 and 2500, paired against the "
            f"float model on the held-out pairs of Table III.{step_txt} Keeping the first and last layers in float, so the input and output keep "
            f"full precision, cuts the cost to {qd(50, 'int8_inner')}, {qd(200, 'int8_inner')} and {qd(2500, 'int8_inner')} dB.{lp_txt} "
            f"On the CPU a 12 MP frame takes {ql['int8_full']['ms'][0]:.0f} ± {ql['int8_full']['ms'][1]:.0f} ms fully 8-bit and "
            f"{ql['int8_inner']['ms'][0]:.0f} ± {ql['int8_inner']['ms'][1]:.0f} ms with float ends, against {ql['float']['ms'][0]:.0f} ± "
            f"{ql['float']['ms'][1]:.0f} ms in float in the same session: {sp_full[0]:.2f} ± {sp_full[1]:.2f}× and {sp_inner[0]:.2f} ± {sp_inner[1]:.2f}× faster "
            f"({Q['hardware'].split(',')[0]}, onnxruntime {Q['onnxruntime']}).")

# ------------------------------------------------------------------------------- abstract
setsrc("0dd40523", f"""<span class="mk-abstract"></span>

<i>Abstract</i>—I built a raw-to-display image signal processor for the main camera of an iPhone 16 Pro Max, every stage written from scratch and driven by the constants measured in Project 1, and measured what each stage contributes. Against a re-mosaicked reference built from a 32-frame averaged burst, Malvar–He–Cutler (MHC) demosaicing does not beat bilinear on my scene (41.73 against 41.84 dB, paired difference −0.11 ± 0.17 dB); its deficit grows with the reference's own noise variance, and extrapolated to zero noise it is still 0.14 ± 0.07 dB behind, lost on saturated yellow-on-teal lettering. Removing black-level subtraction costs 17–18 dB, a hundred times the demosaicing difference; the most surprising stage was sharpening, whose removal raises PSNR by 1.2 dB. A 49,732-parameter DnCNN-style denoiser trained only on synthetic noise from my measured Poisson–Gaussian model scores 44.80 ± 0.37 dB / 0.974 SSIM on a real held-out ISO 2500 pair, against 45.84 ± 0.42 dB for non-local means given the same noise model; it beats non-local means by 1.1 dB on synthetic noise at ISO 50 but not on real noise, and it leaves low-amplitude mottle on flat areas, though its mean LPIPS is lower (better) than non-local means' at ISO 50 and 200. Exported through ONNX it runs in {lat['ms'][0]:.0f} ± {lat['ms'][1]:.0f} ms per 12 MP frame on a desktop CPU{gpu_abs}; the full pipeline takes {e2e['learned']['total_ms'][0] / 1000:.1f} s, against {e2e['nlm']['total_ms'][0] / 1000:.1f} s with non-local means.{q_abs} A pretrained detector finds {dv('my_isp', 'objects')} objects in my output, {dv('phone', 'objects')} in the phone's JPEG and {dv('raw_min', 'objects')} in a minimally processed raw path, over {dinfo.get('n_scenes', '[ ]')} scenes.

<i>Index Terms</i>—Demosaicing, image denoising, image signal processing, ONNX, object detection, Poisson–Gaussian noise.""")

setsrc("bf3740be", """## I. Introduction

Project 1 measured the main (1×) camera of an iPhone 16 Pro Max; this project builds the processor that turns its raw files into pictures, using those measurements (Table I). All Project 2 captures are 12 MP Bayer DNGs (BGGR, 12-bit) from ProCamera 27.0.1 on the same camera (Project 1 used Halide), and the `lens_id` check passes on every file. Every number below states what it was measured against and carries an uncertainty: a bootstrap over image tiles or scenes, a spread over training seeds, or a bound stated with its argument. Code, tests and a one-command reproduction are in the repository (`Project 2/reproduce.py`).""")

nz = C["burst_noise"]; rr = C["denoise_setup"]["reference_residual"]
setsrc("c46f969d", f"""## II. Ground Truth

### A. Denoising: The Averaged Burst

Each burst is a static scene (a textbook cover) on a tripod: 32 raw frames at ISO 50 (1/15 s), 16 at ISO 200 (1/60 s) and 16 at ISO 2500 (1/125 s). Frame-to-frame shifts, measured by phase correlation on one green plane, have a median of 0.17–0.28 px and reach 0.48 px; I undo them on each of the four Bayer planes separately (cubic spline), so colors never mix, before averaging. Two details of `cv2.phaseCorrelate` mattered (Homework 7): on the 2016-wide plane it pads to a 2025-point DFT and reports 0.5 px for an image against itself, so shifts are estimated on a 2000 × 1500 crop; and it multiplies its inputs by the window in place. For denoising, the test input is frame 1, the alignment reference, which is never resampled; the reference is the mean of the other frames, so the input's noise is not in its own reference. Single-frame noise (frame differences, green sites) is {nz['50']['single_frame_sigma_dn'][0]:.1f}, {nz['200']['single_frame_sigma_dn'][0]:.1f} and {nz['2500']['single_frame_sigma_dn'][0]:.1f} DN at ISO 50, 200 and 2500, which leaves σ/√(N−1) = {rr['50']['residual_sigma_dn']:.1f}, {rr['200']['residual_sigma_dn']:.1f} and {rr['2500']['residual_sigma_dn']:.1f} DN in the references (0.10–0.33% of full scale, 12–15 dB below a single frame). That residual adds the same constant to every method's error, so it compresses differences between methods but cannot reorder them.

### B. Demosaicing: A Mosaic With a Known Answer

Each 2 × 2 block of the averaged burst (defects corrected, black subtracted) becomes one quarter-resolution pixel (R site, mean of the G sites, B site), which is re-mosaicked and demosaicked. Pixels within 3 px of a reference value at 95% of saturation are excluded (7% at ISO 50). PSNR is pooled over a 6 × 8 grid of tiles in linear camera RGB, peak = saturation; ± is a 2000-resample bootstrap over tiles, paired between methods. Homework 5's trap repeats here: against frame 1 instead of the average, MHC trails bilinear by 0.50 ± 0.14, 0.81 ± 0.13 and 1.09 ± 0.12 dB at the three ISOs, because its filters pass about twice bilinear's noise.""")

dk = C["darks"]
setsrc("f1db109f", f"""## III. The Classical Pipeline

### A. Stages

Black level is subtracted per Bayer site with the mean of 8 dark frames at each burst's ISO and exposure (527.44 DN at all three, against the BlackLevel tag of 528), and values are divided by the 3940 DN saturation span and clipped there. Defective pixels are sites whose 8-frame dark mean lies more than 8 robust s.d. above their color plane's median ({dk['50']['hot_pixels']}, {dk['200']['hot_pixels']} and {dk['2500']['hot_pixels']} at ISO 50, 200, 2500) or below half their 5 × 5 same-color median in the Project 1 LED white sheet (none); each is replaced by the median of its eight same-color neighbors. None is more than 39 DN above the dark level, so Apple appears to correct defects before writing the DNG. Lens shading is divided out per Bayer channel with the Project 1 flat field (LED white sheet, Gaussian σ = 1% of the width); the corners receive 0.30–0.32 of the center's light. White balance is applied in the mosaic, before demosaicing, because MHC's correction assumes the channels move together: on unbalanced data a neutral edge has red and blue several times weaker than green, so adding green's Laplacian to them overshoots. Measured, MHC on balanced data scores 0.59–0.88 dB higher than on unbalanced data; bilinear is identical either way, as it must be, since a per-channel interpolator commutes with a per-channel gain (a unit test checks this). The gains are each file's as-shot neutral: the ColorChecker gains belong to the Project 1 LED (R 1.37, B 3.53, against 2.13 and 2.71 for the light on the book), and the Project 1 matrix is carried unchanged across illuminants, as Project 1 did. Denoising is non-local means [2] (5 × 5 patches, 13 × 13 search, h = 0.8σ, σ from Immerkær's estimator [13]) on white-balanced linear RGB. Color correction applies the Project 1 matrix to XYZ (D50), Bradford-adapted to linear sRGB and scaled so a balanced neutral has Y = 1; then an exposure gain (median luminance to 0.18), an extended-Reinhard tone curve (white point 4), sRGB encoding, and unsharp masking (σ = 1 px, amount 0.5).""")

setsrc("2d70ec46", 'show("figures/p2_pipeline_stages.png", "Fig. 1. One crop of an ISO 50 frame (the textbook cover) after each stage of the classical pipeline, all at the same scale. The first four panels are still mosaics: each site is drawn in its own color.", None)')

dm = {(r["iso"], r["reference"], r["method"]): r for r in C["demosaic"] if r["wb"] in ("wb_before", "")}
def ps(iso, m):
    return f"{dm[(iso, 'averaged burst', m)]['psnr_db'][0]:.2f} ± {dm[(iso, 'averaged burst', m)]['psnr_db'][1]:.2f}"
setsrc("d9b457e7", f"""### B. Demosaicing

Both methods are Homework 5's, unchanged: bilinear by normalized convolution, and MHC [1] as bilinear plus a zero-sum Laplacian of the measured channel, four filter patterns over eight cases. MHC agrees with `colour-demosaicing` to 8.9 × 10⁻¹⁶ in the interior; both return every measured site bit for bit and a constant image exactly. On the averaged-burst references bilinear scores {ps(50, 'bilinear')}, {ps(200, 'bilinear')} and {ps(2500, 'bilinear')} dB at ISO 50, 200 and 2500, and MHC {ps(50, 'mhc')}, {ps(200, 'mhc')} and {ps(2500, 'mhc')} dB: paired differences of −0.11 ± 0.17, −0.16 ± 0.15 and −0.30 ± 0.16 dB. SSIM agrees (0.975 against 0.981 at ISO 50). On this scene MHC does not win. Fig. 2 shows both sides: MHC removes bilinear's color fringes on neutral print, and it overshoots into a dotted pattern on the cover's saturated yellow-on-teal letters, where its premise that the channels share detail fails. Section VI separates this from the reference's residual noise.""")

setsrc("611b80fe", 'show("figures/p2_demosaic_crops.png", "Fig. 2. ISO 50 averaged-burst reference, 40 × 40 quarter-resolution px: reference, bilinear, MHC and their absolute errors (same scale). Top: neutral print, where MHC removes bilinear\'s color fringes. Bottom: saturated yellow-on-teal lettering, where MHC overshoots into a dotted pattern.", None)')

ab = {iso: {r["change"]: r for r in rows} for iso, rows in C["ablation_by_iso"].items()}
def dd(iso, ch):
    r = ab[iso][ch]["delta_db"]; return f"{r[0]:+.2f} ± {r[1]:.2f}".replace("-", "−")
setsrc("ebe2e754", f"""### C. Stage Ablation

Each row of Table II changes one stage: removed, or moved to the wrong place. The input is frame 1 of a burst, reduced to quarter resolution and re-mosaicked in DN, so it carries real single-frame noise and the real black level (its green has half a site's noise variance, being the mean of two sites). It is scored in display sRGB against the averaged burst processed by the correct pipeline without demosaicing, denoising or sharpening. The exposure gain is fixed from the reference, so no variant can re-expose itself; tiles, saturation mask and bootstrap are as in Section II. Skipping the black level costs 17.2–18.4 dB, about a hundred times the demosaicing difference, so lecture 7's claim holds for my camera by a wide margin. Shading is next (13.0–14.5 dB, since the corners get a third of the center's light), then the color matrix (4.1–4.7 dB) and white balance after demosaicing (2.7–3.2 dB, four times its cost in linear camera RGB, because the matrix and tone curve amplify color errors). Two results surprised me. Removing sharpening raises PSNR by 1.1–1.2 dB at every ISO: unsharp masking exists for the viewer and moves every edge away from the reference. And the demosaicer's sign flips with ISO: switching to bilinear changes PSNR by {dd('50', 'Bilinear instead of MHC')} dB at ISO 50 but {dd('2500', 'Bilinear instead of MHC')} dB at ISO 2500. My untested hypothesis is that non-local means removes most of the extra noise MHC passes while keeping its sharper edges. Defect correction changes nothing measurable.""")

setsrc("304ba587", '''A_ = C.get("ablation_by_iso", {})
isos = [i for i in ("50", "200", "2500") if i in A_]
rows = []
for k, r in enumerate(A_.get(isos[0], []) if isos else []):
    if k == 0:
        continue
    rows.append((r["change"],) + tuple(pmv(A_[i][k]["delta_db"], "{:+.2f}") for i in isos))
base = " / ".join(f"{A_[i][0]['psnr_db'][0]:.2f}" for i in isos)
table(rows, ["Change"] + [f"Δ ISO {i} (dB)" for i in isos],
      f"Table II<br>Stage Ablation: PSNR Change Against the Full Pipeline ({base} dB at ISO {' / '.join(isos)})")''')

nm = C["noise_model"]
_ev = {(r["iso"], r.get("method")): r for r in C["denoise_eval"]}
if _ev.get((50, "learned"), {}).get("lpips"):
    def _lp(iso, m):
        v = _ev[(iso, m)]["lpips"]; return f"{v[0]:.3f} ± {v[1]:.3f}"
    lpips_txt = (f"LPIPS [8] (AlexNet, on the sRGB rendering, lower is better) tells a different story from PSNR: the network scores "
                 f"{_lp(50, 'learned')}, {_lp(200, 'learned')} and {_lp(2500, 'learned')} at ISO 50, 200 and 2500, against "
                 f"{_lp(50, 'NLM (VST, tuned)')}, {_lp(200, 'NLM (VST, tuned)')} and {_lp(2500, 'NLM (VST, tuned)')} for tuned non-local means. "
                 "Its mean is lower at the two lower ISOs and the two tie at ISO 2500, though the spreads here are tile-to-tile s.d., not paired, and overlap. "
                 "Fig. 3 (top) shows a likely mechanism: non-local means smooths away print texture that PSNR barely weighs and LPIPS does.")
else:
    lpips_txt = "LPIPS [8] (AlexNet) is computed on the sRGB rendering."
setsrc("0a2b6883", f"""## IV. The Learned Denoiser

### A. Training Data

The network works on the packed raw mosaic (R, Gr, Gb, B planes at half resolution, black subtracted, divided by the span to saturation, before shading and white balance), where every value is one site, so the noise model applies site by site, and where a phone denoises. The clean images are the left 70% of the three averaged bursts. Noise is drawn from Var = K·μ + σr² (Poisson electrons times K, plus Gaussian read noise) [6]. K is Project 1's 0.246 ± 0.021 DN/e⁻ at ISO 50, carried by sensor gain. The DNG's BaselineExposure (0, +0.017 and +2.533 EV) says how much of each ISO is only a rendering instruction, so ISO 200 and 2500 are sensor ISO 198 and 432, giving K = {nm['200']['K_carried_dn_per_e'][0]:.3f} and {nm['2500']['K_carried_dn_per_e'][0]:.3f} DN/e⁻. Read noise is each ISO's dark-frame difference s.d. / √2: {nm['50']['read_noise_dark_dn']:.2f}, {nm['200']['read_noise_dark_dn']:.2f} and {nm['2500']['read_noise_dark_dn']:.2f} DN. As a check, each burst's own photon transfer (frame 1 minus frame 2 on flat green sites, binned by the mean) gives K = {nm['50']['K_burst_ptc_dn_per_e']:.3f}, {nm['200']['K_burst_ptc_dn_per_e']:.3f} and {nm['2500']['K_burst_ptc_dn_per_e']:.3f} DN/e⁻, and the model's variance is {nm['50']['model_over_measured_var_median']:.2f}, {nm['200']['model_over_measured_var_median']:.2f} and {nm['2500']['model_over_measured_var_median']:.2f} times the measured: it underestimates ISO 50 by about a fifth. Each training pair is a random 64 × 64 patch, scaled by U(0.25, 1.2), flipped or rotated, with K drawn log-uniformly between the ISO 50 and 2500 values and read noise interpolated: 48,000 pairs in all (3000 steps × 16).

### B. Network

A DnCNN-style [4] stack of seven 3 × 3 convolutions, 32 channels with ReLU, 49,732 parameters. It takes the four noisy planes plus four planes of the model's predicted noise s.d., and predicts the noise (output = input − network). Trained with Adam (lr 10⁻³, cosine decay) and L1 loss on 64 × 64 patches, batch 16, 3000 steps, about 8 minutes per seed on a 2-core cloud VM.

### C. Evaluation on Real Burst Pairs

The test inputs are real single frames and the references the averaged bursts, scored on the held-out right 30% of each frame in 8 × 2 tiles with the same saturation mask (PSNR peak 1 in the packed domain; SSIM [7] the mean of the four planes). Two classical baselines see the same frames: non-local means as in the Part A pipeline, and non-local means on the four planes in the generalized-Anscombe domain of the same noise model [14], with h tuned on the training strip of the real pair (0.9, 0.7 and 1.4). That tuning gives the classical method real-noise information the network never had. Retraining with a second seed moved PSNR by 0.18, 0.31 and 0.43 dB, so differences smaller than that are not claimed. The learned model loses to tuned non-local means at every ISO, by 0.21 ± 0.07, 0.57 ± 0.14 and 1.05 ± 0.09 dB (seed 513; seed 2026: 0.02, 0.26, 0.62), and roughly matches the pipeline's plain non-local means (+0.41, +0.07 and −0.53 dB). {lpips_txt}""")

setsrc("48dc6a9c", '''keep = ["noisy", "NLM (plain, Part A setting)", "NLM (VST, tuned)", "learned seed 513", "learned seed 2026"]
label = {"noisy": "noisy frame", "NLM (plain, Part A setting)": "NLM, Part A setting", "NLM (VST, tuned)": "NLM, VST, tuned",
         "learned seed 513": "learned (seed 513)", "learned seed 2026": "learned (seed 2026)"}
lp = {(r.get("iso"), r["method"]): r.get("lpips") for r in C.get("denoise_eval", [])}
lp.update({(i, "learned seed 513"): lp.get((i, "learned")) for i in (50, 200, 2500)})   # seed 513 is the model scored as "learned"
rows = [(r.get("iso", ""), label[r["method"]], pmv(r.get("psnr_db"), "{:.2f}"), pmv(r.get("ssim"), "{:.4f}"), pmv(lp.get((r.get("iso"), r["method"])), "{:.3f}"))
        for r in C.get("denoise_eval", []) if r.get("method") in keep]
table(rows, ["ISO", "Method", "PSNR (dB)", "SSIM", "LPIPS"],
      "Table III<br>Denoising on Real Held-Out Burst Pairs (Reference: Mean of the Other Frames)")''')

sc = {(r["iso"], r["method"]): r for r in C["denoise_synthetic_check"]}
f_ = C["learned_failure"]
fl, md = f_["flattest"]["stats"], f_["most detail"]["stats"]
ev = {(r["iso"], r.get("method")): r for r in C["denoise_eval"]}
def fmt_signed(x):
    return f"{x:+.2f}".replace("-", "−")
def mm(iso, m):
    return ev[(iso, m)]["psnr_db"][0] - ev[(iso, "learned")]["psnr_db"][0]
setsrc("a9780835", f"""### D. Where It Fails

On synthetic noise from the training generator, on the same held-out strip, the network beats tuned non-local means by {sc[(50, 'learned seed 513')]['minus_nlm_vst_db'][0]:.2f} ± {sc[(50, 'learned seed 513')]['minus_nlm_vst_db'][1]:.2f} dB at ISO 50, ties at ISO 200 ({fmt_signed(sc[(200, 'learned seed 513')]['minus_nlm_vst_db'][0])} ± {sc[(200, 'learned seed 513')]['minus_nlm_vst_db'][1]:.2f} dB) and loses at ISO 2500 by {-sc[(2500, 'learned seed 513')]['minus_nlm_vst_db'][0]:.2f} ± {sc[(2500, 'learned seed 513')]['minus_nlm_vst_db'][1]:.2f} dB. So two things go wrong. At high noise the network itself is the limit: it loses even on its own kind of noise. Its receptive field is 15 × 15 sites, 3000 steps did not converge (the seed spread is 0.43 dB at ISO 2500), and ISO 2500 sits at the top edge of the training range. On real noise it loses another 0.3–1.3 dB, most at ISO 50, where the model underestimates the real variance by 21%. Telling the network the noise is twice as large gains {mm(50, 'learned, noise map x2.0'):.2f} dB at ISO 50 and costs {-mm(2500, 'learned, noise map x2.0'):.2f} dB at ISO 2500; half as large costs 1.6–2.0 dB everywhere. Fig. 3 shows where it fails. On the cover's printed texture the network keeps more of the reference's detail than non-local means (projection gain {md['learned']['kept']:.2f} against {md['NLM (VST, tuned)']['kept']:.2f}). On the flattest crop, though, it leaves Laplacian energy equal to {fl['learned']['invented']:.2f} of the reference's that the reference does not contain (non-local means: {fl['NLM (VST, tuned)']['invented']:.2f}): low-amplitude mottle, invented texture. I knew which was which from the 15-frame average: detail it contains is real, and detail it lacks is not. Homework 7 found the same mismatch mechanism: a network trained on white noise gained 14.3 dB on white noise but only 5.2 dB on correlated noise of the same variance, and 5.6 dB on a real frame.""")

setsrc("9cb71234", 'show("figures/p2_learned_failure.png", "Fig. 3. ISO 2500 held-out strip: reference (15-frame mean), noisy frame, tuned non-local means, learned model. Top: the crop with the most real detail. Bottom: the flattest, where the network invents mottle. kept = share of the reference\'s Laplacian detail in the output; invented = Laplacian energy not in the reference, relative to the reference\'s.", None)')

o = C["onnx"]
setsrc("1f542936", f"""## V. Deployment and What a Machine Needs

### A. Latency

The learned stage is exported to ONNX (dynamo exporter, free height and width) and run with {ort_txt} [9]. At export, on the 1511 × 605 held-out strip, its output matched PyTorch to {sci(o['max_abs_diff'])} ({o['eps_units']:.1f} float32 eps × the largest output: rounding, not a wrong export, which would differ by the size of the noise). Times are the mean ± s.d. of 10 runs after one discarded warm-up, on {C['latency_hardware'].split('; ')[0]} (Table IV). {gpu_txt}{hist_txt}""")

setsrc("dbf091b4", '''rows = [(r["what"], r.get("size", ""), r.get("hardware", "").split(",")[0], pmv(r.get("ms"), "{:.0f}")) for r in C.get("latency", [])]
for lab, e in C.get("end_to_end", {}).items():
    rows.append((f"Full pipeline, {'learned' if lab == 'learned' else 'NLM'} denoiser", e["size"], "same CPU", pmv(e["total_ms"], "{:.0f}")))
rows += [(f"  stage: {r['stage']}", "4030 × 3022", "", pmv(r.get("ms"), "{:.0f}")) for r in C.get("stage_times", []) if r["ms"][0] > 500]
_q = C.get("quantization", {}).get("latency_cpu", {})
rows += [(f"learned denoiser, {lab} (same session)", "2015 × 1511 packed", "CPU", pmv(_q[k]["ms"], "{:.0f}"))
         for k, lab in (("float", "float"), ("int8_full", "INT8"), ("int8_inner", "INT8, float ends")) if k in _q]
table(rows, ["What", "Image size", "Hardware", "Time (ms)"], f"Table IV<br>Latency (Mean ± S.D., 10 Runs After a Warm-Up; Full Pipeline: {C['end_to_end']['learned']['runs_kept']} Runs Learned, {C['end_to_end']['nlm']['runs_kept']} NLM)")''')

el, en = e2e["learned"], e2e["nlm"]
dtext = "[detector paragraph pending]"
if det:
    _ver = dinfo.get("model", "").split("(")[-1].split(",")[0] if "(" in dinfo.get("model", "") else "Ultralytics"
    dtext = (f"I ran YOLOv8m [12] ({_ver}, COCO-pretrained, {dinfo.get('input_size')} px input) at a fixed confidence threshold of {dinfo['threshold']} on {dinfo['n_scenes']} scenes, "
             f"each in three versions: my pipeline's output (learned denoiser), the phone's JPEG from the same shutter press, and a minimal raw path "
             f"(black level, shading, white balance, bilinear demosaic, sRGB encoding, nothing else). Two scenes shot with the phone sideways are rotated 90° in all three versions. "
             f"The phone's JPEG is the reference for agreement, not ground truth. It is what a tuned commercial pipeline produced, so agreement measures how far mine is from it, "
             f"while counts and confidence say nothing about correctness without labels (Table V). The detector found {det['phone']['objects']} objects in the phone's JPEGs, "
             f"{det['my_isp']['objects']} in mine and {det['raw_min']['objects']} in the minimal path. Mean confidence was {dv('phone', 'mean_conf')}, {dv('my_isp', 'mean_conf')} and {dv('raw_min', 'mean_conf')}, "
             f"and F1 against the phone was {dv('my_isp', 'agreement', '{:.2f}')} for mine and {dv('raw_min', 'agreement', '{:.2f}')} for the minimal path. "
             f"The stage variants answer the question. Denoising helps: without it F1 falls to {dv('my_isp, no denoising', 'agreement', '{:.2f}')} and three objects are lost, and the learned denoiser agrees with the phone better than non-local means ({dv('my_isp, NLM instead of learned', 'agreement', '{:.2f}')}). The color matrix helps a little ({dv('my_isp, no color matrix', 'agreement', '{:.2f}')} without it). Sharpening and the tone curve are neutral: removing either leaves every detection unchanged, although sharpening costs 1.2 dB of PSNR. The minimal path finds fewer objects at slightly higher mean confidence, so the extra detections the display stages enable are the less certain ones. "
             "The differences are within about two standard errors over 10 scenes, so this supports lecture 7's claim only in part: the stages a person needs for display (tone curve, sharpening) do nothing for this detector, while noise removal, which both need, is the stage that matters. At its training size of 640 px the detector subsamples a 12 MP frame about six times, which hides most pixel-level differences between pipelines.")
setsrc("2c77eac5", f"""### B. End to End

One full-resolution frame (4030 × 3022) takes {el['total_ms'][0] / 1000:.1f} s with the learned denoiser; the slowest stage is {el['slowest'].replace('_', ' ')} ({el['slowest_fraction']:.0%}), and the denoiser takes {el['stages_ms']['denoise_raw'][0] / el['total_ms'][0]:.0%}. With non-local means it takes {en['total_ms'][0] / 1000:.1f} s, {en['slowest_fraction']:.0%} of it in non-local means. The phone does the same in a few milliseconds. Its fixed-function ISP streams tiles through pipelined integer arithmetic, while mine makes whole-frame float64 copies in Python at every stage, runs each 5 × 5 filter as a separate SciPy pass, and evaluates a non-local means search window at every pixel: a gap of three to four orders of magnitude.

### C. A Detector Instead of a Person

{dtext}""")

if det:
    setsrc("6981c65f", 'show("figures/p2_detector_examples.png", "Fig. 4. A hard scene (ISO 5000, night) in the three versions, with detections above the threshold.", None)')

setsrc("d535acbf", f"""## VI. Beyond the Specification

{q_vi}

**Why MHC loses, quantified.** Both demosaicers' errors include the reference's own noise filtered by their weights, so the gap between them should grow linearly in the reference's noise variance. Over six references (the three averages and three single frames), MSE(MHC) − MSE(bilinear) = (2.1 ± 1.0) × 10⁻⁶ + (0.272 ± 0.014) σ², with σ as a fraction of full scale. The slope is close to what the filters predict: Homework 5 found MHC's green weights have Σw² = 0.56 against bilinear's 0.25, a difference of 0.31. The intercept is the interpolation alone: at zero noise MHC is still 0.14 ± 0.07 dB behind on this scene, and Fig. 2 shows where that is lost.

**A real-against-synthetic test of the learned model.** Scoring the trained network on synthetic noise, on the same held-out region, splits its loss into a capacity part and a noise-model part (Section IV-D). That split is what made the diagnosis possible.

**The noise model carried across ISOs by sensor gain**, read from the DNG's BaselineExposure and checked against each burst's own photon transfer (within 3% at ISO 50 and 200, 9% at ISO 2500).

**Stage variants for the detector** (Table V, lower rows): the same scenes through my pipeline with one stage removed, to see which stages a machine needs.""")

refs = "".join(cells["ffca4e2c"]["source"])
refs = refs.replace("""12. [Detector: e.g., S. Ren, K. He, R. Girshick, and J. Sun, "Faster R-CNN: Towards real-time object detection with region proposal networks," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 39, no. 6, pp. 1137–1149, Jun. 2017.]""",
"""12. G. Jocher, A. Chaurasia, and J. Qiu, "Ultralytics YOLOv8," 2023. [Online]. Available: https://github.com/ultralytics/ultralytics
13. J. Immerkær, "Fast noise variance estimation," *Comput. Vis. Image Underst.*, vol. 64, no. 2, pp. 300–302, Sep. 1996.
14. M. Mäkitalo and A. Foi, "Optimal inversion of the generalized Anscombe transformation for Poisson-Gaussian noise," *IEEE Trans. Image Process.*, vol. 22, no. 1, pp. 91–103, Jan. 2013.""")
refs = refs.replace("5. J. Lehtinen *et al.*", "5. J. Lehtinen *et al.*")
cells["ffca4e2c"]["source"] = refs.splitlines(keepends=True)

# The Decisions and Verification Statement (cell eb928316) is Jon's to edit; this script no longer rewrites it.


for cid, tags in {"6981c65f": ["remove_input", "fig_col"], "ad5c544c": ["remove_input"], "304ba587": ["remove_input"],
                  "dbf091b4": ["remove_input"]}.items():
    cells[cid]["metadata"]["tags"] = tags
DST.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote", DST)
