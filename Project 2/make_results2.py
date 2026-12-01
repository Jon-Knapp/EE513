"""Fill results2.json from results2.template.json and project2_checks.json.

    python make_results2.py

Every value comes from project2_checks.json (written by the analysis scripts); anything those
scripts have not measured yet is written as null, as the template asks. Run again after each part.
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
T = json.loads((HERE / "results2.template.json").read_text(encoding="utf-8"))
C = json.loads((HERE / "project2_checks.json").read_text(encoding="utf-8"))

R = {k: (v if k.startswith("_") else None) for k, v in T.items()}
R["camera"] = "iPhone 16 Pro Max back camera 6.765mm f/1.78"
R["project1_repository_url"] = "https://github.com/Jon-Knapp/EE513 (folder Project 1)"


def rnd(p, n=3):
    return None if p is None else [round(float(p[0]), n), round(float(p[1]), n)]


# ---- Part A: demosaicing (primary: the ISO 50, 32-frame average, WB before demosaicing)
DEMO_ISO = 50
demo = [r for r in C.get("demosaic", []) if r["iso"] == DEMO_ISO and r["reference"] == "averaged burst" and r["wb"] == "wb_before"]
if demo:
    get = {r["method"]: r for r in demo}
    R["demosaic_reference"] = ("2x2 block quarter resolution of the averaged burst (ISO 50, frames aligned per color plane), "
                               "re-mosaicked RGGB; scored in linear camera RGB, peak = saturation, pixels near saturation excluded")
    R["demosaic_reference_frames_averaged"] = C["bursts"][str(DEMO_ISO)]["n_frames"]
    R["n_demosaic_test_images"] = 1
    R["_note_demosaic"] = ("One scene (textbook cover). The same construction on the ISO 200 and ISO 2500 averages is in the report; "
                           "uncertainty is a 2000-resample bootstrap s.d. over 6 x 8 tiles of the frame.")
    R["demosaic_psnr_bilinear_db"] = rnd(get["bilinear"]["psnr_db"], 2)
    R["demosaic_psnr_mhc_db"] = rnd(get["mhc"]["psnr_db"], 2)
    R["demosaic_ssim_bilinear"] = rnd(get["bilinear"].get("ssim"), 4)
    R["demosaic_ssim_mhc"] = rnd(get["mhc"].get("ssim"), 4)

# ---- Part A: ablation (ISO 2500 burst; cost = full pipeline minus the changed one)
ABL_ISO = "2500"
abl = {r["change"]: r for r in C.get("ablation_by_iso", {}).get(ABL_ISO, [])}
picks = [("black level", "removed (raw divided by saturation, no subtraction)", "Black level not subtracted"),
         ("white balance", "moved after demosaicing", "White balance after demosaicing"),
         ("denoising (non-local means)", "moved after the tone curve and sRGB encoding", "Denoising after tone curve and encoding")]
if abl:
    for k, (name, change, key) in enumerate(picks, 1):
        d = abl[key]["delta_db"]
        R[f"ablation_stage_{k}_name"] = name
        R[f"ablation_stage_{k}_change"] = change + f" (ISO {ABL_ISO} burst)"
        R[f"ablation_stage_{k}_psnr_cost_db"] = rnd([-d[0], d[1]], 2)

# ---- Part B: denoising (primary: ISO 2500, the visibly noisy burst)
DEN_ISO = 2500
ev = {r["method"]: r for r in C.get("denoise_eval", []) if r.get("iso") == DEN_ISO}
ds = C.get("denoise_setup")
if ev and ds:
    n = ds["reference_residual"][str(DEN_ISO)]
    R["denoise_reference"] = f"aligned mean of frames 2..{n['reference_frames'] + 1} of a static scene (test frame excluded), packed raw, ISO {DEN_ISO}"
    R["denoise_ground_truth_frames_averaged"] = n["reference_frames"]
    nz = C["burst_noise"][str(DEN_ISO)]["single_frame_sigma_dn"]
    R["denoise_reference_residual_noise_dn"] = rnd([nz[0] / n["reference_frames"] ** 0.5, nz[1] / n["reference_frames"] ** 0.5], 2)
    R["denoise_test_iso"] = DEN_ISO
    R["n_denoise_test_pairs"] = 1
    R["_note_residual_noise"] = ("sigma_single / sqrt(15); the ± is the spread of sigma_single over 16 regions of the frame (noise grows with "
                                 "brightness), divided by sqrt(15), not the error of the estimate")
    R["_note_denoise"] = ("One real pair per ISO (frame 1 vs the mean of the rest), scored on the held-out right 30% in 8 x 2 tiles; "
                          "ISO 50 and 200 are in the report. PSNR peak 1 = saturation in the packed raw domain; ± bootstrap s.d. over tiles.")
    R["denoise_psnr_noisy_db"] = rnd(ev["noisy"]["psnr_db"], 2)
    R["denoise_classical_method"] = "non-local means (skimage, 5x5 patches, 13x13 search) in the generalized-Anscombe domain of the measured noise model, h tuned on the training strip"
    R["denoise_psnr_classical_db"] = rnd(ev["NLM (VST, tuned)"]["psnr_db"], 2)
    R["denoise_ssim_classical"] = rnd(ev["NLM (VST, tuned)"]["ssim"], 4)
    R["denoise_psnr_learned_db"] = rnd(ev["learned"]["psnr_db"], 2)
    R["denoise_ssim_learned"] = rnd(ev["learned"]["ssim"], 4)
    if ev["learned"].get("lpips"):
        R["perceptual_metric_name"] = "LPIPS (AlexNet, torchmetrics), on the sRGB rendering; lower is better"
        R["perceptual_classical"] = rnd(ev["NLM (VST, tuned)"]["lpips"], 4)
        R["perceptual_learned"] = rnd(ev["learned"]["lpips"], 4)
    R["learned_model_architecture"] = ds["architecture"]
    R["learned_model_parameters"] = ds["params"]
    R["training_pairs_source"] = ("synthetic: Poisson-Gaussian noise from the Project 1 model (K carried by sensor gain, read noise from dark frames) "
                                  "added to the left 70% of the three averaged bursts")
    R["n_training_pairs"] = ds["n_training_pairs"]
    R["training_noise_levels_iso"] = [50, 200, 2500]
    R["_note_training_levels"] = "K drawn log-uniformly between the ISO 50 and ISO 2500 values (sensor ISO 50 to 432); the listed ISOs are the measured anchors"
    R["training_loss"] = "L1"
    R["conversion_gain_used_dn_per_e"] = rnd(C["noise_model"]["50"]["K_carried_dn_per_e"], 3)
    n50 = C["noise_model"]["50"]
    rel = n50["K_carried_dn_per_e"][1] / n50["K_carried_dn_per_e"][0]
    R["read_noise_used_e"] = rnd([n50["read_noise_dark_e"], n50["read_noise_dark_e"] * rel], 2)
    R["_note_read_noise"] = (f"ISO 50 dark-frame difference s.d. / sqrt 2 = {n50['read_noise_dark_dn']:.3f} DN, divided by K = 0.246 DN/e-; "
                             "uncertainty from K's (8.5%). Project 1 measured 6.9 ± 0.6 e-. Other ISOs use their own dark frames (report Sec. IV-A).")

# ---- Part C
lat = C.get("latency")
if lat:
    full = [r for r in lat if "12 MP" in r["size"]][0]
    R["export_format"] = "ONNX"
    R["latency_image_size_px"] = [2015, 1511]
    R["_note_latency"] = ("packed raw input (4 planes of 2015 x 1511 = one 4030 x 3022 frame); " + full["hardware"]
                          + (f"; {full['runtime']}" if full.get("runtime") else "")
                          + (" (onnxruntime-directml package)" if any("Dml" in r["hardware"] for r in lat) else "")
                          + (f". {C['latency_history']['text']}" if C.get("latency_history") else ""))
    R["latency_learned_stage_cpu_ms"] = rnd(full["ms"], 1)
    gpu = [r for r in lat if "ExecutionProvider" in r["hardware"]]
    R["latency_learned_stage_gpu_ms"] = rnd(gpu[0]["ms"], 1) if gpu else None
    R["gpu_device"] = gpu[0]["hardware"] if gpu else None
    if gpu:
        R["_note_latency_gpu"] = f"same 2015 x 1511 packed input; GPU output matches CPU to {gpu[0].get('max_abs_diff_vs_cpu', float('nan')):.1e}"
    e = C["end_to_end"]["learned"]
    R["latency_full_pipeline_ms"] = rnd(e["total_ms"], 0)
    R["slowest_stage_name"] = e["slowest"]
    sl = e["stages_ms"][e["slowest"]]
    R["slowest_stage_fraction"] = [round(e["slowest_fraction"], 3), round(e["slowest_fraction"] * ((sl[1] / sl[0]) ** 2 + (e["total_ms"][1] / e["total_ms"][0]) ** 2) ** 0.5, 3)]
det = {r["version"]: r for r in C.get("detector", [])}
info = C.get("detector_info")
if det and info:
    R["detector_model"] = info["model"]
    R["detector_confidence_threshold"] = info["threshold"]
    R["n_detector_scenes"] = info["n_scenes"]
    R["detections_phone_isp"] = det["phone"]["objects"]
    R["detections_my_isp"] = det["my_isp"]["objects"]
    R["detections_raw_minimal"] = det["raw_min"]["objects"]
    R["detector_mean_confidence_phone_isp"] = rnd(det["phone"]["mean_conf"], 3)
    R["detector_mean_confidence_my_isp"] = rnd(det["my_isp"]["mean_conf"], 3)
    R["detector_mean_confidence_raw_minimal"] = rnd(det["raw_min"]["mean_conf"], 3)
    R["detector_agreement_my_isp_vs_phone"] = rnd(det["my_isp"]["agreement"], 3)
    R["detector_agreement_raw_minimal_vs_phone"] = rnd(det["raw_min"]["agreement"], 3)
    R["detector_agreement_definition"] = ("per-scene F1 against the phone JPEG's detections: greedy one-to-one matching by confidence, "
                                          "same class and IoU >= 0.5; mean over scenes, ± bootstrap s.d. over scenes")

Q = C.get("quantization")
if Q:
    qq = {(r["iso"], r["model"]): r for r in Q["quality"]}
    ql = Q["latency_cpu"]
    R["_note_quantization"] = (
        "Beyond the spec: static INT8 (onnxruntime QDQ, per-channel weights, calibration on training-strip crops). PSNR cost vs float, "
        "paired on the held-out pairs, ISO 50/200/2500: full INT8 "
        + " / ".join(f"{-qq[(i, 'int8_full')]['minus_float_db'][0]:.2f} ± {qq[(i, 'int8_full')]['minus_float_db'][1]:.2f}" for i in (50, 200, 2500))
        + " dB; first/last layers float "
        + " / ".join(f"{-qq[(i, 'int8_inner')]['minus_float_db'][0]:.2f} ± {qq[(i, 'int8_inner')]['minus_float_db'][1]:.2f}" for i in (50, 200, 2500))
        + f" dB. CPU, 2015 x 1511 packed: float {ql['float']['ms'][0]:.0f} ± {ql['float']['ms'][1]:.0f} ms, INT8 {ql['int8_full']['ms'][0]:.0f} ± "
        f"{ql['int8_full']['ms'][1]:.0f} ms ({ql['int8_full']['speedup'][0]:.2f}x); {Q['hardware'].split(',')[0]}, onnxruntime {Q['onnxruntime']}.")

T = C.get("tests")
if T:
    R["_note_tests"] = T["text"]

# ---- anything else a script wants to set directly
for key, val in C.get("results2_overrides", {}).items():
    R[key] = val

(HERE / "results2.json").write_text(json.dumps(R, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
missing = [k for k, v in R.items() if not k.startswith("_") and v is None]
print(f"wrote results2.json; {len(missing)} entries still null: {', '.join(missing)}")
