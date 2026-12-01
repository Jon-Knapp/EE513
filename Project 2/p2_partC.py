"""Project 2, Part C: deployment (ONNX latency, end-to-end time) and what a detector needs.

    python p2_partC.py latency     (after p2_partB.py)
    python p2_partC.py detector    (needs ultralytics:  uv pip install ultralytics; weights download once)

Detector: YOLOv8m (Ultralytics, COCO-pretrained) at one fixed confidence threshold on every
scene in Project 2 Captures/Detector, in three versions plus stage variants of my pipeline:
  phone      the JPEG the phone wrote from the same shutter press
  my_isp     my full pipeline, learned raw denoiser
  raw_min    black level, shading, white balance, bilinear demosaic, and nothing else
The phone's JPEG is the agreement reference, not ground truth (there are no labels).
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
import p2_partA as A
import p2_partB as B

HERE = Path(__file__).resolve().parent
CHECKS = HERE / "project2_checks.json"
DET_DIR = HERE / "Project 2 Captures" / "Detector"
FIG = HERE / "figures"
THRESH = 0.5
IOU = 0.5
IMGSZ = 640                 # the model's training size; at 1280 a person filling the frame (IMG_1880) drops from 0.97 to 0.20
EXTRA_ROT = {"IMG_1759": 1, "IMG_1761": 1}      # shot with the phone sideways: np.rot90 k, after the EXIF flip
log = A.log


# ------------------------------------------------------------------- the learned stage, deployed
class OnnxRawDenoiser:
    """Packs a normalized RGGB mosaic, adds the noise-s.d. planes for this frame's ISO, runs the ONNX
    model with onnxruntime, unpacks. The noise model is Project 1's carried to the frame's sensor ISO
    (Part B), read noise interpolated between the dark-frame measurements."""

    def __init__(self, onnx_path, provider="CPUExecutionProvider"):
        import onnxruntime as ort
        so = ort.SessionOptions()
        if provider == "DmlExecutionProvider":            # DirectML requires both (onnxruntime docs)
            so.enable_mem_pattern = False
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=[provider])
        C = json.loads(CHECKS.read_text())
        nm = C["noise_model"]
        self.iso_pts = np.array([nm[k]["sensor_iso"] for k in sorted(nm, key=float)])
        self.rn_pts = np.array([nm[k]["read_noise_dark_dn"] for k in sorted(nm, key=float)])
        self.set_iso(50)

    def set_iso(self, iso, baseline_ev=0.0, span=isp.SAT_DN - 527.4):
        s_iso = iso / 2 ** baseline_ev
        self.K = B.P1_K * s_iso / 50
        self.rn = float(np.interp(np.log(s_iso), np.log(self.iso_pts), self.rn_pts))
        self.span = span
        return self

    def __call__(self, m):
        p = B.pack(m)
        x = B.model_input(p, self.K, self.rn, self.span)[None]
        y = self.sess.run(None, {"x": x})[0][0].astype(np.float64)
        return B.unpack(y)


def timed(fn, runs=10):
    fn()                                                     # warm-up, discarded
    ts = []
    for _ in range(runs):
        t = time.perf_counter(); fn(); ts.append((time.perf_counter() - t) * 1000)
    return [float(np.mean(ts)), float(np.std(ts, ddof=1))], ts


def gpu_name():
    """Display adapter name(s), for the report; None if it can't be read."""
    import platform, subprocess
    try:
        if platform.system() == "Windows":
            out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_VideoController).Name"],
                                 capture_output=True, text=True, timeout=20).stdout
        else:
            out = subprocess.run(["sh", "-c", "lspci | grep -i -E 'vga|3d|display' | cut -d: -f3"], capture_output=True, text=True, timeout=20).stdout
        names = [l.strip() for l in out.splitlines() if l.strip()]
        return "; ".join(names) or None
    except Exception:
        return None


def hardware():
    import os, platform
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Windows":
        try:
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            cpu = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip(); break
    except OSError:
        pass
    return f"{cpu}, {os.cpu_count()} logical cores, {platform.system()}"


def latency():
    import onnxruntime as ort
    ort_v = f"onnxruntime {ort.__version__}"
    onnx_path = HERE / "models" / "denoiser.onnx"
    den = OnnxRawDenoiser(onnx_path)
    hw = hardware()
    rows = []
    rng = np.random.default_rng(0)
    for h, w in ((512, 512), (1511, 2015)):
        x = rng.random((1, 8, h, w), dtype=np.float32) * 0.3
        ms, raw = timed(lambda: den.sess.run(None, {"x": x}))
        rows.append({"what": "learned denoiser (ONNX Runtime)", "size": f"{w} × {h} packed (4 planes)" + (" = one 12 MP frame" if h > 1000 else ""),
                     "hardware": hw, "runtime": ort_v, "ms": ms, "runs": raw})
        log(f"   ONNX CPU {w} × {h}: {ms[0]:.1f} ± {ms[1]:.1f} ms  ({ort_v})")
    gpu = [p for p in ort.get_available_providers() if p in ("CUDAExecutionProvider", "DmlExecutionProvider", "ROCMExecutionProvider")]
    gpu_row = None
    if gpu:
        g = OnnxRawDenoiser(onnx_path, gpu[0])
        x = rng.random((1, 8, 1511, 2015), dtype=np.float32) * 0.3
        diff = float(np.abs(g.sess.run(None, {"x": x})[0] - den.sess.run(None, {"x": x})[0]).max())
        ms, raw = timed(lambda: g.sess.run(None, {"x": x}))
        name = gpu_name()
        gpu_row = {"what": "learned denoiser (ONNX Runtime)", "size": "2015 × 1511 packed (4 planes) = one 12 MP frame",
                   "hardware": f"{gpu[0]} on {name}" if name else gpu[0], "runtime": ort_v, "ms": ms, "runs": raw, "max_abs_diff_vs_cpu": diff}
        rows.append(gpu_row)
        log(f"   ONNX {gpu[0]} 2015 × 1511: {ms[0]:.1f} ± {ms[1]:.1f} ms  ({name}); max |GPU − CPU| = {diff:.1e}")
    else:
        log(f"   no GPU execution provider in this onnxruntime build ({', '.join(ort.get_available_providers())})")
    # end to end, one full-resolution frame of the ISO 2500 burst
    dinfo, hot, dead = A.calibration_from_darks()
    raw = isp.read_raw(A.burst_files(2500)[0])
    cfa = raw["cfa"]
    m = isp.to_rggb(raw["mosaic"], cfa)
    flat_q = isp.flat_field_from_white(isp.read_raw(A.P1 / "Homework 4 Image Captures" / "LED" / "white.DNG"))
    cal = isp.Calib(black=A.rggb_black(dinfo[2500]["black_dn_per_site"], cfa, m.shape),
                    defect_mask=isp.to_rggb(hot[2500] | dead, cfa), shading_gain=isp.shading_gain_mosaic(flat_q, m.shape),
                    wb_gains=raw["as_shot_gains"], raw_denoiser=den.set_iso(2500, B.baseline_exposure(A.burst_files(2500)[0])))
    e2e = {}
    for label, st, runs in (("learned", isp.Stages(denoise="raw"), 3), ("nlm", isp.Stages(), 2)):
        stage_ms = []
        totals = []
        for k in range(runs + 1):
            times = {}
            t = time.perf_counter()
            isp.run_pipeline(m, cal, st, timer=lambda n, s: times.__setitem__(n, s * 1000))
            if k:                                              # first run discarded
                totals.append((time.perf_counter() - t) * 1000); stage_ms.append(times)
        names = list(stage_ms[0])
        per = {n: A.pm([s[n] for s in stage_ms]) if len(stage_ms) > 1 else [stage_ms[0][n], None] for n in names}
        tot = A.pm(totals) if len(totals) > 1 else [totals[0], None]
        slow = max(per, key=lambda n: per[n][0])
        e2e[label] = {"total_ms": tot, "stages_ms": per, "slowest": slow, "slowest_fraction": per[slow][0] / tot[0],
                      "size": f"{m.shape[1]} × {m.shape[0]}", "runs_kept": len(totals)}
        log(f"   end to end ({label} denoiser) {m.shape[1]} × {m.shape[0]}: {tot[0] / 1000:.1f} s; slowest {slow} "
            f"({per[slow][0] / tot[0]:.0%}); " + ", ".join(f"{n} {v[0]:.0f}" for n, v in per.items()))
    C = json.loads(CHECKS.read_text())
    C["latency"] = rows
    C["end_to_end"] = e2e
    C["latency_hardware"] = f"{hw}; {ort_v}"
    C["stage_times"] = [{"stage": n, "ms": v} for n, v in e2e["learned"]["stages_ms"].items()]
    CHECKS.write_text(json.dumps(C, indent=2))


# ------------------------------------------------------------------------------ detector
VARIANTS = {
    "my_isp": isp.Stages(denoise="raw"),
    "my_isp, NLM instead of learned": isp.Stages(),
    "my_isp, no denoising": isp.Stages(denoise="none"),
    "my_isp, no sharpening": isp.Stages(denoise="raw", sharpen=False),
    "my_isp, no tone curve": isp.Stages(denoise="raw", tone=False),
    "my_isp, no color matrix": isp.Stages(denoise="raw", ccm="none"),
}


def scene_versions(dng, den, flat_q, black_tile, hot_any):
    raw = isp.read_raw(dng)
    assert raw["lens"] == isp.LENS_ID, f"{dng.name}: wrong camera {raw['lens']}"
    cfa = raw["cfa"]
    m = isp.to_rggb(raw["mosaic"], cfa)
    tile = np.array([[black_tile[0], black_tile[1]], [black_tile[2], black_tile[3]]])
    black = isp.to_rggb(np.tile(tile, (m.shape[0] // 2 + 2, m.shape[1] // 2 + 2)), cfa)[:m.shape[0], :m.shape[1]]
    den.set_iso(raw["iso"], B.baseline_exposure(dng))
    cal = isp.Calib(black=black, defect_mask=isp.to_rggb(hot_any, cfa), shading_gain=isp.shading_gain_mosaic(flat_q, m.shape),
                    wb_gains=raw["as_shot_gains"], raw_denoiser=den)
    k = EXTRA_ROT.get(dng.stem, 0)
    def finish(img):
        """Orient, rotate, and keep only 8 bits (what the detector sees; a 12 MP float64 copy is 290 MB)."""
        return np.ascontiguousarray(np.rot90(isp.orient((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8), raw["flip"]), k))
    out = {}
    from PIL import Image, ImageOps
    jpg = np.asarray(ImageOps.exif_transpose(Image.open(dng.with_suffix(".JPG"))).convert("RGB"))
    out["phone"] = np.ascontiguousarray(np.rot90(jpg[1:-1, 1:-1], k))        # my outputs lose 1 px per side (RGGB alignment)
    out["raw_min"] = finish(isp.minimal_raw_path(m, cal))
    for name, st in VARIANTS.items():
        out[name] = finish(isp.run_pipeline(m, cal, st))
        import gc; gc.collect()
    meta = {"iso": raw["iso"], "exposure_s": raw["exposure_s"], "extra_rot90": k}
    return out, meta


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1]); x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def f1_against(dets, ref):
    """Greedy one-to-one matching by confidence: same class and IoU >= 0.5. Returns F1 (1 if both
    are empty) and the match count."""
    if not dets and not ref:
        return 1.0, 0
    used, match = set(), 0
    for d in sorted(dets, key=lambda d: -d["conf"]):
        best, bj = IOU, None
        for j, r in enumerate(ref):
            if j not in used and r["cls"] == d["cls"]:
                v = iou(d["box"], r["box"])
                if v >= best:
                    best, bj = v, j
        if bj is not None:
            used.add(bj); match += 1
    return 2 * match / (len(dets) + len(ref)), match


def boot_mean(vals, reps=2000, seed=513):
    vals = np.asarray([v for v in vals if v is not None and np.isfinite(v)], float)
    if len(vals) == 0:
        return None
    rng = np.random.default_rng(seed)
    b = vals[rng.integers(0, len(vals), (reps, len(vals)))].mean(axis=1)
    return [float(vals.mean()), float(b.std(ddof=1))]


def detector():
    from ultralytics import YOLO
    model = YOLO("yolov8m.pt")
    den = OnnxRawDenoiser(HERE / "models" / "denoiser.onnx")
    dinfo, hot, dead = A.calibration_from_darks()
    hot_any = dead.copy()
    for h in hot.values():
        hot_any |= h
    black_tile = list(dinfo[50]["black_dn_per_site"].values())
    flat_q = isp.flat_field_from_white(isp.read_raw(A.P1 / "Homework 4 Image Captures" / "LED" / "white.DNG"))
    scenes = sorted(p for p in DET_DIR.glob("*.DNG") if p.with_suffix(".JPG").exists())
    log(f"   {len(scenes)} scenes")
    per_scene, keep_imgs = [], {}
    for dng in scenes:
        t = time.perf_counter()
        versions, meta = scene_versions(dng, den, flat_q, black_tile, hot_any)
        dets = {}
        for v, img in versions.items():
            u8 = img[..., ::-1]                                                # Ultralytics takes BGR arrays
            r = model.predict(np.ascontiguousarray(u8), conf=THRESH, imgsz=IMGSZ, verbose=False)[0]
            dets[v] = [{"cls": model.names[int(c)], "conf": float(s), "box": [float(x) for x in b]}
                       for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy)]
        row = {"scene": dng.stem, **meta, "detections": dets}
        for v in versions:
            row.setdefault("f1_vs_phone", {})[v] = f1_against(dets[v], dets["phone"])[0]
        per_scene.append(row)
        log(f"   {dng.stem} ISO {meta['iso']:5d}: " + ", ".join(f"{v} {len(d)}" for v, d in dets.items() if not v.startswith("my_isp,"))
            + f"  F1 my_isp {row['f1_vs_phone']['my_isp']:.2f} raw_min {row['f1_vs_phone']['raw_min']:.2f}  ({time.perf_counter() - t:.0f} s)")
        if dng.stem in ("IMG_1762",) or (not keep_imgs and dng == scenes[-1]):
            keep_imgs = {"scene": dng.stem, "imgs": {v: versions[v] for v in ("phone", "my_isp", "raw_min")}, "dets": dets}
    summary = []
    for v in ["phone", "my_isp", "raw_min"] + [k for k in VARIANTS if k != "my_isp"]:
        confs = [np.mean([d["conf"] for d in r["detections"][v]]) for r in per_scene if r["detections"][v]]
        summary.append({"version": v, "objects": int(sum(len(r["detections"][v]) for r in per_scene)),
                        "mean_conf": boot_mean(confs),
                        "agreement": None if v == "phone" else boot_mean([r["f1_vs_phone"][v] for r in per_scene])})
    for s in summary:
        log(f"   {s['version']:32s} objects {s['objects']:4d}  mean conf {s['mean_conf']}  F1 vs phone {s['agreement']}")
    fig_detector(keep_imgs)
    C = json.loads(CHECKS.read_text())
    C["detector"] = summary
    import ultralytics
    C["detector_info"] = {"model": f"YOLOv8m (Ultralytics {ultralytics.__version__}, COCO-pretrained)", "threshold": THRESH, "input_size": IMGSZ, "n_scenes": len(scenes),
                          "agreement_metric": f"F1 at IoU {IOU}, same class",
                          "uncertainty": "bootstrap s.d. of the mean over scenes (2000 resamples)",
                          "mean_conf_definition": "mean over scenes of each scene's mean confidence (scenes with no detection left out)",
                          "extra_rotation": EXTRA_ROT}
    C["detector_scenes"] = per_scene
    CHECKS.write_text(json.dumps(C, indent=2))


def fig_detector(keep):
    if not keep:
        return
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.4))
    for ax, v in zip(axes, ("phone", "my_isp", "raw_min")):
        img = keep["imgs"][v]
        ax.imshow(img); ax.axis("off")
        for d in keep["dets"][v]:
            x0, y0, x1, y1 = d["box"]
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, color="yellow", lw=1.2))
            ax.text(x0, y0 - 8, f"{d['cls']} {d['conf']:.2f}", color="yellow", fontsize=6.5)
        ax.set_title({"phone": "phone JPEG", "my_isp": "my pipeline", "raw_min": "minimal raw path"}[v] + f" ({len(keep['dets'][v])})", fontsize=10)
    fig.suptitle(f"{keep['scene']}, detections at confidence ≥ {THRESH}", fontsize=10)
    fig.savefig(FIG / "p2_detector_examples.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    A.FLIP = isp.read_raw(A.burst_files(50)[0])["flip"]
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("latency", "all"):
        log("Latency"); latency()
    if what in ("detector", "all"):
        log("Detector"); detector()
