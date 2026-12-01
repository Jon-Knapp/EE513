"""Project 2, beyond the specification: the learned denoiser quantized to 8 bits.

    python p2_quant.py              (after p2_partB.py; a few minutes)
    python p2_quant.py --lpips      (adds LPIPS, as in Part B)

Static INT8 quantization with onnxruntime (QDQ format, per-channel weights, MinMax calibration on
real frames from the TRAINING strip of each burst, never the held-out strip). Two variants:
  int8 full      every convolution and the residual subtraction in 8 bits
  int8 inner     the first and last convolutions and the subtraction stay float, so the input and
                 output keep full precision; only the five inner layers are 8-bit
Each is scored on the same real held-out pairs as Part B, paired against the float model, and timed
on the CPU like Part C. Writes the "quantization" section of project2_checks.json.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

import isp
import p2_partA as A
import p2_partB as B

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"
CHECKS = HERE / "project2_checks.json"
log = A.log


class TrainStripReader(CalibrationDataReader):
    """Real noisy 256 x 256 crops (with their noise-s.d. planes) from the left, training strip of each burst."""

    def __init__(self, pairs, models, n_per_iso=6, size=256, seed=7):
        rng = np.random.default_rng(seed)
        self.items = []
        for iso, (ref, noisy, _, valid, meta, span) in pairs.items():
            Nl = B.strip(noisy, True)
            _, h, w = Nl.shape
            for _ in range(n_per_iso):
                y, x = rng.integers(0, h - size), rng.integers(0, w - size)
                crop = Nl[:, y:y + size, x:x + size]
                self.items.append({"x": B.model_input(crop, models[iso]["K"], models[iso]["rn"], span)[None]})
        self.it = iter(self.items)

    def get_next(self):
        return next(self.it, None)

    def rewind(self):
        self.it = iter(self.items)


def input_scale(path):
    """Step of the 8-bit grid the network's input is rounded to (fraction of full scale), or None if the
    input stays float."""
    from onnx import numpy_helper
    m = onnx.load(str(path))
    init = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    for n in m.graph.node:
        if n.op_type == "QuantizeLinear" and n.input[0] == "x":
            return float(init[n.input[1]])
    return None


def quantize(pairs, models):
    src = MODELS / "denoiser.onnx"
    pre = MODELS / "denoiser_pre.onnx"
    quant_pre_process(str(src), str(pre))                      # shape inference + folding, as onnxruntime recommends
    names = [n.name for n in onnx.load(str(pre)).graph.node]
    convs = [n for n in names if "conv" in n.lower()]
    subs = [n for n in names if n.lower().startswith("node_sub") or n.lower().endswith("sub")]
    out = {}
    for tag, exclude in (("int8_full", []), ("int8_inner", [convs[0], convs[-1], *subs])):
        dst = MODELS / f"denoiser_{tag}.onnx"
        quantize_static(str(pre), str(dst), TrainStripReader(pairs, models), quant_format=QuantFormat.QDQ,
                        per_channel=True, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                        nodes_to_exclude=exclude, extra_options={"ActivationSymmetric": False})
        out[tag] = {"file": dst.name, "bytes": dst.stat().st_size, "excluded_nodes": exclude, "input_scale": input_scale(dst)}
        log(f"   {dst.name}: {dst.stat().st_size / 1024:.0f} kB" + (f" (float kept: {', '.join(exclude)})" if exclude else ""))
    fbytes = src.stat().st_size + (src.with_suffix(".onnx.data").stat().st_size if src.with_suffix(".onnx.data").exists() else 0)
    out["float"] = {"file": src.name, "bytes": fbytes}
    pre.unlink(missing_ok=True)
    return out


def session(path, provider="CPUExecutionProvider"):
    so = ort.SessionOptions()
    if provider == "DmlExecutionProvider":
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(path), sess_options=so, providers=[provider])


def timed(fn, runs=10):
    fn()
    ts = []
    for _ in range(runs):
        t = time.perf_counter(); fn(); ts.append((time.perf_counter() - t) * 1000)
    return [float(np.mean(ts)), float(np.std(ts, ddof=1))], ts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lpips", action="store_true")
    args = ap.parse_args()
    A.FLIP = isp.read_raw(A.burst_files(50)[0])["flip"]
    C = json.loads(CHECKS.read_text())
    dinfo, hot, dead = A.calibration_from_darks()
    pairs = {iso: B.burst_pair(iso, dinfo, hot, dead) for iso in B.ISOS}
    nm = C["noise_model"]
    models = {iso: {"K": nm[str(iso)]["K_carried_dn_per_e"][0], "rn": nm[str(iso)]["read_noise_dark_dn"], "span": pairs[iso][5]}
              for iso in B.ISOS}

    log("1. Static INT8 quantization (calibration: real frames from the training strips)")
    files = quantize(pairs, models)
    sess = {"float": session(MODELS / "denoiser.onnx"),
            "int8_full": session(MODELS / "denoiser_int8_full.onnx"),
            "int8_inner": session(MODELS / "denoiser_int8_inner.onnx")}

    log("2. Quality on the real held-out pairs (same strip, tiles and mask as Part B)")
    rows = []
    for iso in B.ISOS:
        ref, noisy, _, valid, meta, span = pairs[iso]
        R, Nz, V = B.strip(ref, False), B.strip(noisy, False), B.strip(valid, False)
        x = B.model_input(Nz, models[iso]["K"], models[iso]["rn"], span)[None]
        ests = {k: s.run(None, {"x": x})[0][0].astype(np.float64) for k, s in sess.items()}
        names = list(ests)
        sc = {k: B.score(v, R, V) for k, v in ests.items()}
        vals, sds, boots = isp.bootstrap_psnr([sc[k][0] for k in names], sc["float"][1])
        gains = np.array(meta["as_shot_gains"])
        gain = isp.auto_exposure(isp.apply_matrix(B.packed_rgb(R) * gains, isp.camera_to_srgb_matrix()))
        lp = B.lpips_tiles(ests, R, V, gains, gain) if args.lpips else None
        for k, name in enumerate(names):
            d = boots[k] - boots[0]
            row = {"iso": iso, "model": name, "psnr_db": [float(vals[k]), float(sds[k])],
                   "minus_float_db": [float(vals[k] - vals[0]), float(d.std(ddof=1))],
                   "max_abs_diff_vs_float": float(np.abs(ests[name] - ests["float"]).max()),
                   "ssim": A.pm(sc[name][2]), "lpips": (lp or {}).get(name)}
            rows.append(row)
            log(f"   ISO {iso:4d} {name:11s} PSNR {vals[k]:6.2f} ± {sds[k]:.2f}  vs float {vals[k] - vals[0]:+6.3f} ± {d.std(ddof=1):.3f}"
                f"  SSIM {row['ssim'][0]:.4f}" + (f"  LPIPS {row['lpips'][0]:.4f}" if row["lpips"] else "")
                + f"  max |Δ| {row['max_abs_diff_vs_float']:.2e}")

    log("3. CPU latency, one 12 MP frame (2015 x 1511 packed), 10 runs after a warm-up")
    paths = {k: s._model_path for k, s in sess.items()}
    del sess, pairs, ests, sc
    import gc; gc.collect()
    rng = np.random.default_rng(0)
    xf = (rng.random((1, 8, 1511, 2015), dtype=np.float32) * 0.3)
    lat = {}
    for k, p in paths.items():                       # one session at a time, to keep memory down
        s = session(p)
        ms, raw = timed(lambda: s.run(None, {"x": xf}))
        lat[k] = {"ms": ms, "runs": raw}
        log(f"   {k:11s} {ms[0]:7.1f} ± {ms[1]:.1f} ms")
        del s; gc.collect()
    for k in ("int8_full", "int8_inner"):
        f, q = lat["float"]["ms"], lat[k]["ms"]
        lat[k]["speedup"] = [f[0] / q[0], f[0] / q[0] * np.hypot(f[1] / f[0], q[1] / q[0])]
    from p2_partC import hardware
    C = json.loads(CHECKS.read_text())
    C["quantization"] = {"method": "onnxruntime quantize_static, QDQ, per-channel INT8 weights, INT8 activations (asymmetric), "
                                   "MinMax calibration on 18 real 256 x 256 crops (6 per ISO) from the training strips",
                         "onnxruntime": ort.__version__, "hardware": hardware(), "files": files, "quality": rows, "latency_cpu": lat}
    CHECKS.write_text(json.dumps(C, indent=2))
    log("wrote the quantization section of project2_checks.json")


if __name__ == "__main__":
    sys.exit(main())
