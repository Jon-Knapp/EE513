"""Demo: run the Project 2 ISP on one raw file, live, and show one stage before and after.

    uv run python demo.py "Project 2 Captures/Detector/IMG_1878.DNG"
    uv run python demo.py "Project 2 Captures/Detector/IMG_1878.DNG" --compare black_level
    uv run python demo.py <file> --compare white_balance --crop 0.5 0.5 0.25

Prints each stage and its time as the pipeline runs, writes to demo_out/:
    <name>_my_isp.jpg             my pipeline's output
    <name>_vs_phone.jpg           the phone's JPEG and mine, side by side
    <name>_compare_<stage>.jpg    one crop with that stage off (left) and on (right)
    <name>_highlight.jpg          the most clipped highlight, phone vs mine, with the white-balance gains
    <name>_ablation.jpg           with --ablation: the same crop with one stage removed or moved per panel
and opens them (Windows).

    uv run python demo.py "Project 2 Captures/Detector/IMG_1878.DNG" --ablation
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

import isp
import p2_partA as A
import p2_partB as B
import p2_partC as Cc

HERE = Path(__file__).resolve().parent
OUT = HERE / "demo_out"
COMPARE = {  # stage name -> (Stages with it off/wrong, label)
    "denoise": (isp.Stages(denoise="none"), "no denoising"),
    "black_level": (isp.Stages(denoise="raw", black_level=False), "black level not subtracted"),
    "white_balance": (isp.Stages(denoise="raw", wb="after_demosaic"), "white balance after demosaicing"),
    "sharpen": (isp.Stages(denoise="raw", sharpen=False), "no sharpening"),
    "shading": (isp.Stages(denoise="raw", shading=False), "no lens-shading correction"),
}


def to_u8(img, flip):
    return isp.orient((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8), flip)


def label(img, text):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    size = max(18, im.width // 30)
    try:
        font = ImageFont.truetype("arial.ttf", size)
    except OSError:
        font = ImageFont.load_default()
    d.rectangle([0, 0, im.width, int(size * 1.6)], fill=(0, 0, 0))
    d.text((size // 3, size // 4), text, fill=(255, 255, 255), font=font)
    return im


def side_by_side(a, b, gap=12):
    h = max(a.height, b.height)
    out = Image.new("RGB", (a.width + b.width + gap, h), "white")
    out.paste(a, (0, 0)); out.paste(b, (a.width + gap, 0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dng")
    ap.add_argument("--compare", default="denoise", choices=list(COMPARE))
    ap.add_argument("--crop", nargs=3, type=float, default=[0.5, 0.5, 0.3], metavar=("CX", "CY", "SIZE"),
                    help="crop center (fractions of width, height) and size (fraction of the short side)")
    ap.add_argument("--no-open", action="store_true")
    ap.add_argument("--ablation", action="store_true",
                    help="also write <name>_ablation.jpg: the same crop with one stage removed or moved per panel")
    args = ap.parse_args()
    dng = Path(args.dng)
    OUT.mkdir(exist_ok=True)

    raw = isp.read_raw(dng)
    print(f"{dng.name}: {raw['lens']}, ISO {raw['iso']}, 1/{1 / raw['exposure_s']:.0f} s, CFA {raw['cfa']}")
    assert raw["lens"] == isp.LENS_ID, "not the Project 1 camera"
    dinfo, hot, dead = A.calibration_from_darks()
    hot_any = dead.copy()
    for h in hot.values():
        hot_any |= h
    flat_q = isp.flat_field_from_white(isp.read_raw(A.P1 / "Homework 4 Image Captures" / "LED" / "white.DNG"))
    cfa = raw["cfa"]
    m = isp.to_rggb(raw["mosaic"], cfa)
    tile = list(dinfo[50]["black_dn_per_site"].values())
    black = isp.to_rggb(np.tile(np.array([[tile[0], tile[1]], [tile[2], tile[3]]]), (m.shape[0] // 2 + 2, m.shape[1] // 2 + 2)), cfa)[:m.shape[0], :m.shape[1]]
    den = Cc.OnnxRawDenoiser(HERE / "models" / "denoiser.onnx").set_iso(raw["iso"], B.baseline_exposure(dng))
    cal = isp.Calib(black=black, defect_mask=isp.to_rggb(hot_any, cfa), shading_gain=isp.shading_gain_mosaic(flat_q, m.shape),
                    wb_gains=raw["as_shot_gains"], raw_denoiser=den)
    print(f"calibration: black {np.mean(tile):.2f} DN (dark frames), saturation {isp.SAT_DN:.0f} DN, "
          f"white balance (as shot) R {cal.wb_gains[0]:.2f} B {cal.wb_gains[2]:.2f}, learned denoiser via ONNX\n")

    names = {"defects": "defective pixels", "black_level": "black level", "denoise_raw": "learned denoiser (ONNX)",
             "shading": "lens shading", "white_balance": "white balance", "demosaic": "demosaic (Malvar-He-Cutler)",
             "denoise": None, "color_matrix": "color matrix", "tone_and_encode": "tone curve + sRGB", "sharpen": "unsharp mask"}

    def show(stage, secs):
        if names.get(stage):
            print(f"  {names[stage]:30s} {secs * 1000:7.0f} ms", flush=True)

    t = time.perf_counter()
    out = isp.run_pipeline(m, cal, isp.Stages(denoise="raw"), timer=show)
    print(f"  {'total':30s} {(time.perf_counter() - t) * 1000:7.0f} ms  for {m.shape[1]} x {m.shape[0]}\n")
    mine = to_u8(out, raw["flip"])
    Image.fromarray(mine).save(OUT / f"{dng.stem}_my_isp.jpg", quality=92)

    jpg = dng.with_suffix(".JPG")
    if jpg.exists():
        phone = np.asarray(ImageOps.exif_transpose(Image.open(jpg)).convert("RGB"))[1:-1, 1:-1]
        w = 1600
        a = label(phone, "phone JPEG"); b = label(mine, "my pipeline")
        a = a.resize((w, int(a.height * w / a.width))); b = b.resize((w, int(b.height * w / b.width)))
        side_by_side(a, b).save(OUT / f"{dng.stem}_vs_phone.jpg", quality=90)

    st_off, what = COMPARE[args.compare]
    print(f"running again with {what} ...")
    off = to_u8(isp.run_pipeline(m, cal, st_off), raw["flip"])
    H, W = mine.shape[:2]
    s = int(args.crop[2] * min(H, W)); cx, cy = int(args.crop[0] * W), int(args.crop[1] * H)
    sl = (slice(max(0, cy - s // 2), cy + s // 2), slice(max(0, cx - s // 2), cx + s // 2))
    a = label(np.ascontiguousarray(off[sl]), what); b = label(np.ascontiguousarray(mine[sl]), "full pipeline")
    a = a.resize((900, 900), Image.NEAREST); b = b.resize((900, 900), Image.NEAREST)
    comp = OUT / f"{dng.stem}_compare_{args.compare}.jpg"
    side_by_side(a, b).save(comp, quality=92)
    written = [f"{dng.stem}_my_isp.jpg", f"{dng.stem}_vs_phone.jpg", comp.name]

    # --- the brightest highlight: where the raw clips, my output next to the phone's
    hl = highlight(m, raw, cal, mine, dng, jpg)
    if hl:
        written.append(hl.name)

    # --- the ablation, on the same crop
    to_open = [OUT / f"{dng.stem}_vs_phone.jpg", comp] + ([hl] if hl else [])
    if args.ablation:
        ab = ablation_grid(m, cal, raw, sl, dng)
        written.append(ab.name); to_open.append(ab)
    print(f"wrote {OUT.name}/: " + ", ".join(written))
    if not args.no_open and hasattr(os, "startfile"):
        for f in to_open:
            if f.exists():
                os.startfile(f)


def highlight(m, raw, cal, mine, dng, jpg, frac=0.16):
    """Crop around the densest patch of clipped raw sites, mine next to the phone's, with the gains that turn
    a clipped white pink: every channel stops at saturation, then white balance multiplies R and B by more
    than G."""
    clip = (m >= isp.SAT_DN).astype(np.float32)
    if clip.mean() < 1e-5 or not jpg.exists():
        return None
    import cv2
    dens = isp.orient(cv2.blur(clip, (151, 151)), raw["flip"])
    cy, cx = np.unravel_index(np.argmax(dens), dens.shape)
    H, W = mine.shape[:2]
    s = int(frac * min(H, W))
    y0, x0 = int(np.clip(cy - s // 2, 0, H - s)), int(np.clip(cx - s // 2, 0, W - s))
    sl = (slice(y0, y0 + s), slice(x0, x0 + s))
    phone = np.asarray(ImageOps.exif_transpose(Image.open(jpg)).convert("RGB"))[1:-1, 1:-1]
    g = cal.wb_gains
    print(f"highlight: {clip.mean() * 100:.2f}% of raw sites at saturation ({isp.SAT_DN:.0f} DN); "
          f"as-shot white balance from the DNG: R x{g[0]:.2f}, G x1.00, B x{g[2]:.2f}")
    a = label(np.ascontiguousarray(phone[sl]), "phone JPEG"); b = label(np.ascontiguousarray(mine[sl]), f"mine: clipped white x (R {g[0]:.2f}, G 1, B {g[2]:.2f})")
    a = a.resize((900, 900)); b = b.resize((900, 900))
    out = OUT / f"{dng.stem}_highlight.jpg"
    side_by_side(a, b).save(out, quality=92)
    return out


ABLATION = [  # (label, Stages, row name in project2_checks.json's ablation table)
    ("full pipeline", isp.Stages(denoise="raw"), None),
    ("black level not subtracted", isp.Stages(denoise="raw", black_level=False), "Black level not subtracted"),
    ("white balance after demosaicing", isp.Stages(denoise="raw", wb="after_demosaic"), "White balance after demosaicing"),
    ("bilinear instead of MHC", isp.Stages(denoise="raw", demosaic="bilinear"), "Bilinear instead of MHC"),
    ("no denoising", isp.Stages(denoise="none"), "No denoising"),
    ("no sharpening", isp.Stages(denoise="raw", sharpen=False), "No sharpening"),
]


def ablation_grid(m, cal, raw, sl, dng, iso="2500", tile=600):
    """The same crop through the pipeline with one change per panel, each labelled with what that change cost
    on the ISO 2500 test burst (Table II), where a ground truth exists. This scene has none: the panels show
    what each change looks like, the numbers come from the burst."""
    import json
    costs = {}
    chk = HERE / "project2_checks.json"
    if chk.exists():
        costs = {r["change"]: r["delta_db"][0] for r in json.loads(chk.read_text(encoding="utf-8")).get("ablation_by_iso", {}).get(iso, [])}
    panels = []
    for lab, st, key in ABLATION:
        print(f"  ablation panel: {lab}")
        img = to_u8(isp.run_pipeline(m, cal, st), raw["flip"])[sl]
        txt = lab + (f"  ({costs[key]:+.1f} dB at ISO {iso})".replace("-", "\u2212") if key in costs else "")
        panels.append(label(np.ascontiguousarray(img), txt).resize((tile, tile), Image.NEAREST))
    cols, gap = 3, 10
    rows = (len(panels) + cols - 1) // cols
    grid = Image.new("RGB", (cols * tile + (cols - 1) * gap, rows * tile + (rows - 1) * gap), "white")
    for k, p in enumerate(panels):
        grid.paste(p, ((k % cols) * (tile + gap), (k // cols) * (tile + gap)))
    out = OUT / f"{dng.stem}_ablation.jpg"
    grid.save(out, quality=92)
    return out


if __name__ == "__main__":
    sys.exit(main())
