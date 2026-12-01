# Project 2: An image signal processor from raw for the iPhone 16 Pro Max main camera

EE 513 (Intro to Image Processing), Portland State University, Fall 2026.
Back to the [repository overview](../README.md).

**The problem.** A phone turns every raw frame into a picture fast enough to record 4K video at
120 frames/s, through a pipeline tuned by a large team. This project builds that pipeline from scratch for the camera I
characterized in Project 1. It uses that project's measured constants and measures what each stage
contributes against ground truth from the camera itself. A learned denoiser, trained only on
synthetic noise from the measured noise model, replaces the classical one. The project then checks
whether any of it helps an object detector.

The report is [`Project 2 Report IEEE.ipynb`](Project%202%20Report%20IEEE.ipynb)
(PDF: [`Project_2_Report_IEEE.pdf`](Project_2_Report_IEEE.pdf)), and the demo video is
https://youtu.be/nVpjgJC9rr0. Every number in the report comes from `project2_checks.json` and
[`results2.json`](results2.json), which the scripts below write.

## Method

| Stage | What | Constant from |
|---|---|---|
| Black level, saturation | per-site dark-frame mean (527.44 DN), clip at 3940 DN | Project 2 dark frames, Project 1 |
| Defective pixels | > 8 robust s.d. above the plane in 8 dark frames, or dead in the white sheet; same-color median | Project 2 dark frames |
| Lens shading | per Bayer channel, smoothed white sheet | Project 1 (HW4 LED white sheet) |
| White balance | in the mosaic, before demosaicing, as-shot neutral | DNG |
| Demosaic | bilinear and Malvar–He–Cutler, from scratch (Homework 5) | — |
| Denoise | non-local means, or the learned model in the packed raw domain | Project 1 noise model |
| Color | Project 1 matrix → XYZ D50 → linear sRGB (Bradford) | Project 1 (HW4) |
| Tone, encode, sharpen | extended Reinhard, sRGB, unsharp mask | — |

**Ground truth.**
- *Denoising:* the aligned mean of a static burst (32 frames at ISO 50, 16 at ISO 200 and at ISO 2500), with the test frame left out of its own reference.
- *Demosaicing:* the 2 × 2 quarter-resolution image of that mean, re-mosaicked.

## Results

| Quantity | Value |
|---|---|
| Demosaic PSNR, ISO 50 32-frame reference | bilinear 41.84 ± 1.04 dB, MHC 41.73 ± 1.02 dB (MHC − bilinear −0.11 ± 0.17) |
| MHC − bilinear at zero reference noise (regression) | −0.14 ± 0.07 dB |
| Ablation, ISO 2500: no black level / no shading / WB after demosaic | −17.2 / −13.0 / −2.7 dB |
| Ablation: no sharpening | +1.2 dB (sharpening lowers PSNR) |
| Denoising, ISO 2500 real pair: noisy / NLM (VST, tuned) / learned | 38.91 / 45.84 / 44.80 dB |
| Learned − NLM on *synthetic* noise, ISO 50 / 200 / 2500 | +1.10 / −0.24 / −0.70 dB |
| ONNX learned stage, one 12 MP frame: Ryzen 7 5800X CPU / RX 7900 XT GPU (DirectML) | 717 ± 9 ms / 34.5 ± 0.3 ms |
| Full pipeline, one 12 MP frame (learned / NLM denoiser), same CPU | 4.4 s / 13.2 s |
| INT8 quantized denoiser (beyond the spec): PSNR cost vs float at ISO 50 / 200 / 2500 | 0.40 / 0.25 / 0.17 dB (0.20 / 0.17 / 0.11 with float first and last layers); 1.57× faster on the CPU, 215 kB → 70 kB |

See `results2.json` for every value with its uncertainty, and the report for the detector results.

## Reproduce (one command)

Requires [uv](https://docs.astral.sh/uv/) and the raw captures (next section). From the repository root:

```
uv sync --group learning
uv pip install ultralytics colour-demosaicing   # detector (Part C) and one cross-check test; not in the lock file
cd "Project 2"
uv run python reproduce.py          # tests, Part A, B (training), diagnosis, C, results2.json
uv run python reproduce.py --fast   # reuse models/denoiser_seed*.pt instead of training
```

## Raw data

The DNGs are not in git (`*.DNG` is in `.gitignore`). They are on this repository's
[Project 2 Captures release](https://github.com/Jon-Knapp/EE513/releases/tag/project2-data):

- `Project2-captures.zip` (1.13 GB, 108 files): the three bursts, the dark frames, and the 10
  detector scenes as DNG plus the phone's JPEG. Everything the default run needs.
- `Project2-generated.zip` (226 MB, optional): the aligned-burst and dark-frame cache that
  `p2_partA.py` otherwise rebuilds, `demo.py`'s output for IMG_1878, and the full-resolution
  ISO 50 rendering.

Unzip both into `Project 2/` (on Windows, remove the extra folder name that "Extract All" suggests),
so that these folders exist:

```
Project 2/Project 2 Captures/Bursts/ISO 50/      32 frames, 1/15 s (IMG_1368-1399), a static textbook cover
Project 2/Project 2 Captures/Bursts/ISO 200/     16 frames, 1/60 s (IMG_1325-1340), same scene
Project 2/Project 2 Captures/Bursts/ISO 2500/    16 frames, 1/125 s (IMG_1292-1307), same scene
Project 2/Project 2 Captures/Dark Frames/        24 frames, 8 at each burst's ISO and shutter speed
Project 2/Project 2 Captures/Detector/           10 scenes, ISO 125-12500, DNG + JPEG from one shutter press
Project 2/cache/, Project 2/demo_out/            from Project2-generated.zip (optional)
```

The lens-shading and dead-pixel steps also read the Project 1 LED white sheet,
`Project 1/Homework 4 Image Captures/LED/white.DNG`, which is in `homework-captures.zip` on the
[Homework Captures release](https://github.com/Jon-Knapp/EE513/releases/tag/captures-homework)
(see the [Project 1 README](../Project%201/README.md#raw-data)). All captures are Bayer DNGs from
ProCamera 27.0.1 on the main camera, every file passes the course's `lens_id` same-camera check,
and the SHA-256 of each zip is on its release page.

## Files

| File | Does |
|---|---|
| `isp.py` | every pipeline stage, metrics, burst alignment |
| `p2_partA.py` | averaged bursts, demosaicing scores, stage ablation, Figs. 1–2 |
| `p2_partB.py` | noise model check, synthetic training, real held-out evaluation, ONNX export |
| `p2_partB_diag.py` | synthetic-against-real diagnosis, failure crops (Fig. 3) |
| `p2_partC.py` | ONNX latency, end-to-end timing, detector comparison (Fig. 4) |
| `p2_quant.py` | INT8 quantization of the ONNX denoiser: quality on the held-out pairs and CPU latency |
| `make_results2.py` | `results2.json` from `project2_checks.json` |
| `fill_report.py` | wrote the measured numbers into the first draft of the report; the submitted report was edited after it, so rerunning it would undo those edits |
| `demo.py` | runs the pipeline on one DNG with live stage timings and a before/after of one stage (the demo video) |
| `tests/` | 28 known-answer tests (`pytest -q tests`) |
