# EE 513: Intro to Image Processing

Portland State University, Fall 2026. Jon Knapp.

Projects 1 and 2 use one camera, the iPhone 16 Pro Max main (1×) camera, from its Bayer raw DNGs.
Project 1 measures the camera. Project 2 uses those measurements to build its image signal
processor. Each project has its own README with results, method and reproduction steps.

| Project | What it does | Report | Details |
|---|---|---|---|
| [**1. Characterize Your Camera**](Project%201) | Geometry, sharpness (MTF), noise, dynamic range and color of the camera, each with an uncertainty; the 0.5× ultra-wide's geometry as an extension | [notebook](Project%201/Project%201%20Report%20IEEE.ipynb), [PDF](Project%201/Project%201%20Report%20IEEEv7.pdf) | [`Project 1/README.md`](Project%201/README.md) |
| [**2. An Image Signal Processor From Raw**](Project%202) | A raw-to-display pipeline driven by Project 1's constants, a learned denoiser trained on the measured noise model and deployed through ONNX, stage ablations, and an object-detector comparison | [notebook](Project%202/Project%202%20Report%20IEEE.ipynb), [PDF](Project%202/Project_2_Report_IEEE.pdf), [demo video](https://youtu.be/nVpjgJC9rr0) | [`Project 2/README.md`](Project%202/README.md) |
| **3. An Applied Imaging System** | In progress: checking circuit-board assembly from a photograph. So far, the proposal and the KiCad test boards | — | [`Project 3/`](Project%203) |

## Headline results

**Project 1** (main camera, ISO 50 where it matters):
- Focal length: 2901.8 ± 4.6 px.
- Conversion gain: 0.246 ± 0.021 DN/e⁻.
- Read noise: 6.9 ± 0.6 e⁻.
- Dynamic range: 11.04 ± 0.06 stops.
- Mean color error: ΔE00 12.35 → 3.06 after the color matrix.

**Project 2:**
- **Demosaicing:** Malvar–He–Cutler does not beat bilinear on this scene (−0.11 ± 0.17 dB against a 32-frame reference).
- **Ablation:** skipping the black level costs 17–18 dB.
- **Learned denoiser:** trained only on synthetic noise, it loses to tuned non-local means on real noise by 0.2–1.1 dB of PSNR, but has lower LPIPS at ISO 50 and 200.
- **Speed:** 717 ms per 12 MP frame on the CPU and 34.5 ms on the GPU. INT8 quantization makes the CPU path 1.57× faster for 0.2–0.4 dB.

## Setup

Requires [uv](https://docs.astral.sh/uv/). From the repository root:

```bash
uv sync                    # Project 1 environment
uv sync --group learning   # adds PyTorch and ONNX Runtime for Project 2
```

Project 2 also needs `uv pip install ultralytics colour-demosaicing` (see its README). Raw captures
are not in git (`*.DNG` is ignored). Project 1's and Project 2's are on the
[Releases](https://github.com/Jon-Knapp/EE513/releases) page, and each project's README says where
its captures go.

## Repository layout

```
Project 1/          camera characterization: report, results.json, reproduce.py, tests, Homeworks 1–4
Project 2/          image signal processor: report, results2.json, reproduce.py, tests, Homeworks 5–7
Project 3/          applied imaging system (in progress): proposal, KiCad test boards
pyproject.toml, uv.lock    course environment (uv)
psu_imaging.py             course helper module
```

## AI use

Claude (Anthropic) wrote most of the analysis code, the tests and these READMEs, and drafted the
reports, under my direction and review. Each report's decisions-and-verification statement
describes what was checked and how.

## License

See [LICENSE](LICENSE).
