"""Two charts to show in the demo video, drawn from project2_checks.json (no new measurements).

    uv run python demo_figures.py

figures/p2_demo_denoise_scores.png   PSNR and LPIPS of tuned NLM vs the learned model, real held-out pairs
figures/p2_demo_ablation_costs.png   what removing or moving each stage costs, ISO 2500 burst (Table II)
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
C = json.loads((HERE / "project2_checks.json").read_text(encoding="utf-8"))
BLUE, ORANGE, GRAY, INK, INK2, GRID = "#257de0", "#f47230", "#9c9c9c", "#1f1f1f", "#5f5f5f", "#e6e6e6"
plt.rcParams.update({"font.size": 13, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlesize": 15, "axes.titleweight": "bold", "axes.titlecolor": INK})


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True); ax.tick_params(length=0)


def denoise_scores():
    ev = {(r["iso"], r["method"]): r for r in C["denoise_eval"] if "psnr_db" in r}
    isos = [50, 200, 2500]
    x = np.arange(3); w = 0.36
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, key, title, unit in ((a, "psnr_db", "PSNR: higher is better", "dB"), (b, "lpips", "LPIPS: lower is better", "")):
        for k, (m, lab, col) in enumerate((("NLM (VST, tuned)", "non-local means (tuned)", BLUE), ("learned", "learned denoiser", ORANGE))):
            v = np.array([ev[(i, m)][key][0] if ev[(i, m)].get(key) else np.nan for i in isos])
            e = np.array([ev[(i, m)][key][1] if ev[(i, m)].get(key) else 0 for i in isos])
            bars = ax.bar(x + (k - 0.5) * w, v, w * 0.94, color=col, label=lab, yerr=e, ecolor=INK2, capsize=3, error_kw={"lw": 1})
            for bx, bv, be in zip(bars, v, e):
                if np.isfinite(bv):                       # label above the error bar, so they never overlap
                    ax.annotate(f"{bv:.2f}" if key == "psnr_db" else f"{bv:.3f}", (bx.get_x() + bx.get_width() / 2, bv + be),
                                xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=11, color=INK)
        ax.set_xticks(x, [f"ISO {i}" for i in isos]); ax.set_title(title, loc="left"); style(ax)
        if key == "psnr_db":
            lo = min(ev[(i, m)]["psnr_db"][0] for i in isos for m in ("NLM (VST, tuned)", "learned"))
            ax.set_ylim(lo - 3, ax.get_ylim()[1] + 1); ax.set_ylabel("PSNR (dB)")
        else:
            ax.set_ylim(0, ax.get_ylim()[1] * 1.08); ax.set_ylabel("LPIPS")
    a.legend(frameon=False, loc="upper right")
    fig.text(0.01, 0.01, "Real held-out burst pairs, reference = mean of the other frames. Bars ± are s.d. over tiles (Table III).",
             color=INK2, fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(HERE / "figures" / "p2_demo_denoise_scores.png", dpi=150, facecolor="white")
    plt.close(fig)


def ablation_costs(iso="2500"):
    rows = C["ablation_by_iso"][iso][1:]
    rows = sorted(rows, key=lambda r: r["delta_db"][0])
    names = [r["change"] for r in rows]
    v = np.array([r["delta_db"][0] for r in rows]); e = np.array([r["delta_db"][1] for r in rows])
    fig, ax = plt.subplots(figsize=(13, 6.2))
    y = np.arange(len(rows))
    ax.barh(y, v, 0.7, color=[BLUE if d < 0 else ORANGE for d in v], xerr=e, ecolor=INK2, capsize=3, error_kw={"lw": 1})
    for yy, d, de in zip(y, v, e):                 # label past the end of the error bar
        lab = "0.00 dB" if abs(d) < 0.005 else f"{d:+.2f} dB".replace("-", "−")
        end = d - de if d < 0 else d + de
        ax.annotate(lab, (end, yy), xytext=(-6 if d < 0 else 6, 0), textcoords="offset points",
                    ha="right" if d < 0 else "left", va="center", fontsize=11, color=INK)
    ax.set_yticks(y, names); ax.axvline(0, color=INK2, lw=1)
    ax.set_xlim(min(v - e) - 3.2, max(v + e) + 2.2)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=1); ax.set_axisbelow(True); ax.tick_params(length=0)
    full = C["ablation_by_iso"][iso][0]["psnr_db"][0]
    ax.set_xlabel(f"PSNR change against the full pipeline ({full:.1f} dB), dB")
    ax.set_title(f"What each stage is worth: one change at a time, ISO {iso} burst", loc="left")
    fig.text(0.01, 0.01, "Negative = the change makes the image worse. Orange = removing the stage raises PSNR. ± paired bootstrap over tiles (Table II).",
             color=INK2, fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(HERE / "figures" / "p2_demo_ablation_costs.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    (HERE / "figures").mkdir(exist_ok=True)
    denoise_scores(); ablation_costs()
    print("wrote figures/p2_demo_denoise_scores.png and figures/p2_demo_ablation_costs.png")
