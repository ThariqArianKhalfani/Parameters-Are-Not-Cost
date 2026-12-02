# -*- coding: utf-8 -*-
"""Gambar untuk halaman 'Hasil terbaik' (README 26.21): CIFAR-100, latensi batch-1 (RTX 5060, FP16, CUDA graph) lawan akurasi uji.
Hanya membaca berkas hasil; tidak menyentuh GPU. Keluaran: results/figures/best_c100_latency.png"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

sys.path.insert(0, str(Path(__file__).parent))
import make_big_figs as M  # noqa: E402
import analyze_infer_frontier as F  # noqa: E402


def main():
    base = F.collect("cifar100")
    extra = F.extra_pipeline("cifar100")
    fig, ax = plt.subplots(figsize=(6.6, 3.7))
    M.style(ax, "Latensi inferensi, batch 1 (ms, skala log; semakin ke kiri semakin cepat)")
    ax.set_ylabel("Akurasi uji CIFAR-100 (%)")
    res = [p for p in base if p["name"].startswith("ResNet-") and not p["ours"]]
    for p in res:
        ax.scatter([p["lat"]], [p["acc"]], marker="s", s=34, color=M.C_RES, edgecolors=M.SURF, linewidths=0.8, zorder=5)
    ax.plot([p["lat"] for p in res], [p["acc"] for p in res], color=M.C_RES, lw=1.0, alpha=0.5, zorder=3)
    small = [p for p in base if p["ours"] and p["grup"].startswith("G2")]
    ax.scatter([p["lat"] for p in small], [p["acc"] for p in small], marker="o", s=26, facecolors=M.SURF, edgecolors=M.C_OURS, linewidths=1.2, alpha=0.85, zorder=5)
    tiny0 = next(p for p in base if p["name"].startswith("ResNet-tiny (R0)"))
    tinyf = next(p for p in extra if p["name"].startswith("ResNet-tiny final"))
    ecn0 = next(p for p in base if p["name"].startswith("ECN blok 6 64/3/4"))
    k2 = next((p for p in extra if "K2" in p["name"]), None)
    ax.scatter([tiny0["lat"]], [tiny0["acc"]], marker="o", s=60, facecolors=M.SURF, edgecolors=M.C_OURS, linewidths=1.8, zorder=6)
    ax.scatter([tinyf["lat"]], [tinyf["acc"]], marker="o", s=64, color=M.C_OURS, edgecolors=M.SURF, linewidths=0.9, zorder=7)
    ax.annotate("", xy=(tinyf["lat"], tinyf["acc"] - 0.25), xytext=(tiny0["lat"], tiny0["acc"] + 0.25), arrowprops=dict(arrowstyle="-|>", color=M.C_OURS, lw=1.1), zorder=6)
    ax.scatter([ecn0["lat"]], [ecn0["acc"]], marker="s", s=56, facecolors=M.SURF, edgecolors=M.C_ECN, linewidths=1.7, zorder=6)
    ax.scatter([ecn0["lat"]], [76.80], marker="^", s=50, color=M.C_ECN, edgecolors=M.SURF, linewidths=0.9, zorder=6)
    ax.scatter([ecn0["lat"]], [78.99], marker="^", s=50, facecolors=M.SURF, edgecolors=M.C_ECN, linewidths=1.4, zorder=6)
    if k2:
        ax.scatter([k2["lat"]], [k2["acc"]], marker="*", s=150, color=M.C_ECN, edgecolors=M.SURF, linewidths=0.9, zorder=8)
        ax.annotate("", xy=(k2["lat"], k2["acc"] - 0.45), xytext=(ecn0["lat"], ecn0["acc"] + 0.35), arrowprops=dict(arrowstyle="-|>", color=M.C_ECN, lw=1.1), zorder=6)
    k3 = [q for q in extra if "K3" in q["name"]]
    for q in k3:
        ax.scatter([q["lat"]], [q["acc"]], marker="*", s=95, color=M.C_ECN, edgecolors=M.SURF, linewidths=0.8, zorder=8)
        ax.text(q["lat"] * 0.83, q["acc"] + 0.95, f"ECN {round(q['params'] / 1000)} rb + resep akhir {M.idn(q['acc'])} (n={q['n']})", ha="center", va="bottom", color=M.C_ECN, fontsize=6.8, fontweight="bold", zorder=9)
    kw = dict(fontsize=7.0, color=M.INK2, zorder=9)
    ax.text(tiny0["lat"] * 0.93, tiny0["acc"] - 0.6, f"ResNet-tiny, resep dasar {M.idn(tiny0['acc'])}", ha="right", va="top", **kw)
    ax.text(tinyf["lat"] * 0.93, tinyf["acc"] + 0.15, f"ResNet-tiny + resep akhir {M.idn(tinyf['acc'])} (n={tinyf['n']})", ha="right", va="bottom", color=M.C_OURS, fontsize=7.0, fontweight="bold", zorder=9)
    ax.text(ecn0["lat"] * 1.08, ecn0["acc"], f"ECN publik, resep dasar {M.idn(ecn0['acc'])}", ha="left", va="center", **kw)
    ax.text(ecn0["lat"] * 1.08, 76.0, "klaim ECN 500 epoch 76,80", ha="left", va="center", **kw)
    ax.text(ecn0["lat"] * 1.08, 79.2, "klaim ECN 2000 epoch 78,99", ha="left", va="center", **kw)
    if k2:
        ax.text(ecn0["lat"] * 1.08, 77.6, f"ECN + resep akhir {M.idn(k2['acc'])} (n={k2['n']})", ha="left", va="center", color=M.C_ECN, fontsize=7.0, fontweight="bold", zorder=9)
    ax.text(res[0]["lat"] * 0.96, res[0]["acc"] - 1.0, "ResNet He et al. (kami latih ulang)", ha="center", va="top", color=M.C_RES, fontsize=7.0, zorder=9)
    ax.text(0.047, 52.0, "model kami, 1 seed (G2)", ha="left", va="bottom", color=M.C_OURS, fontsize=6.8, zorder=9)
    ax.set_xlim(0.04, 3.4)
    ax.set_ylim(46, 80.5)
    ax.xaxis.set_major_locator(FixedLocator([0.05, 0.1, 0.2, 0.5, 1.0]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    ax.xaxis.set_minor_locator(NullLocator())
    fig.subplots_adjust(left=0.085, right=0.985, top=0.975, bottom=0.14)
    out = M.FIG / "best_c100_latency.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("selesai:", out)
    print("ResNet-tiny final", tinyf["acc"], tinyf["lat"], "| ECN dasar", ecn0["acc"], ecn0["lat"], "| K2", None if not k2 else (k2["acc"], k2["n"]))


if __name__ == "__main__":
    main()
