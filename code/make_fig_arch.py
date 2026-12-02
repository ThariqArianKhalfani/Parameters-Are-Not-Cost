# -*- coding: utf-8 -*-
"""Figura de arquitetura do PLS-Net para a versao condensada do manuscrito (README 30.158). Dimensoes e estrutura conferidas com models_extra.PLSNet/_SharedRes; nenhum resultado experimental e desenhado.
Grava results/figures_pls/<lang>/fig0_arquitetura.png. Uso (em code/): FIG_LANG=en python make_fig_arch.py"""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from figs_common import C_PLS, INK, INK2, L, SURF, save
from models_extra import PLS_VARIANTS

v = PLS_VARIANTS[2028]
assert v["share"] == 3 and v["kind"] == "ir" and tuple(v["c"]) == (16, 40, 80) and v["n1"] == 1
fig, ax = plt.subplots(figsize=(10.6, 3.7))
ax.set_xlim(0, 106)
ax.set_ylim(0, 37)
ax.axis("off")
GRAY, EDGE = "#ecebe7", "#8f8e88"


def box(x, w, h, title, sub, fc=GRAY, ec=EDGE, tc=INK, lw=1.0):
    y = 21 - h / 2
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, 21 + 1.6, title, ha="center", va="center", fontsize=7.8, color=tc, fontweight="bold")
    ax.text(x + w / 2, 21 - 2.6, sub, ha="center", va="center", fontsize=7.0, color=tc)
    return x + w


def arrow(x0, x1):
    ax.add_patch(FancyArrowPatch((x0 + 0.35, 21), (x1 - 0.35, 21), arrowstyle="-|>", mutation_scale=8, color=INK2, lw=0.9))


e = box(1, 11, 17, L("Stem", "Stem"), "3×3 conv\n$c_1$")
arrow(e, e + 2.6)
e = box(e + 2.6, 12.5, 17, L("Tahap 1", "Stage 1"), L("$n_1$ blok\nresidual, $c_1$", "$n_1$ residual\nblocks, $c_1$"))
arrow(e, e + 2.6)
e = box(e + 2.6, 12.5, 12.5, L("Turun", "Downsample"), "block, /2\n$c_2$")
arrow(e, e + 2.6)
e = box(e + 2.6, 12.5, 9.5, L("Turun", "Downsample"), "conv, /2\n$c_3$")
arrow(e, e + 2.6)
x_sh = e + 2.6
e = box(x_sh, 19, 11.5, L("Blok BERBAGI ×3", "SHARED block ×3"), L("satu set bobot;\nBN per iterasi", "one set of weights;\nBN per iteration"), fc=C_PLS, ec=C_PLS, tc="white", lw=1.2)
ax.add_patch(FancyArrowPatch((x_sh + 14.5, 27.0), (x_sh + 4.5, 27.0), connectionstyle="arc3,rad=0.55", arrowstyle="-|>", mutation_scale=9, color=C_PLS, lw=1.5))
arrow(e, e + 2.6)
box(e + 2.6, 10.5, 9.5, "GAP", L("+ linear", "+ linear"))
for x, w, r in ((1, 11, "32×32"), (14.6, 12.5, "32×32"), (29.7, 12.5, "16×16"), (44.8, 12.5, "8×8"), (x_sh, 19, "8×8")):
    ax.text(x + w / 2, 10.2, r, ha="center", va="center", fontsize=8, color=INK2, fontweight="bold" if x == x_sh else "normal")
ax.text(1, 34.8, L("PLS-Net: pengulangan hanya di resolusi terendah (contoh ukuran untuk masukan 32×32; 7×7 untuk 28×28)", "PLS-Net: repetition only at the lowest resolution (sizes for 32×32 inputs; 7×7 for 28×28 inputs)"), fontsize=9.2, color=INK, fontweight="bold", ha="left")
# comparacao de ativacoes por iteracao (mesmo numero de canais): 32x32 = 16 unidades, 8x8 = 1 unidade
ax.text(1, 5.4, L("Aktivasi yang ditulis tiap iterasi (kanal sama):", "Activations written per iteration (same channels):"), fontsize=8, color=INK, ha="left", va="center")
for k in range(16):
    ax.add_patch(Rectangle((36 + k * 1.75, 4.4), 1.45, 2.0, fc="#b9b8b2", ec=SURF, lw=0.6))
ax.text(65.2, 5.4, L("di 32×32: 16", "at 32×32: 16"), fontsize=8, color=INK, ha="left", va="center")
ax.add_patch(Rectangle((36, 1.0), 1.45, 2.0, fc=C_PLS, ec=SURF, lw=0.6))
ax.text(38.4, 2.0, L("di 8×8: 1  (PLS-Net)", "at 8×8: 1  (PLS-Net)"), fontsize=8, color=C_PLS, ha="left", va="center", fontweight="bold")
save(fig, "fig0_arquitetura")
