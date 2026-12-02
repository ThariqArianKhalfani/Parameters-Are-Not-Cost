# -*- coding: utf-8 -*-
"""Mapa de significancia dos 72 testes (README 30.151 e 30.153): linhas = 8 rivais, colunas = 3 variantes PLS-Net x 3 eixos (acuracia, tempo de treino, memoria de pico). Cor = polaridade (azul: PLS-Net melhor; laranja: PLS-Net pior;
cinza: p >= 0,05), tom escuro = sobrevive a Holm sobre os 72 testes; simbolo e valor em cada celula (nao depende so da cor). Dados: results/public/analisis_signifikan.json (nenhum numero digitado).
Grava results/figures_pls/<lang>/fig11_mapa_significancia.png. Uso (em code/): FIG_LANG=en python make_fig_sigmap.py"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

from figs_common import AXIS, GRAY_L, INK, INK2, L, PUB, SURF, save

S = json.loads((PUB / "analisis_signifikan.json").read_text(encoding="utf-8"))["tests"]
VAR = ["PLS-Net v2002", "PLS-Net v2006", "PLS-Net v2028"]
RIV = ["ResNet-tiny", "RepNet", "ResNet-8", "MobileNetV3-small", "MobileNetV2", "ShuffleNetV2", "GhostNet", "ECN b5 32/7/8"]
EX = ["acc", "min", "mem"]
EXL = {"acc": L("Akurasi", "Accuracy"), "min": L("Waktu latih", "Training time"), "mem": L("Memori puncak", "Peak memory")}
WIN_D, WIN_L, LOSS_D, LOSS_L, NS = "#c8102e", "#f2a9b4", "#2a78d6", "#9dbfea", "#e6e5e1"   # merah = PLS-Net lebih baik; biru = pesaing lebih baik (README 30.157)
fig, ax = plt.subplots(figsize=(10.4, 5.3))
ax.set_xlim(0, 9)
ax.set_ylim(len(RIV), -0.9)
for vi, v in enumerate(VAR):
    for ei, e in enumerate(EX):
        c = vi * 3 + ei
        for ri, r in enumerate(RIV):
            t = next(x for x in S if x["var"] == v and x["rival"] == r and x["eixo"] == e)
            if t["resultado"] == "menang":
                col, tc, sym = (WIN_D, "white", "▲") if t["holm"] else (WIN_L, INK, "▲")
            elif t["resultado"] == "kalah":
                col, tc, sym = (LOSS_D, "white", "▼") if t["holm"] else (LOSS_L, INK, "▼")
            else:
                col, tc, sym = NS, INK2, "·"
            ax.add_patch(Rectangle((c + 0.03, ri + 0.03), 0.94, 0.94, facecolor=col, edgecolor=SURF, linewidth=0))
            val = f"{t['efek']:+.2f}".replace("-", "−") if e == "acc" else f"{t['efek']:.2f}×"
            ax.text(c + 0.5, ri + 0.5, f"{sym} {val}", ha="center", va="center", fontsize=7.8, color=tc, fontweight="bold" if t["holm"] else "normal")
    ax.text(vi * 3 + 1.5, -0.62, v.replace("PLS-Net ", "PLS-Net "), ha="center", va="center", fontsize=9, fontweight="bold", color=INK)
    for ei, e in enumerate(EX):
        ax.text(vi * 3 + ei + 0.5, -0.2, EXL[e], ha="center", va="center", fontsize=7.6, color=INK2)
    if vi:
        ax.plot([vi * 3, vi * 3], [-0.9, len(RIV)], color=AXIS, lw=1.0)
ax.set_yticks([i + 0.5 for i in range(len(RIV))])
ax.set_yticklabels(["ECN" if r.startswith("ECN") else r for r in RIV], fontsize=8.5)
ax.set_xticks([])
for sp in ax.spines.values():
    sp.set_visible(False)
ax.tick_params(length=0)
leg = [Patch(facecolor=WIN_D, label=L("PLS-Net melhor, sobrevive a Holm (72 teste)", "PLS-Net better, survives Holm (72 tests)")), Patch(facecolor=WIN_L, label=L("PLS-Net melhor, p < 0,05 nominal", "PLS-Net better, nominal p < 0.05")),
       Patch(facecolor=NS, label=L("p ≥ 0,05 (tidak terbukti berbeda)", "p ≥ 0.05 (not shown to differ)")), Patch(facecolor=LOSS_L, label=L("PLS-Net pior, p < 0,05 nominal", "PLS-Net worse, nominal p < 0.05")),
       Patch(facecolor=LOSS_D, label=L("PLS-Net pior, sobrevive a Holm", "PLS-Net worse, survives Holm"))]
ax.legend(handles=leg, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=7.8, frameon=False, handlelength=1.2)
fig.text(0.01, -0.07, L("Valores: acuracia = diferenca em pontos (PLS-Net menos rival); tempo e memoria = razao PLS-Net ÷ rival (< 1 favorece PLS-Net). Wilcoxon bilateral entre 20 dataset; analise post hoc.",
                         "Values: accuracy = difference in points (PLS-Net minus rival); time and memory = ratio PLS-Net ÷ rival (< 1 favours PLS-Net). Two-sided Wilcoxon over 20 datasets; post hoc analysis."), fontsize=7.4, color=INK2)
save(fig, "fig11_mapa_significancia")
