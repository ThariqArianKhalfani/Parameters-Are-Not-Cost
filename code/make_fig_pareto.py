# -*- coding: utf-8 -*-
"""Figura do front de Pareto acuracia x tempo de treino (README 30.145; analise POS-HOC pedida pelo usuario): acuracia media nos 20 datasets contra o tempo total de treino nos 20 datasets (escala log), 12 modelos.
Dados de tabel_overall.json e vitorias_extra.json (analisis_vitoria_extra.py); nenhum numero digitado. Grava results/figures_pls/<lang>/fig10_pareto_acc_waktu.png e .csv. Uso: FIG_LANG=id|en python make_fig_pareto.py"""
from __future__ import annotations

import csv
import json

import matplotlib.pyplot as plt

from figs_common import C_ECN, C_PLS, C_R8, GRAY_D, GRAY_M, INK, INK2, L, OUT, PUB, save, style_ax

T = json.loads((PUB / "tabel_overall.json").read_text(encoding="utf-8"))["resumo"]
X = json.loads((PUB / "vitorias_extra.json").read_text(encoding="utf-8"))["pareto"]
front = X["com_tolerancia"]
ECN = "ECN b5 32/7/8"
OFF = {"PLS-Net v2028": (9, 5, "left"), "PLS-Net v2006": (-9, 6, "right"), "PLS-Net v2002": (0, 11, "center"), "PLS-Net v1": (10, -4, "left"), "RepNet": (10, -11, "left"), "ResNet-tiny": (10, 5, "left"), "ShuffleNetV2": (10, -4, "left"),
       "ResNet-8": (9, -11, "left"), "MobileNetV3-small": (9, -4, "left"), "MobileNetV2": (9, 4, "left"), "GhostNet": (9, 4, "left"), ECN: (-9, 5, "right")}
fig, ax = plt.subplots(figsize=(9.2, 5.6))
style_ax(ax, True, True)
fr = sorted(front, key=lambda m: T[m]["tempo_total_min"])
ax.plot([T[m]["tempo_total_min"] for m in fr], [T[m]["acc_media"] for m in fr], color=C_PLS, lw=1.6, ls="--", zorder=1)
rows = []
for m, r in T.items():
    x, y = r["tempo_total_min"], r["acc_media"]
    if m.startswith("PLS"):
        ax.plot(x, y, "o", color=C_PLS, ms=8.5, mec="#fcfcfb", mew=1.4, zorder=3)
    elif m == ECN:
        ax.plot(x, y, "D", color=C_ECN, ms=8, mec="#fcfcfb", mew=1.4, zorder=3)
    elif m == "ResNet-8":
        ax.plot(x, y, "p", color=C_R8, ms=9, mec="#fcfcfb", mew=1.4, zorder=3)
    else:
        ax.plot(x, y, "s", color=GRAY_M, ms=7, mec="#fcfcfb", mew=1.4, zorder=2)
    dx, dy, ha = OFF[m]
    ax.annotate(("ECN" if m == ECN else m).replace("PLS-Net ", "PLS "), (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8, color=C_PLS if m.startswith("PLS") else INK2, ha=ha, fontweight="bold" if m.startswith("PLS") else "normal")
    rows.append([m, round(x, 2), round(y, 2), "front" if m in front else ("dominado por " + "+".join(X["dominados_por"].get(m, [])) if m in X["dominados_por"] else "dominado por modelo PLS-Net")])
ax.set_xscale("log")
ax.set_xlabel(L("Waktu latih total di 20 dataset (menit; skala log; kiri = lebih cepat)", "Total training time over 20 datasets (min; log scale; left = faster)"))
ax.set_ylabel(L("Akurasi rata-rata 20 dataset (%; atas = lebih akurat)", "Mean accuracy over 20 datasets (%; up = more accurate)"))
allpls = all(m.startswith("PLS") for m in front)
fig.suptitle(L(f"Front Pareto akurasi × waktu latih: {'semua titik front adalah PLS-Net' if allpls else 'front: ' + ', '.join(front)}", f"Accuracy × training-time Pareto front: {'every front point is a PLS-Net variant' if allpls else 'front: ' + ', '.join(front)}"), x=0.01, ha="left", fontsize=11, color=INK)
fig.text(0.01, -0.01, L("Garis putus-putus: front (v2002, v2006, v2028). Dominasi: tidak lebih buruk dalam toleransi 0,20 poin dan 2% di kedua sumbu dan lebih baik di salah satu. Analisis post hoc, tidak dikunci sebelum data; hanya dua sumbu (tanpa inferensi dan memori). RTX 5060, resep R0, 50 epoch; waktu 9 dataset klasik dari sesi berbeda.",
                        "Dashed line: front (v2002, v2006, v2028). Dominance: not worse within 0.20 points and 2% on both axes and better on one. Post hoc analysis, not locked before the data; two axes only (no inference, no memory). RTX 5060, recipe R0, 50 epochs; times of the nine classic datasets come from different sessions."),
         fontsize=6.8, color=INK2, ha="left", va="top", wrap=True)
fig.tight_layout(rect=(0, 0.02, 1, 0.95))
with open(OUT / "fig10_pareto_acc_waktu.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["modelo", "tempo_total_min", "acuracia_media", "status"])
    w.writerows(rows)
save(fig, "fig10_pareto_acc_waktu")
