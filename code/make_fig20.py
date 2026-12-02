# -*- coding: utf-8 -*-
"""Figura dos 20 datasets (README 30.140): selisih de acuracia de PLS-Net v2028 contra ECN, ResNet-8, RepNet e ResNet-tiny em cada um dos 20 datasets (50 epocas, R0, RTX 5060), com IC de Welch 95 %.
Dados lidos dos mesmos run de analyze_20.py (nenhum numero digitado a mao); n = 1 (ECN em quatro datasets) aparece como losango sem IC (indicativo). Grava results/figures_pls/<lang>/fig9_floresta_20dataset.png e .csv.
Uso: FIG_LANG=id|en python make_fig20.py"""
from __future__ import annotations

import contextlib
import csv
import io
import statistics as st

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from figs_common import C_PLS, GRAY_D, INK, INK2, L, OUT, SURF, save, style_ax

with contextlib.redirect_stdout(io.StringIO()):
    import analyze_20 as A

q, D = A.q, A.D
LW, MS = 1.6, 6.8
RING = dict(markeredgecolor=SURF, markeredgewidth=1.4)
ORDER = [("cifar10", "CIFAR-10"), ("cifar100", "CIFAR-100"), ("fmnist", "F-MNIST"), ("mnist", "MNIST"), ("kmnist", "KMNIST"), ("svhn", "SVHN"), ("eurosat", "EuroSAT"), ("gtsrb", "GTSRB"), ("bloodmnist", "BloodMNIST"),
         ("retinamnist", "RetinaMNIST"), ("dermamnist", "DermaMNIST"), ("organcmnist", "OrganCMNIST"), ("organsmnist", "OrganSMNIST"), ("octmnist", "OCTMNIST"), ("pathmnist", "PathMNIST"), ("tissuemnist", "TissueMNIST"),
         ("pets", "Pets"), ("stl10", "STL-10"), ("imagenette", "Imagenette"), ("tin32", "Tiny-ImageNet")]
RIV = [("ECN b5 32/7/8", "ECN"), ("ResNet-8", "ResNet-8"), ("RepNet", "RepNet"), ("ResNet-tiny", "ResNet-tiny")]
V = "PLS-Net v2028"
fig, axs = plt.subplots(1, 4, figsize=(11.4, 7.4), sharey=True)
rows_csv = []
CNT = {}
for ax, (key, nome) in zip(axs, RIV):
    style_ax(ax, True, False)
    ax.axvline(0, color=INK2, lw=0.9, zorder=1)
    nu = nk = ns = n1 = 0
    for i, (ds, dn) in enumerate(ORDER):
        y = len(ORDER) - 1 - i
        a, b = D[(ds, V)]["accs"], D[(ds, key)]["accs"]
        m = st.mean(a) - st.mean(b)
        if len(a) < 2 or len(b) < 2:
            n1 += 1
            ax.plot(m, y, "D", mfc=SURF, mec=INK2, mew=1.4, ms=MS - 0.6, zorder=3)
            rows_csv.append([nome, dn, round(m, 3), "", "", "n=1 (indicativo)"])
            continue
        d_, lo, hi = q.welch(a, b)[:3]
        if lo > 0:
            cl, nu = "unggul", nu + 1
            ax.plot([lo, hi], [y, y], color=C_PLS, lw=LW, solid_capstyle="round", zorder=2)
            ax.plot(m, y, "o", color=C_PLS, ms=MS, **RING, zorder=3)
        elif hi < 0:
            cl, nk = "kalah", nk + 1
            ax.plot([lo, hi], [y, y], color=GRAY_D, lw=LW, solid_capstyle="round", zorder=2)
            ax.plot(m, y, "s", color=GRAY_D, ms=MS, **RING, zorder=3)
        else:
            cl, ns = "seri", ns + 1
            ax.plot([lo, hi], [y, y], color=C_PLS, lw=LW, solid_capstyle="round", alpha=0.55, zorder=2)
            ax.plot(m, y, "o", mfc=SURF, mec=C_PLS, mew=1.6, ms=MS, zorder=3)
        rows_csv.append([nome, dn, round(m, 3), round(lo, 3), round(hi, 3), cl])
    CNT[nome] = (nu, ns, nk, n1)
    ax.axhline(len(ORDER) - 9.5, color=GRAY_D, lw=0.5, ls=":")
    ax.axhline(len(ORDER) - 16.5, color=GRAY_D, lw=0.5, ls=":")
    ax.set_title(f"PLS v2028 − {nome}", loc="left", fontsize=9, color=INK, pad=17)
    extra = L(f" · n=1: {n1}", f" · n=1: {n1}") if n1 else ""
    ax.text(0.0, 1.008, L(f"unggul {nu} · seri {ns} · kalah {nk}", f"ahead {nu} · tie {ns} · behind {nk}") + extra, transform=ax.transAxes, fontsize=7.6, color=INK2, va="bottom", ha="left")
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels([n for _, n in ORDER][::-1])
    ax.set_xlabel(L("selisih akurasi (poin) dan IC 95%", "accuracy difference (points), 95% CI"))
nd = max(CNT[r][2] for r in ("ResNet-8", "RepNet", "ResNet-tiny"))
ce = CNT["ECN"]
tid = (f"PLS-Net v2028 di 20 dataset (50 epoch): {'tidak pernah kalah dari ResNet-8, RepNet dan ResNet-tiny' if nd == 0 else 'kalah dari model padat di ' + str(nd) + ' dataset'}; lawan ECN unggul {ce[0]}, seri {ce[1]}, kalah {ce[2]} (n = 1 di {ce[3]})")
ten = (f"PLS-Net v2028 on 20 datasets (50 epochs): {'never behind ResNet-8, RepNet or ResNet-tiny' if nd == 0 else 'behind a dense model on ' + str(nd) + ' datasets'}; against ECN ahead {ce[0]}, tied {ce[1]}, behind {ce[2]} (n = 1 on {ce[3]})")
fig.suptitle(L(tid, ten), x=0.01, ha="left", fontsize=10.5, color=INK)
h = [Line2D([0], [0], marker="o", color=C_PLS, ls="-", lw=LW, ms=MS, label=L("PLS-Net unggul (IC > 0)", "PLS-Net ahead (CI > 0)"), **RING),
     Line2D([0], [0], marker="o", mfc=SURF, mec=C_PLS, mew=1.6, color=C_PLS, alpha=0.7, ls="-", ms=MS, label=L("seri (IC memuat 0)", "tie (CI contains 0)")),
     Line2D([0], [0], marker="s", color=GRAY_D, ls="-", lw=LW, ms=MS, label=L("PLS-Net kalah (IC < 0)", "PLS-Net behind (CI < 0)"), **RING),
     Line2D([0], [0], marker="D", mfc=SURF, mec=INK2, mew=1.4, color="none", ms=MS - 0.6, label=L("n = 1 (indikatif, tanpa IC)", "n = 1 (indicative, no CI)"))]
fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.025), fontsize=8)
fig.text(0.01, -0.06, L("RTX 5060, R0, 50 epoch. Sembilan dataset pertama: XW (CIFAR-10 sampai BloodMNIST), tujuh MedMNIST: XX1/XX2, empat gambar alami: XX3/XX4; tiga seed per model (ResNet-tiny 10 seed di sembilan dataset pertama; ECN 1 seed di OCTMNIST, PathMNIST, TissueMNIST dan Tiny-ImageNet). Selang Welch 95%; garis putus-putus memisahkan kelompok dataset.",
                        "RTX 5060, R0, 50 epochs. First nine datasets: XW (CIFAR-10 to BloodMNIST), seven MedMNIST: XX1/XX2, four natural-image: XX3/XX4; three seeds per model (ResNet-tiny ten seeds on the first nine; ECN one seed on OCTMNIST, PathMNIST, TissueMNIST and Tiny-ImageNet). Welch 95% intervals; dotted lines separate dataset groups."),
         fontsize=6.6, color=INK2, ha="left", va="top", wrap=True)
fig.tight_layout(rect=(0, 0.03, 1, 0.97), w_pad=1.2)
with open(OUT / "fig9_floresta_20dataset.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["pesaing", "dataset", "selisih", "ic_inf", "ic_sup", "kelas"])
    w.writerows(rows_csv)
save(fig, "fig9_floresta_20dataset")
