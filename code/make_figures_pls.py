# -*- coding: utf-8 -*-
"""Figuras do PLS-Net (README 30.127). Uso: FIG_LANG=id|en python make_figures_pls.py [numeros das figuras]. Todos os numeros vem dos run/jsons; cada figura grava tambem a tabela CSV (vista em tabela, regra de acessibilidade)."""
from __future__ import annotations

import csv
import json
import textwrap
import statistics as st
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from figs_common import (C_ECN, C_PLS, C_R8, AQUA, AXIS, BLUE, GRAY_D, GRAY_L, GRAY_M, GRID, INK, INK2, L, LAT5060, ORANGE, OUT, PUB, ROWS1650, ROWS5060, SURF, kfmt, lat, pick, save, stats, style_ax, t,
                         with_lat)

MS = 6.8          # marcador (pt) >= 8 px
LW = 1.6          # linha ~ 2 px
RING = dict(markeredgecolor=SURF, markeredgewidth=1.4)


def csv_out(name, header, rows):
    with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ====================================================================== FIGURA 1: parametros x 5 sumbus (PLS, ECN, ResNet-tiny, RepNet), CIFAR-10, R0, 200 epocas, RTX 5060
def serie_parametros():
    R = ROWS5060
    S = {}
    # PLS-Net: v65 (5 mil), v1015 (10 mil), v1114 (15 mil), v2028 (117 mil) [+ v1 e v2002 como pontos extras]
    S["pls"] = [(with_lat(stats(pick(R, [("XU2", "pls65_E200")])), "pls65")),
                (with_lat(stats(pick(R, [("XV3", "pls1015_S10_E200")])), "pls1015")),
                (with_lat(stats(pick(R, [("XV3", "pls1114_S15_E200")])), "pls1114")),
                (with_lat(stats(pick(R, [("XZ2", "pls2028_E200")])), "pls2028"))]
    S["rt"] = [with_lat(stats(pick(R, [("XU3", "resnettiny_S5")])), "resnettiny_S5"), with_lat(stats(pick(R, [("XV4", "resnettiny_S10")])), "resnettiny_S10"),
               with_lat(stats(pick(R, [("XV4", "resnettiny_S10up")])), "resnettiny_S10up"), with_lat(stats(pick(R, [("XV4", "resnettiny_S15")])), "resnettiny_S15"),
               with_lat(stats(pick(R, [("XZ3", "resnettiny_c117450_E200")])), "resnettiny_c117450")]
    S["rp"] = [with_lat(stats(pick(R, [("XU3", "repnet_S5")])), "repnet_S5"), with_lat(stats(pick(R, [("XV4", "repnet_S10")])), "repnet_S10"),
               with_lat(stats(pick(R, [("XV4", "repnet_S10up")])), "repnet_S10up"), with_lat(stats(pick(R, [("XV4", "repnet_S15")])), "repnet_S15"),
               with_lat(stats(pick(R, [("XZ3", "repnet_c117450_E200")])), "repnet_c117450")]
    ecn = [stats(pick(R, [("Q1a_S5", "ecn_b5_S5"), ("Q1b_S5", "ecn_b5_S5")])), stats(pick(R, [("Q1a_S10", "ecn_b5_S10"), ("Q1b_S10", "ecn_b5_S10")])),
           stats(pick(R, [("Q1a_S15", "ecn_b5_S15"), ("Q1b_S15", "ecn_b5_S15")])), stats(pick(R, [("XT", "ecn_b5_32_78_c117450_E200", {0}), ("XY4", "ecn_b5_32_78_c117450_E200")]))]
    ecn[3] = with_lat(ecn[3], "ecn_b5_32_78")
    S["ecn"] = ecn
    for k, v in S.items():
        S[k] = [x for x in v if x]
    return S


def fig1():
    S = serie_parametros()
    # nota: memoria e tempo do ECN em 5/10/15 mil vem do Q1 (estado de maquina antigo): nota na legenda
    sty = {"pls": dict(color=C_PLS, marker="o", ls="-", label=t("pls") + L(" (varian terbaik per kelas)", " (best variant per class)")), "ecn": dict(color=C_ECN, marker="D", ls="-", label=t("ecn")),
           "rt": dict(color=GRAY_D, marker="^", ls="-", label=t("rt")), "rp": dict(color=GRAY_M, marker="s", ls="-", label=t("rp"))}
    ordem = ("rp", "rt", "ecn", "pls")           # PLS por cima
    panels = [("acc", "acc", False), ("min", "min", True), ("gpu", "gpu", True), ("cpu", "cpu", True), ("mem", "mem", False)]
    fig, axs = plt.subplots(2, 3, figsize=(10.6, 6.0))
    axs = axs.ravel()
    rows_csv = []
    for ax, (key, tk, logy) in zip(axs[:5], panels):
        style_ax(ax)
        for s in ordem:
            pts = [p for p in S[s] if p.get(key) is not None]
            if not pts:
                continue
            xs, ys = [p["par"] for p in pts], [p[key] for p in pts]
            if key == "acc":
                ax.errorbar(xs, ys, yerr=[p["sd"] for p in pts], color=sty[s]["color"], lw=LW, marker=sty[s]["marker"], ms=MS, capsize=2, elinewidth=0.8, ls="-", **RING)
            else:
                ax.plot(xs, ys, color=sty[s]["color"], lw=LW, marker=sty[s]["marker"], ms=MS, ls="-", **RING)
            for p in pts:
                rows_csv.append([s, key, p["par"], round(p[key], 4)])
        ax.set_xscale("log")
        if logy:
            ax.set_yscale("log")
            ax.set_yticks({"min": [1, 2, 5, 10, 20, 50, 100], "gpu": [0.5, 1, 2, 5, 10], "cpu": [0.2, 0.5, 1, 2, 5, 10]}[key])
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks([5000, 10000, 20000, 50000, 100000])
        ax.xaxis.set_major_formatter(FuncFormatter(kfmt))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(t(tk), loc="left", fontsize=9, color=INK)
        ax.set_xlabel(t("par"), fontsize=7.5, color=INK2)
    # rotulos diretos seletivos (extremo direito) nos paineis de acuracia e tempo
    a = axs[0]
    for s, dy in (("ecn", 0.0), ("pls", 0.0)):
        p = S[s][-1]
        a.annotate(t(s), (p["par"], p["acc"]), xytext=(6, 0 if s == "ecn" else -1), textcoords="offset points", fontsize=7.5, color=INK, va="center")
    axs[1].annotate(t("ecn"), (S["ecn"][-1]["par"], S["ecn"][-1]["min"]), xytext=(6, 0), textcoords="offset points", fontsize=7.5, color=INK, va="center")
    axs[1].annotate(t("pls"), (S["pls"][-1]["par"], S["pls"][-1]["min"]), xytext=(6, 0), textcoords="offset points", fontsize=7.5, color=INK, va="center")
    for ax in axs[:5]:
        ax.set_xlim(4000, 190000)
    # painel 6: legenda e leitura
    lg = axs[5]
    lg.axis("off")
    handles = [Line2D([0], [0], color=sty[s]["color"], marker=sty[s]["marker"], ms=MS, lw=LW, label=sty[s]["label"], **RING) for s in ("pls", "ecn", "rt", "rp")]
    lg.legend(handles=handles, loc="upper left", fontsize=8.5, handlelength=2.6, labelspacing=0.9, title=L("Model (CIFAR-10, R0, 200 epoch, RTX 5060)", "Model (CIFAR-10, R0, 200 epochs, RTX 5060)"), title_fontsize=8.5)
    nota = L("Cara membaca. Tiap titik = satu ukuran model; x = jumlah parameter inferensi sebenarnya.\nAkurasi: rata-rata 3 seed, batang = ±1 SD. PLS-Net: 5 rb = v65, 10 rb = v1015,\n15 rb = v1114, 117 rb = v2028. ECN: waktu dan memori pada 5, 10, 15 rb dari keadaan mesin lama (Q1);\nECN 117 rb: n = 3 (XT + XY4); latensi ECN hanya terukur pada 117 rb.\nLatensi: satu sesi, mesin menganggur, bobot acak (CIFAR-10).\nMemori: nilai absolut bergeser sampai 1,6x antar sesi (mis. ResNet-8 552 MiB di satu sesi, 905 MiB\ndi sesi lain); hanya perbandingan dalam sesi yang sama yang sah, jadi baca sebagai indikatif.",
             "How to read. Each point is one model size; x = actual inference parameters.\nAccuracy: mean of 3 seeds, bars = ±1 SD. PLS-Net: 5K = v65, 10K = v1015,\n15K = v1114, 117K = v2028. ECN: time and memory at 5, 10, 15K from an earlier machine state (Q1);\nECN 117K: n = 3 (XT + XY4); ECN latency measured only at 117K.\nLatency: one session, idle machine, random weights (CIFAR-10).\nMemory: absolute values shift up to 1.6x between sessions (e.g. ResNet-8 552 MiB in one session,\n905 MiB in another); only same-session comparisons are valid, so read it as indicative.")
    lg.text(0.0, 0.36, nota, fontsize=7.4, color=INK2, va="top", ha="left", transform=lg.transAxes, linespacing=1.45)
    fig.suptitle(L("Jumlah parameter dan lima sumbu: PLS-Net lawan ECN, ResNet-tiny dan RepNet", "Parameter count and the five axes: PLS-Net vs ECN, ResNet-tiny and RepNet"), x=0.01, ha="left", fontsize=11.5, fontweight="bold", color=INK, y=1.01)
    fig.tight_layout(rect=(0, 0, 1, 0.985), h_pad=2.0, w_pad=1.8)
    csv_out("fig1_parametros_5sumbu", ["serie", "sumbu", "parametros", "valor"], rows_csv)
    return save(fig, "fig1_parametros_5sumbu")



# ====================================================================== dados comuns para as figuras 2, 3, 5, 6, 7
def r0_tab():
    d = json.loads((PUB / "ranking_atual_5060.json").read_text(encoding="utf-8"))
    return d["r0"], d["receita"]


ENT = {  # nome -> (cor, marcador)
    "PLS-Net v1": (C_PLS, "o"), "PLS-Net v2002 (Cepat)": (C_PLS, "o"), "PLS-Net v2028": (C_PLS, "o"), "ECN b5 32/7/8": (C_ECN, "D"), "ResNet-8": (C_R8, "p"),
    "ResNet-tiny": (GRAY_D, "^"), "RepNet": (GRAY_D, "s"), "MobileNetV3-small": (GRAY_D, "v"), "MobileNetV2": (GRAY_D, "<"), "ShuffleNetV2": (GRAY_D, ">"), "GhostNet": (GRAY_D, "X"),
}
SHORT = {"PLS-Net v1": "PLS v1", "PLS-Net v2002 (Cepat)": L("PLS v2002 (Cepat)", "PLS v2002 (Fast)"), "PLS-Net v2028": "PLS v2028", "ECN b5 32/7/8": "ECN", "MobileNetV3-small": "MobileNetV3-s", "ShuffleNetV2": "ShuffleNetV2"}


def lab(ax, x, y, name, dx=6, dy=0, ha="left", size=7.4):
    ax.annotate(SHORT.get(name, name), (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=size, color=INK, va="center", ha=ha)


def scat(ax, tab, xkey, offs=None, skip=()):
    offs = offs or {}
    for name, v in tab.items():
        if name in skip or v.get(xkey) is None:
            continue
        c, m = ENT[name]
        ax.plot(v[xkey], v["acc"], marker=m, color=c, ms=MS + (1.2 if m in "pDX" else 0.4), ls="none", **RING, zorder=3)
        dx, dy, ha = offs.get(name, (6, 0, "left"))
        lab(ax, v[xkey], v["acc"], name, dx, dy, ha)


# ====================================================================== FIGURA 2: acuracia x tempo de treino (R0 e receita final), classe 117 mil, CIFAR-10, RTX 5060
def fig2():
    tab, rec = r0_tab()
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    style_ax(ax, True, True)
    offs = {"PLS-Net v1": (-8, 0, "right"), "PLS-Net v2002 (Cepat)": (8, 6, "left"), "PLS-Net v2028": (-8, 7, "right"), "ResNet-tiny": (7, -6, "left"), "RepNet": (7, 7, "left"), "ECN b5 32/7/8": (-8, 0, "right"),
            "MobileNetV3-small": (7, -6, "left"), "ShuffleNetV2": (7, -6, "left"), "MobileNetV2": (7, 6, "left"), "GhostNet": (7, 0, "left"), "ResNet-8": (8, -1, "left")}
    scat(ax, tab, "min", offs)
    # receita final (marcador vazado) ligada ao R0 correspondente
    pares = {"PLS-Net v2028": "PLS-Net v2028 + receita (XY1)", "PLS-Net v1": "PLS-Net v1 + receita (XK)", "ResNet-tiny": "ResNet-tiny + receita (XK)", "ECN b5 32/7/8": "ECN + receita (XV7; 1 seed)"}
    for nome, rk in pares.items():
        c, m = ENT[nome]
        p0, p1 = tab[nome], rec[rk]
        ax.annotate("", xy=(p1["min"], p1["acc"]), xytext=(p0["min"], p0["acc"]), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.1, shrinkA=6, shrinkB=6), zorder=2)
        ax.plot(p1["min"], p1["acc"], marker=m, mfc=SURF, mec=c, mew=1.6, ms=MS + 1.4, ls="none", zorder=4)
    x4 = stats(pick(ROWS5060, [("XO1", "pls2028_KD150_cutmix_50k_E400")]))
    if x4:
        p200 = rec["PLS-Net v2028 + receita (XY1)"]
        ax.annotate("", xy=(x4["min"], x4["acc"]), xytext=(p200["min"], p200["acc"]), arrowprops=dict(arrowstyle="-|>", color=C_PLS, lw=1.1, shrinkA=7, shrinkB=7), zorder=2)
        ax.plot(x4["min"], x4["acc"], marker="o", mfc=SURF, mec=C_PLS, mew=1.6, ms=MS + 1.4, ls="none", zorder=4)
        ax.annotate(L("v2028 + resep, 400 epoch", "v2028 + recipe, 400 epochs"), (x4["min"], x4["acc"]), xytext=(0, 12), textcoords="offset points", fontsize=7.4, color=INK, ha="center")
    ax.set_xscale("log")
    ax.set_xticks([2, 3, 5, 10, 20, 50, 100])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(1.6, 170)
    ax.set_ylim(86.5, 94.0)
    ax.set_xlabel(t("min"))
    ax.set_ylabel(t("acc"))
    r0x = tab["ECN b5 32/7/8"]["min"] / tab["PLS-Net v2028"]["min"]; rcx = rec["ECN + receita (XV7; 1 seed)"]["min"] / rec["PLS-Net v2028 + receita (XY1)"]["min"]; ax.set_title(textwrap.fill(L(f"Akurasi lawan waktu latih: PLS-Net v1 dan v2028 lebih akurat daripada ResNet-tiny dan RepNet pada waktu setara atau lebih singkat; ECN {r0x:.0f}x lebih lambat ({rcx:.0f}x dengan resep akhir)", f"Accuracy vs training time: PLS-Net v1 and v2028 beat ResNet-tiny and RepNet at equal or shorter time; ECN is {r0x:.0f}x slower ({rcx:.0f}x with the final recipe)"), width=92), loc="left", fontsize=9.2, color=INK)
    h = [Line2D([0], [0], marker="o", color=C_PLS, ls="none", ms=MS, label="PLS-Net", **RING), Line2D([0], [0], marker="D", color=C_ECN, ls="none", ms=MS, label="ECN", **RING),
         Line2D([0], [0], marker="p", color=C_R8, ls="none", ms=MS, label="ResNet-8", **RING), Line2D([0], [0], marker="^", color=GRAY_D, ls="none", ms=MS, label=L("model lain", "other models"), **RING),
         Line2D([0], [0], marker="o", mfc=INK, mec=INK, color=INK, ls="none", ms=6, label=L("terisi: resep R0 (200 epoch, 45 rb gambar)", "filled: R0 recipe (200 epochs, 45K images)")),
         Line2D([0], [0], marker="o", mfc=SURF, mec=INK, mew=1.5, color=INK, ls="none", ms=6.5, label=L("kosong + panah: resep akhir (50 rb gambar)", "hollow + arrow: final recipe (50K images)"))]
    ax.legend(handles=h, loc="lower right", fontsize=7.8, labelspacing=0.7)
    fig.text(0.01, -0.03, L("CIFAR-10, RTX 5060, 200 epoch. R0: PLS v1 dan v2028, ResNet-tiny, RepNet, ResNet-8 n = 3; ECN n = 3 (XT + XY4); MobileNetV2/V3-small, ShuffleNetV2, GhostNet n = 1 (XT). Resep akhir (guru ResNet-18 + CutMix, waktu guru tidak dihitung): ECN n = 1 (XV7); lainnya n = 3. Waktu ECN dari keadaan mesin yang berbeda; selisih kecil tidak bermakna.",
                            "CIFAR-10, RTX 5060, 200 epochs. R0: PLS v1 and v2028, ResNet-tiny, RepNet, ResNet-8 n = 3; ECN n = 3 (XT + XY4); MobileNetV2/V3-small, ShuffleNetV2, GhostNet n = 1 (XT). Final recipe (ResNet-18 teacher + CutMix, teacher time not counted): ECN n = 1 (XV7); others n = 3. ECN time from a different machine state; small gaps are not meaningful."),
             fontsize=6.9, color=INK2, ha="left", va="top", wrap=True)
    csv_out("fig2_acuracia_tempo", ["modelo", "acc", "sd", "n", "min", "params"], [[k, round(v["acc"], 3), round(v["sd"], 3), v["n"], round(v["min"], 2), v["params"]] for k, v in tab.items()] +
            [[k, round(v["acc"], 3), round(v["sd"], 3), v["n"], round(v["min"], 2), ""] for k, v in rec.items()])
    return save(fig, "fig2_acuracia_tempo")


# ====================================================================== FIGURA 3: acuracia x custo de inferencia (latencia GPU, latencia CPU, MACs), classe 117 mil
def fig3():
    tab, _ = r0_tab()
    fig, axs = plt.subplots(1, 3, figsize=(11.6, 4.5), sharey=True)
    offs_gpu = {"PLS-Net v1": (-7, 6, "right"), "PLS-Net v2002 (Cepat)": (7, -8, "left"), "PLS-Net v2028": (7, 4, "left"), "ResNet-tiny": (7, -9, "left"), "RepNet": (-7, 0, "right"), "ResNet-8": (-7, -3, "right"),
                "ECN b5 32/7/8": (-8, 0, "right"), "MobileNetV3-small": (7, -2, "left"), "MobileNetV2": (7, 7, "left"), "ShuffleNetV2": (7, 6, "left"), "GhostNet": (-7, 0, "right")}
    offs_cpu = {**offs_gpu, "ResNet-tiny": (7, -7, "left"), "PLS-Net v2002 (Cepat)": (-7, -3, "right")}
    offs_macs = {**offs_gpu, "ShuffleNetV2": (-7, 7, "right"), "PLS-Net v2002 (Cepat)": (7, -9, "left"), "ResNet-tiny": (-7, -2, "right"), "RepNet": (-7, 6, "right"), "MobileNetV2": (-7, 7, "right"), "PLS-Net v1": (7, 7, "left")}
    for ax, (key, tk, xl, of) in zip(axs, (("gpu", "gpu", (0.3, 14), offs_gpu), ("cpu", "cpu", (0.42, 14), offs_cpu), ("macs", "macs", (0.9, 80), offs_macs))):
        style_ax(ax, True, True)
        scat(ax, tab, key, of)
        ax.set_xscale("log")
        ax.set_xlim(*xl)
        ax.set_xlabel(t(tk))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks([0.5, 1, 2, 5, 10] if key != "macs" else [2, 5, 10, 20, 50])
    axs[0].set_ylabel(t("acc"))
    axs[0].set_ylim(87.0, 92.5)
    fig.suptitle(L("Akurasi lawan biaya inferensi (117 rb parameter): PLS-Net lebih akurat daripada model padat tetapi bukan yang termurah; ECN paling akurat dan jauh lebih mahal", "Accuracy vs inference cost (117K parameters): PLS-Net is more accurate than the dense models but not the cheapest; ECN is the most accurate and far costlier"), x=0.01, ha="left", fontsize=10.5, fontweight="bold", color=INK, y=1.02)
    fig.text(0.01, -0.03, L("CIFAR-10, R0, 200 epoch, RTX 5060 (latensi eager batch 1 fp32; CPU 1 utas; satu sesi, mesin menganggur). Merah = PLS-Net, toska = ECN, biru = ResNet-8, abu-abu = model lain. Kiri/bawah = lebih murah; atas = lebih akurat.",
                            "CIFAR-10, R0, 200 epochs, RTX 5060 (eager batch-1 fp32 latency; CPU 1 thread; one session, idle machine). Red = PLS-Net, teal = ECN, blue = ResNet-8, gray = other models. Left = cheaper; up = more accurate."),
             fontsize=7, color=INK2, ha="left", va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    csv_out("fig3_acuracia_custo", ["modelo", "acc", "gpu_ms", "cpu_ms", "macs_M", "mem_MiB", "params"], [[k, round(v["acc"], 3), round(v["gpu"], 3), round(v["cpu"], 3), round(v["macs"], 2), round(v["mem"]), v["params"]] for k, v in tab.items()])
    return save(fig, "fig3_acuracia_custo")


# ====================================================================== FIGURA 4: floresta de diferencas de acuracia do PLS-Net v2028 contra 4 rivais em 9 datasets (IC95 Welch)
def fig4():
    d = json.loads((PUB / "statistik_semua_sumbu_9dataset.json").read_text(encoding="utf-8"))["diferencas"]
    DSN = ["CIFAR-10", "CIFAR-100", "F-MNIST", "MNIST", "KMNIST", "SVHN", "EuroSAT", "GTSRB", "BloodMNIST"]
    riv = [("ECN b5 32/7/8", "ECN"), ("ResNet-8", "ResNet-8"), ("RepNet", "RepNet"), ("ResNet-tiny", "ResNet-tiny")]
    fig, axs = plt.subplots(1, 4, figsize=(11.4, 4.9), sharey=True)
    rows_csv = []
    for ax, (key, nome) in zip(axs, riv):
        style_ax(ax, True, False)
        ax.axvline(0, color=INK2, lw=0.9, zorder=1)
        nu = nk = ns = 0
        for i, ds in enumerate(DSN):
            r = d[f"PLS-Net v2028 - {key} | {ds}"]
            y = len(DSN) - 1 - i
            lo, hi, m = r["lo"], r["hi"], r["d"]
            if lo > 0:
                st_, nu = "unggul", nu + 1
                ax.plot([lo, hi], [y, y], color=C_PLS, lw=LW, solid_capstyle="round", zorder=2)
                ax.plot(m, y, "o", color=C_PLS, ms=MS, **RING, zorder=3)
            elif hi < 0:
                st_, nk = "kalah", nk + 1
                ax.plot([lo, hi], [y, y], color=GRAY_D, lw=LW, solid_capstyle="round", zorder=2)
                ax.plot(m, y, "s", color=GRAY_D, ms=MS, **RING, zorder=3)
            else:
                st_, ns = "seri", ns + 1
                ax.plot([lo, hi], [y, y], color=C_PLS, lw=LW, solid_capstyle="round", alpha=0.55, zorder=2)
                ax.plot(m, y, "o", mfc=SURF, mec=C_PLS, mew=1.6, ms=MS, zorder=3)
            rows_csv.append([nome, ds, round(m, 3), round(lo, 3), round(hi, 3), st_])
        ax.set_title(f"PLS v2028 − {nome}", loc="left", fontsize=9, color=INK, pad=17)
        ax.text(0.0, 1.012, L(f"unggul {nu} · seri {ns} · kalah {nk}", f"ahead {nu} · tie {ns} · behind {nk}"), transform=ax.transAxes, fontsize=7.6, color=INK2, va="bottom", ha="left")
        ax.set_yticks(range(len(DSN)))
        ax.set_yticklabels(DSN[::-1])
        ax.set_xlabel(L("selisih akurasi (poin) dan IC 95%", "accuracy difference (points), 95% CI"))
    fig.suptitle(L("PLS-Net v2028 lawan empat pesaing di sembilan dataset (50 epoch): unggul atas model padat, seri dengan ECN di 7 dari 9", "PLS-Net v2028 vs four rivals on nine datasets (50 epochs): ahead of dense models, tied with ECN on 7 of 9"), x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK, y=1.04)
    h = [Line2D([0], [0], marker="o", color=C_PLS, ls="-", lw=LW, ms=MS, label=L("PLS-Net unggul (IC > 0)", "PLS-Net ahead (CI > 0)"), **RING), Line2D([0], [0], marker="o", mfc=SURF, mec=C_PLS, mew=1.6, color=C_PLS, alpha=0.7, ls="-", lw=LW, ms=MS, label=L("seri (IC memuat 0)", "tie (CI contains 0)")),
         Line2D([0], [0], marker="s", color=GRAY_D, ls="-", lw=LW, ms=MS, label=L("PLS-Net kalah (IC < 0)", "PLS-Net behind (CI < 0)"), **RING)]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.05), fontsize=8)
    fig.text(0.01, -0.095, L("RTX 5060, R0, 50 epoch. PLS-Net v2028 n = 3; ECN, RepNet, ResNet-8 n = 3; ResNet-tiny n = 10. Selisih rata-rata dengan selang Welch 95%; kelas ditentukan oleh IC (batas bawah > 0 / atas < 0).", "RTX 5060, R0, 50 epochs. PLS-Net v2028 n = 3; ECN, RepNet, ResNet-8 n = 3; ResNet-tiny n = 10. Mean difference with Welch 95% interval; class set by the CI (lower bound > 0 / upper < 0)."),
             fontsize=7, color=INK2, ha="left", va="top")
    fig.tight_layout(rect=(0, 0.02, 1, 0.97), w_pad=1.2)
    csv_out("fig4_floresta_9dataset", ["pesaing", "dataset", "selisih", "ic_inf", "ic_sup", "kelas"], rows_csv)
    return save(fig, "fig4_floresta_9dataset")


# ====================================================================== FIGURA 5: mapa de postos por sumbu (10 modelos; media nos 9 datasets) e resumos de robustez
def fig5():
    d = json.loads((PUB / "ranking_5sumbu_datasets_5060.json").read_text(encoding="utf-8"))["r5"]
    DSN = list(d)
    M = list(d[DSN[0]])
    AX = [("acc", L("Akurasi", "Accuracy")), ("min", L("Waktu latih", "Train time")), ("mem", L("Memori", "Memory")), ("gpu", L("Latensi GPU", "GPU latency")), ("cpu", L("Latensi CPU", "CPU latency"))]
    mean_ax = {m: {a: st.mean(d[ds][m]["postos"][a] for ds in DSN) for a, _ in AX} for m in M}

    def agg(m, axes, w=None):
        w = w or {}
        return st.mean(sum(d[ds][m]["postos"][a] * w.get(a, 1) for a in axes) / sum(w.get(a, 1) for a in axes) for ds in DSN)
    five = ["acc", "min", "mem", "gpu", "cpu"]
    four = ["acc", "min", "gpu", "cpu"]
    summ = {m: (agg(m, five), agg(m, four), agg(m, five, {"acc": 3})) for m in M}
    order = sorted(M, key=lambda m: summ[m][0])
    cols = [a for a, _ in AX]
    data = np.array([[mean_ax[m][a] for a in cols] + [np.nan] + list(summ[m]) for m in order])
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("rank", ["#184f95", "#3987e5", "#86b6ef", "#cde2fb"])
    fig, ax = plt.subplots(figsize=(10.4, 6.6))
    im = ax.imshow(np.ma.masked_invalid(data), cmap=cmap, vmin=1, vmax=10, aspect="auto")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            if np.isnan(v):
                continue
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8, color="white" if v < 5.2 else INK, fontweight="bold" if j >= 6 else "normal")
    names = {"PLS-Net v1": "PLS-Net v1", "PLS-Net v2028": "PLS-Net v2028", "ECN b5 32/7/8": "ECN"}
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([names.get(m, m) for m in order], fontsize=8.5)
    for lbl, m in zip(ax.get_yticklabels(), order):
        if m.startswith("PLS"):
            lbl.set_fontweight("bold")
            lbl.set_color(C_PLS)
    ax.set_xticks(range(len(cols) + 1 + 3))
    ax.set_xticklabels([n for _, n in AX] + [""] + [L("rata-rata\n5 sumbu", "mean\n5 axes"), L("4 sumbu\n(tanpa memori)", "4 axes\n(no memory)"), L("5 sumbu,\nakurasi 3×", "5 axes,\naccuracy 3×")], fontsize=8)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    b5 = order[0]; b4 = min(M, key=lambda m: summ[m][1]); nm_ = lambda m: names.get(m, m)
    if b4 == b5:
        ttl = L(f"Peringkat rata-rata di 9 dataset (1 = terbaik): {nm_(b5)} memimpin pada 5 sumbu ({summ[b5][0]:.1f}) dan juga tanpa memori ({summ[b5][1]:.1f})", f"Mean rank over 9 datasets (1 = best): {nm_(b5)} leads on 5 axes ({summ[b5][0]:.1f}) and also without memory ({summ[b5][1]:.1f})")
    else:
        ttl = L(f"Peringkat rata-rata di 9 dataset (1 = terbaik): {nm_(b5)} memimpin 5 sumbu ({summ[b5][0]:.1f}); tanpa memori {nm_(b4)} sedikit di depan ({summ[b4][1]:.1f} lawan {summ[b5][1]:.1f})", f"Mean rank over 9 datasets (1 = best): {nm_(b5)} leads on 5 axes ({summ[b5][0]:.1f}); without memory {nm_(b4)} is slightly ahead ({summ[b4][1]:.1f} vs {summ[b5][1]:.1f})")
    ax.set_title(ttl, loc="left", fontsize=10, color=INK, pad=34)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.set_label(L("peringkat (1 = terbaik)", "rank (1 = best)"), fontsize=8)
    cb.ax.invert_yaxis()
    cb.outline.set_visible(False)
    fig.text(0.01, 0.0, L("Peringkat per sumbu dirata-ratakan pada 9 dataset; akurasi, waktu dan memori per dataset (50 epoch, R0, RTX 5060), latensi dari sesi CIFAR-10. Memori berderau (nilai absolut bergeser antar sesi), karena itu ada kolom tanpa memori. Deskriptif; tanpa uji statistik.",
                           "Per-axis ranks averaged over 9 datasets; accuracy, time and memory per dataset (50 epochs, R0, RTX 5060), latency from the CIFAR-10 session. Memory is noisy (absolute values shift between sessions), hence the no-memory column. Descriptive; no statistical test."),
             fontsize=7, color=INK2, ha="left", va="top", wrap=True)
    csv_out("fig5_peringkat", ["modelo"] + cols + ["5sumbu", "4sumbu_tanpa_memori", "5sumbu_acc3x"], [[m] + [round(mean_ax[m][a], 2) for a in cols] + [round(x, 2) for x in summ[m]] for m in order])
    return save(fig, "fig5_peringkat")


# ====================================================================== FIGURA 6: familia PLS-Net (laptop e GTX 1650), classe 117 mil: acuracia x tempo de treino
def fig6():
    tab, _ = r0_tab()
    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.6))
    # laptop
    ax = axs[0]
    style_ax(ax, True, True)
    pts = {"PLS v1": tab["PLS-Net v1"], "PLS v2002": tab["PLS-Net v2002 (Cepat)"], "PLS v2028": tab["PLS-Net v2028"]}
    for nome, v in pts.items():
        ax.errorbar(v["min"], v["acc"], yerr=v["sd"], fmt="o", color=C_PLS, ms=MS + 0.6, capsize=2, elinewidth=0.8, **RING, zorder=3)
        lab(ax, v["min"], v["acc"], nome, 8, -7 if nome != "PLS v2002" else 7)
    for nome, kk in (("ResNet-8", "ResNet-8"), ("ResNet-tiny", "ResNet-tiny"), ("RepNet", "RepNet"), ("ECN b5 32/7/8", "ECN b5 32/7/8")):
        v = tab[kk]
        c, m = ENT[kk]
        ax.plot(v["min"], v["acc"], marker=m, color=c, ms=MS + 1, ls="none", **RING, zorder=3)
        lab(ax, v["min"], v["acc"], kk, -7 if kk == "ECN b5 32/7/8" else 8, 6 if kk == "RepNet" else (-1 if kk == "ResNet-8" else -6), "right" if kk == "ECN b5 32/7/8" else "left")
    ax.set_xscale("log")
    ax.set_xticks([2, 3, 5, 10, 20, 50, 100])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(1.7, 170)
    ax.set_ylim(88.6, 92.4)
    ax.set_xlabel(t("min"))
    ax.set_ylabel(t("acc"))
    ax.set_title(L("Laptop RTX 5060 (bf16): v1, v2002 ('Cepat') dan v2028", "Laptop RTX 5060 (bf16): v1, v2002 ('Fast') and v2028"), loc="left", fontsize=9.5, color=INK)
    # GTX
    ax = axs[1]
    style_ax(ax, True, True)
    G = ROWS1650
    fam = {"PLS v1": stats(pick(G, [("XZ3", "pls1_E200")])), "PLS v2006": stats(pick(G, [("XZ2", "pls2006_E200")])), "PLS v2028": stats(pick(G, [("XZ2", "pls2028_E200")])),
           "PLS v2018": stats(pick(G, [("XZ9", "pls2018_E200")])), "PLS v2024": stats(pick(G, [("XZ9", "pls2024_E200")]))}
    rv = {"ResNet-tiny": stats([r for r in G if r["dataset"] == "cifar10" and r["epochs"] == 200 and r["model"] == "resnettiny" and r["size"] == 19 and r["stage"] not in ("QS", "Q2s")]),
          "RepNet": stats([r for r in G if r["dataset"] == "cifar10" and r["epochs"] == 200 and r["model"] == "repnet" and r["size"] == 20 and r["stage"] not in ("QS", "Q2s")]),
          "ECN b5 32/7/8": stats([r for r in G if r["dataset"] == "cifar10" and r["epochs"] == 200 and r["model"] == "ecn" and r["size"] == 32 and list(r["blocks"]) == [5, 7, 8]])}
    dy = {"PLS v1": (-9, 7), "PLS v2006": (8, -6), "PLS v2028": (-9, 7), "PLS v2018": (8, -9), "PLS v2024": (8, 6)}
    for nome, v in fam.items():
        if not v:
            continue
        ax.errorbar(v["min"], v["acc"], yerr=v["sd"], fmt="o", color=C_PLS, ms=MS + 0.6, capsize=2, elinewidth=0.8, **RING, zorder=3)
        o = dy[nome]
        lab(ax, v["min"], v["acc"], nome, o[0], o[1], "left" if o[0] > 0 else "right")
    for kk, v in rv.items():
        if not v:
            continue
        c, m = ENT[kk]
        ax.plot(v["min"], v["acc"], marker=m, color=c, ms=MS + 1, ls="none", **RING, zorder=3)
        lab(ax, v["min"], v["acc"], kk, -7 if kk == "ECN b5 32/7/8" else 8, {"RepNet": -3, "ResNet-tiny": -9}.get(kk, -6), "right" if kk == "ECN b5 32/7/8" else "left")
    ax.set_xscale("log")
    ax.set_xticks([20, 30, 50, 100, 200])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(11, 330)
    ax.set_ylim(89.8, 92.4)
    ax.set_xlabel(t("min"))
    ax.set_title(L("PC GTX 1650 (fp32), seed 3-5: v1, v2006, v2018, v2024 dan v2028", "PC GTX 1650 (fp32), seeds 3-5: v1, v2006, v2018, v2024 and v2028"), loc="left", fontsize=9.5, color=INK)
    fig.suptitle(textwrap.fill(L("Keluarga PLS-Net menukar waktu latih dengan akurasi: v2028, v2024 dan v2018 unggul atas model padat; v2002 tercepat tetapi di bawah RepNet dan ResNet-tiny; semuanya jauh lebih cepat daripada ECN", "The PLS-Net family trades training time for accuracy: v2028, v2024 and v2018 beat the dense models; v2002 is fastest but below RepNet and ResNet-tiny; all are far faster than ECN"), width=118), x=0.01, ha="left", fontsize=10.2, fontweight="bold", color=INK, y=1.07)
    fig.text(0.01, -0.03, L("CIFAR-10, R0, 200 epoch; batang = ±1 SD (n = 3). Kedua mesin adalah kelompok perangkat keras terpisah dan tidak dicampur. v2024 setara v2028 secara statistik di GTX tetapi 17% lebih lambat. Merah = PLS-Net, toska = ECN, biru = ResNet-8, abu-abu = model padat.",
                            "CIFAR-10, R0, 200 epochs; bars = ±1 SD (n = 3). The two machines are separate hardware groups and are never mixed. v2024 ties v2028 statistically on the GTX but trains 17% slower. Red = PLS-Net, teal = ECN, blue = ResNet-8, gray = dense models."),
             fontsize=7, color=INK2, ha="left", va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    rows_csv = [["laptop", k, round(v["acc"], 3), round(v["sd"], 3), round(v["min"], 2)] for k, v in pts.items()] + [["gtx", k, round(v["acc"], 3), round(v["sd"], 3), round(v["min"], 2)] for k, v in {**fam, **rv}.items() if v]
    csv_out("fig6_familia_pls", ["maquina", "modelo", "acc", "sd", "min"], rows_csv)
    return save(fig, "fig6_familia_pls")


# ====================================================================== FIGURA 7: efeito da receita final (R0 -> KD + CutMix + 50 mil imagens): acuracia e tempo
def fig7():
    tab, rec = r0_tab()
    itens = [("PLS-Net v1", "PLS-Net v1 + receita (XK)", "PLS v1", C_PLS, "o"), ("PLS-Net v2028", "PLS-Net v2028 + receita (XY1)", "PLS v2028", C_PLS, "o"), ("ResNet-tiny", "ResNet-tiny + receita (XK)", "ResNet-tiny", GRAY_D, "^"),
             ("ECN b5 32/7/8", "ECN + receita (XV7; 1 seed)", L("ECN (receita: 1 seed)", "ECN (recipe: 1 seed)"), C_ECN, "D")]
    x4 = stats(pick(ROWS5060, [("XO1", "pls2028_KD150_cutmix_50k_E400")]))
    if x4:
        rec = {**rec, "PLS-Net v2028 + receita 400 ep (XO1)": {"acc": x4["acc"], "min": x4["min"]}}
        itens.insert(2, ("PLS-Net v2028", "PLS-Net v2028 + receita 400 ep (XO1)", L("PLS v2028 (resep, 400 epoch)", "PLS v2028 (recipe, 400 epochs)"), C_PLS, "o"))
    fig, axs = plt.subplots(1, 2, figsize=(10.6, 3.8), sharey=True)
    for ax, (key, xl, logx) in zip(axs, (("acc", t("acc"), False), ("min", t("min"), True))):
        style_ax(ax, False, True)
        for i, (k0, k1, nm, c, m) in enumerate(itens):
            y = len(itens) - 1 - i
            a, b = tab[k0][key], rec[k1][key]
            ax.plot([a, b], [y, y], color=c, lw=LW, zorder=2, alpha=0.9)
            ax.plot(a, y, marker=m, mfc=SURF, mec=c, mew=1.6, ms=MS + 1.2, ls="none", zorder=3)
            ax.plot(b, y, marker=m, color=c, ms=MS + 1.2, ls="none", **RING, zorder=4)
        ax.set_yticks(range(len(itens)))
        ax.set_yticklabels([x[2] for x in itens][::-1], fontsize=8.5)
        ax.set_xlabel(xl)
        if logx:
            ax.set_xscale("log")
            ax.set_xticks([3, 5, 10, 20, 50, 100])
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:g}"))
            ax.xaxis.set_minor_formatter(NullFormatter())
    for i, (k0, k1, nm, c, m) in enumerate(itens):
        y = len(itens) - 1 - i
        d = rec[k1]["acc"] - tab[k0]["acc"]
        axs[0].annotate(f"{d:+.2f}", (max(tab[k0]["acc"], rec[k1]["acc"]), y), xytext=(8, 0), textcoords="offset points", fontsize=8, color=INK, va="center")
        r = rec[k1]["min"] / tab[k0]["min"]
        axs[1].annotate(f"{r:.1f}×", (max(tab[k0]["min"], rec[k1]["min"]), y), xytext=(8, 0), textcoords="offset points", fontsize=8, color=INK, va="center")
    axs[0].set_xlim(88.8, 94.4)
    axs[1].set_xlim(2.2, 220)
    h = [Line2D([0], [0], marker="o", mfc=SURF, mec=INK, mew=1.5, color=INK, ls="none", ms=7, label=L("R0 (200 epoch, 45 rb gambar)", "R0 (200 epochs, 45K images)")),
         Line2D([0], [0], marker="o", color=INK, ls="none", ms=7, label=L("resep akhir (KD + CutMix, 50 rb gambar)", "final recipe (KD + CutMix, 50K images)"))]
    fig.legend(handles=h, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.07), fontsize=8)
    dacc = {x[2]: rec[x[1]]["acc"] - tab[x[0]]["acc"] for x in itens}; dacc["PLS v1"] = dacc["PLS v1"]; tecn = rec[itens[-1][1]]["min"] / rec[itens[1][1]]["min"]; fig.suptitle(L(f"Efek resep akhir (termasuk +11% data): PLS-Net naik {dacc['PLS v1']:+.1f} dan {dacc['PLS v2028']:+.1f} poin, ResNet-tiny tidak naik, ECN naik {dacc[itens[-1][2]]:+.1f} (1 seed) tetapi tetap {tecn:.0f}x lebih lama daripada PLS v2028", f"Effect of the final recipe (incl. +11% data): PLS-Net gains {dacc['PLS v1']:+.1f} and {dacc['PLS v2028']:+.1f} points, ResNet-tiny does not, ECN gains {dacc[itens[-1][2]]:+.1f} (1 seed) but still takes {tecn:.0f}x longer than PLS v2028"), x=0.01, ha="left", fontsize=10, fontweight="bold", color=INK, y=1.04)
    fig.text(0.01, -0.12, L("CIFAR-10, RTX 5060. Angka di kanan = selisih akurasi (poin) dan kelipatan waktu latih. Kenaikan murni resep pada data yang sama (45 rb gambar), hanya v2028: +0,86 [+0,63; +1,09] (XH2). Waktu melatih guru ResNet-18 tidak dihitung. ECN + resep: 1 seed.",
                            "CIFAR-10, RTX 5060. Right-hand numbers = accuracy difference (points) and training-time multiple. Pure recipe gain at equal data (45K images), v2028 only: +0.86 [+0.63, +1.09] (XH2). Teacher (ResNet-18) training time is not counted. ECN + recipe: 1 seed."),
             fontsize=7, color=INK2, ha="left", va="top")
    fig.tight_layout(rect=(0, 0.02, 1, 0.97), w_pad=2.0)
    csv_out("fig7_receita", ["modelo", "acc_R0", "acc_receita", "min_R0", "min_receita"], [[x[2], round(tab[x[0]]["acc"], 3), round(rec[x[1]]["acc"], 3), round(tab[x[0]]["min"], 2), round(rec[x[1]]["min"], 2)] for x in itens])
    return save(fig, "fig7_receita")


# ====================================================================== FIGURA 8: o processo de busca de desenho (XZ1; XM1; XL1): nenhum desenho domina; v2410 cai de +0,22 (25 ep) para -2,00 (200 ep)
def fig8():
    P = json.loads((PUB / "analysis_xz_pareto_5060.json").read_text(encoding="utf-8"))
    XM = json.loads((PUB / "analysis_xm.json").read_text(encoding="utf-8"))["parte_a"]
    XL = json.loads((PUB / "analysis_xl.json").read_text(encoding="utf-8"))["parte_a"]
    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.8))
    ax = axs[0]
    style_ax(ax, True, True)
    for v, x in P["cand"].items():
        hero = v in ("1", "2028")
        ax.plot(x["ept"], x["val"], "o", color=C_PLS, ms=MS - (0 if hero else 1.6), alpha=1.0 if hero else 0.55, **RING, zorder=3)
        if hero:
            lab(ax, x["ept"], x["val"], f"PLS v{v}", 7, -6 if v == "1" else 7)
    for nome, x in P["rivais"].items():
        c, m = ENT[{"ECN": "ECN b5 32/7/8"}.get(nome, nome)]
        ax.plot(x["ept"], x["val"], marker=m, color=c, ms=MS + 1, ls="none", **RING, zorder=4)
        lab(ax, x["ept"], x["val"], {"ECN": "ECN"}.get(nome, nome), -7 if nome in ("ECN",) else 7, 6 if nome in ("MobileNetV2",) else -2, "right" if nome in ("ECN",) else "left")
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 5, 10, 25])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(0.45, 40)
    ax.set_xlabel(L("tempo por epoch (detik; log)", "time per epoch (s; log)"))
    ax.set_ylabel(L("akurasi validasi, 25 epoch (%)", "validation accuracy, 25 epochs (%)"))
    ax.set_title(L("(a) 37 desain PLS-Net di kelas 117 rb (XZ1) dan pesaing", "(a) 37 PLS-Net designs in the 117K class (XZ1) and rivals"), loc="left", fontsize=9.5, color=INK)
    # painel b: caixa de custo do ResNet-8
    ax = axs[1]
    style_ax(ax, True, True)
    ax.axhline(0, color=INK2, lw=0.9, zorder=1)
    ax.axvline(1.0, color=INK2, lw=0.9, zorder=1)
    ax.axvspan(0.5, 1.02, ymin=0, ymax=1, color="#52514e", alpha=0.06, zorder=0)
    for src, ref_key, tag_ok in ((XM, "ResNet-8", "xm"), (XL, "ResNet-8", "xl")):
        r8 = src["rivais"][ref_key]
        for v, x in src["cand"].items():
            if int(v) < 2301 or x["lat_gpu"] is None:
                continue
            xr, yr = x["lat_gpu"] / r8["lat_gpu"], x["val"] - r8["val"]
            ax.plot(xr, yr, "o", color=C_PLS, ms=MS - 1.8, alpha=0.65, **RING, zorder=3)
    r8 = XL["rivais"]["ResNet-8"]
    x2410 = XL["cand"]["2410"]
    ax.plot(x2410["lat_gpu"] / r8["lat_gpu"], x2410["val"] - r8["val"], "o", color=C_PLS, ms=MS + 1, **RING, zorder=5)
    ax.annotate(L("v2410: +0,22 pada 25 epoch,\ntetapi −2,00 [−3,69; −0,32] pada 200 epoch", "v2410: +0.22 at 25 epochs,\nbut −2.00 [−3.69, −0.32] at 200 epochs"), (x2410["lat_gpu"] / r8["lat_gpu"], x2410["val"] - r8["val"]), xytext=(0.76, 1.5), textcoords="data",
                fontsize=7.6, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8), va="center")
    ax.plot(1.0, 0.0, marker="p", color=C_R8, ms=MS + 1.5, ls="none", **RING, zorder=6)
    ax.annotate("ResNet-8", (1.0, 0.0), xytext=(8, -10), textcoords="offset points", fontsize=7.6, color=INK)
    ax.set_xlim(0.72, 2.75)
    ax.set_ylim(-5.0, 2.0)
    ax.set_xlabel(L("latensi GPU eager ÷ latensi ResNet-8 (menuju kiri = lebih cepat)", "GPU eager latency ÷ ResNet-8 latency (left = faster)"))
    ax.set_ylabel(L("akurasi validasi − ResNet-8 (poin; menuju atas = lebih akurat)", "validation accuracy − ResNet-8 (points; up = more accurate)"))
    ax.set_title(L("(b) 64 desain di dalam kotak biaya ResNet-8 (XM1 + XL1; 25 epoch)", "(b) 64 designs inside the ResNet-8 cost box (XM1 + XL1; 25 epochs)"), loc="left", fontsize=9.5, color=INK)
    ax.text(0.74, -4.9, L("daerah 'menang' (kiri-atas)", "'winning' area (up-left)"), fontsize=7.4, color=INK2, va="bottom")
    fig.suptitle(L("Pencarian desain: lebih dari 100 desain PLS-Net diuji; tidak ada yang mendominasi ResNet-8 setelah dikonfirmasi 200 epoch", "Design search: 100+ PLS-Net designs tested; none dominates ResNet-8 once confirmed at 200 epochs"), x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK, y=1.03)
    fig.text(0.01, -0.03, L("RTX 5060, CIFAR-10, R0. (a) 3 seed; kelas 117 rb parameter; merah = desain PLS-Net, toska = ECN, biru = ResNet-8, abu-abu = model padat. (b) tiap sumber (XM1, XL1) memakai ResNet-8 dan sesi latensi sendiri; aturan dominasi 7 sumbu dan konfirmasi 200 epoch dijelaskan di README 30.105-30.112.",
                            "RTX 5060, CIFAR-10, R0. (a) 3 seeds; 117K-parameter class; red = PLS-Net designs, teal = ECN, blue = ResNet-8, gray = dense models. (b) each source (XM1, XL1) uses its own ResNet-8 and latency session; 7-axis dominance rule and 200-epoch confirmation are in README 30.105-30.112."),
             fontsize=7, color=INK2, ha="left", va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    rows_csv = [["XZ1", v, round(x["val"], 3), round(x["ept"], 3), x["params"]] for v, x in P["cand"].items()]
    csv_out("fig8_busca_desenho", ["fonte", "variante", "val25", "ept_s", "params"], rows_csv)
    return save(fig, "fig8_busca_desenho")


FIGS = {"1": fig1, "2": fig2, "3": fig3, "4": fig4, "5": fig5, "6": fig6, "7": fig7, "8": fig8}
if __name__ == "__main__":
    want = sys.argv[1:] or list(FIGS)
    for k in want:
        FIGS[k]()
