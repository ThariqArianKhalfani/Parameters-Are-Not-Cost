# -*- coding: utf-8 -*-
"""Figura 1 COMPLETA (README 30.131): parametros x 5 sumbus com TODOS os dados CIFAR-10 200 epocas de cada maquina (nunca misturadas). Uso: FIG_LANG=id|en python make_fig1_completo.py [5060|1650]
Cada ponto e um (modelo, tamanho); linhas ligam o MELHOR ponto (maior acuracia) de cada familia em cada classe de tamanho; pontos menores e claros = demais variantes; marcador vazado = receita final (KD + CutMix);
pontos esmaecidos nos paineis de tempo e memoria = estado antigo da maquina (cerca de 2,8x mais lento que o atual para o mesmo modelo: nao comparavel com os demais); pontos so de latencia = modelos medidos sem acuracia nesta maquina."""
from __future__ import annotations

import csv
import math
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter

import figdata_full as D
from figs_common import C_ECN, C_PLS, C_R8, AXIS, BLUE, GRAY_D, GRAY_L, GRAY_M, INK, INK2, L, ORANGE, OUT, SURF, AQUA, kfmt, save, style_ax, t
from figs_common import LANG  # noqa: F401

MS, LW = 6.6, 1.5
STY = {  # familia -> (cor, marcador, nome)
    "pls": (C_PLS, "o", "PLS-Net"), "ecn": (C_ECN, "D", "ECN"), "cifarresnet": (C_R8, "p", "ResNet-8/20/32/44/56"), "resnettiny": (GRAY_D, "^", "ResNet-tiny"), "repnet": (GRAY_M, "s", "RepNet"),
    "thriftyres": (GRAY_D, "P", "ThriftyRes"), "thrifty": (GRAY_M, "X", "ThriftyNets"), "mbv2": (GRAY_D, "<", "MobileNetV2"), "mbv3small": (GRAY_M, "v", "MobileNetV3-small"),
    "shufflenetv2": (GRAY_D, ">", "ShuffleNetV2"), "ghostnet": (GRAY_M, "h", "GhostNet"), "alres": (GRAY_L, "d", L("ResNet alinhado", "Aligned ResNet")),
}
ORDEM = ["alres", "ghostnet", "shufflenetv2", "mbv3small", "mbv2", "thrifty", "thriftyres", "repnet", "resnettiny", "cifarresnet", "ecn", "pls"]       # PLS por cima
CLASSES = [0, 7000, 13000, 20000, 60000, 150000, 10**9]


def classe(par):
    return next(i for i in range(len(CLASSES) - 1) if CLASSES[i] <= par < CLASSES[i + 1])


def melhores(P):
    """(familia, parametros, receita) dos melhores pontos R0 por classe de tamanho (maior acuracia)."""
    best = {}
    for p in P:
        if p["rec"] != "R0":
            continue
        k = (p["fam"], classe(p["par"]))
        if k not in best or p["acc"] > best[k]["acc"]:
            best[k] = p
    return {(p["fam"], p["par"]) for p in best.values()}


def fig1_completo(machine):
    P, E = D.points(machine)
    if machine != "5060":        # a defasagem de estado (Q1 mais lento) e um fenomeno do laptop; na GTX os estagios G1/QB/QS/XF/XZ tem tempos consistentes (ex.: v1 19,9 e 19,8 min)
        for p_ in P:
            p_["antigo"] = False
    best = melhores(P)
    nome_m = "Laptop RTX 5060" if machine == "5060" else "PC GTX 1650"
    panels = [("acc", t("acc"), False), ("min", t("min"), True), ("gpu", t("gpu"), True), ("cpu", t("cpu"), True), ("mem", t("mem"), False)]
    fig, axs = plt.subplots(2, 3, figsize=(15.4, 9.0))
    axs = axs.ravel()
    for ax, (key, title, logy) in zip(axs[:5], panels):
        style_ax(ax)
        for fam in ORDEM:
            cor, mk, _ = STY[fam]
            pts = [p for p in P if p["fam"] == fam and p.get(key) is not None]
            # extras so de latencia
            if key in ("gpu", "cpu"):
                ex = [e for e in E if e["fam"] == fam and e.get(key) is not None]
                if ex:
                    ax.plot([e["par"] for e in ex], [e[key] for e in ex], ls="none", marker=mk, ms=MS - 2.6, color=cor, alpha=0.42, mew=0, zorder=2)
            # linha dos melhores por classe (so R0)
            ln = sorted([p for p in pts if p["rec"] == "R0" and (p["fam"], p["par"]) in best], key=lambda p: p["par"])
            est = (lambda p: bool(p["antigo"]) and key in ("min", "mem"))
            segs, cur = [], ln[:1]
            for p in ln[1:]:
                if est(p) == est(cur[-1]):
                    cur.append(p)
                else:
                    segs.append(cur)
                    cur = [p]
            segs.append(cur)
            for sg in segs:
                if len(sg) >= 2:
                    ax.plot([p["par"] for p in sg], [p[key] for p in sg], color=cor, lw=LW, alpha=0.38 if est(sg[0]) else 0.9, zorder=3, solid_capstyle="round")
            for p in pts:
                isb = (p["fam"], p["par"]) in best and p["rec"] == "R0"
                esm = p["antigo"] and key in ("min", "mem")
                a = 0.38 if esm else (1.0 if isb else 0.62)
                size = MS + (0.4 if isb else -1.6)
                if p["rec"] == "receita":
                    ax.plot(p["par"], p[key], marker=mk, mfc=SURF, mec=cor, mew=1.4, ms=MS - 0.6, ls="none", alpha=0.35 if esm else 0.95, zorder=4)
                else:
                    ax.plot(p["par"], p[key], marker=mk, color=cor, ms=size, ls="none", markeredgecolor=SURF, markeredgewidth=0.9, alpha=a, zorder=5 if isb else 4)
        ax.set_xscale("log")
        ax.set_xlim(3800, 1.15e6)
        ax.set_xticks([5000, 10000, 20000, 50000, 100000, 200000, 500000, 1000000])
        ax.xaxis.set_major_formatter(FuncFormatter(kfmt))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(t("par"), fontsize=7.8, color=INK2)
        ax.set_title(title, loc="left", fontsize=9.5, color=INK)
        if logy:
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
    # limites e ticks fixos
    axs[0].set_ylim(73, 95)
    axs[1].set_yticks([1, 2, 5, 10, 20, 50, 100, 200]); axs[1].set_ylim(1.0, 300)
    axs[2].set_yticks([0.3, 0.5, 1, 2, 5, 10]); axs[3].set_yticks([0.2, 0.5, 1, 2, 5, 10, 20])
    # rotulos diretos seletivos no painel de acuracia (extremo direito de cada linha)
    for fam, dy in (("pls", 1), ("ecn", 8), ("resnettiny", -13), ("repnet", -5), ("cifarresnet", 0)):
        ln = sorted([p for p in P if p["fam"] == fam and p["rec"] == "R0" and (p["fam"], p["par"]) in best], key=lambda p: p["par"])
        if len(ln) >= 2:
            p = ln[-1]
            axs[0].annotate(STY[fam][2] if fam != "cifarresnet" else "ResNet-8…56", (p["par"], p["acc"]), xytext=(9, dy), textcoords="offset points", fontsize=7.4, color=INK, va="center")
    # painel 6: legenda
    lg = axs[5]
    lg.axis("off")
    presentes = [f for f in ORDEM[::-1] if any(p["fam"] == f for p in P) or any(e["fam"] == f for e in E)]
    h = [Line2D([0], [0], color=STY[f][0], marker=STY[f][1], ms=MS, lw=LW, label=STY[f][2], markeredgecolor=SURF, markeredgewidth=0.9) for f in presentes]
    h += [Line2D([0], [0], marker="o", color=INK2, ms=MS - 2, ls="none", alpha=0.62, mew=0, label=L("ponto pequeno = outra variante do mesmo modelo", "small point = another variant of the model")),
          Line2D([0], [0], marker="o", mfc=SURF, mec=INK2, mew=1.4, ms=MS - 0.6, ls="none", label=L("vazado = resep akhir (KD + CutMix)", "hollow = final recipe (KD + CutMix)")),
          Line2D([0], [0], marker="o", color=INK2, ms=MS - 2.6, ls="none", alpha=0.42, mew=0, label=L("claro = latensi saja (tanpa akurasi di mesin ini)", "faint = latency only (no accuracy on this machine)")),
          ]
    if any(p_["antigo"] for p_ in P):
        h.append(Line2D([0], [0], marker="o", color=INK2, ms=MS, ls="none", alpha=0.38, mew=0, label=L("pudar (waktu, memori) = keadaan mesin lama", "faded (time, memory) = old machine state")))
    lg.legend(handles=h, loc="upper left", fontsize=7.9, labelspacing=0.55, handlelength=2.2, title=f"{nome_m}, CIFAR-10, R0, 200 epoch", title_fontsize=8.4)
    antigo_id = "Waktu dan memori dari run di mesin yang sama; run keadaan lama (Q1, K, S, P, T, G) berjalan sekitar 2,8x lebih lambat untuk model yang sama (ResNet-tiny 5 rb: 4,4 menit lama lawan 1,6 menit baru), sehingga titik pudar TIDAK sebanding dengan titik penuh. "
    antigo_en = "Time and memory come from runs on the same machine; old-state runs (Q1, K, S, P, T, G) ran about 2.8x slower for the same model (ResNet-tiny 5K: 4.4 min old vs 1.6 min new), so faded points are NOT comparable with solid ones. "
    gtx_id = "Waktu dan memori dari run di GTX 1650 (fp32, tanpa bf16 dan tensor core); stage G1/QB/QS/XF/XZ memiliki waktu yang konsisten untuk model yang sama. "
    gtx_en = "Time and memory come from GTX 1650 runs (fp32, no bf16 or tensor cores); stages G1/QB/QS/XF/XZ give consistent times for the same model. "
    nota = L("Cara membaca. Tiap titik = satu (model, ukuran); garis menghubungkan titik terbaik (akurasi tertinggi) tiap keluarga pada tiap kelas ukuran (<7K, 7-13K, 13-20K, 20-60K, 60-150K, >150K). Akurasi: rata-rata seed (n = 1 sampai 10). " + (antigo_id if machine == "5060" else gtx_id) +
             "Latensi: GPU eager fp32 batch 1 dan CPU 1 utas, bobot acak; dari beberapa sesi pengukuran; sesi tunggal lengkap menyusul (README 30.131). Memori puncak berderau (bergeser sampai 1,6x antar sesi).",
             "How to read. Each point is one (model, size); lines join each family's best point (highest accuracy) in each size class (<7K, 7-13K, 13-20K, 20-60K, 60-150K, >150K). Accuracy: seed mean (n = 1 to 10). " + (antigo_en if machine == "5060" else gtx_en) +
             "Latency: GPU eager fp32 batch 1 and CPU 1 thread, random weights; from several measurement sessions; one complete single session follows (README 30.131). Peak memory is noisy (shifts up to 1.6x between sessions).")
    import textwrap
    fig.text(0.01, -0.005, textwrap.fill(nota, 205), fontsize=7.2, color=INK2, ha="left", va="top")
    fig.suptitle(L(f"Jumlah parameter dan lima sumbu, semua data ({nome_m}): PLS-Net, ECN dan {len(presentes) - 2} keluarga pembanding", f"Parameter count and the five axes, all data ({nome_m}): PLS-Net, ECN and {len(presentes) - 2} comparison families"),
                  x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.985), h_pad=2.0, w_pad=1.8)
    rows = [["acc" if True else "", p["fam"], p["variant"], p["par"], p["rec"], p["n"], round(p["acc"], 3), round(p["sd"], 3), round(p["min"], 2), p["antigo"], round(p["mem"]), p["gpu"], p["cpu"], p["lat_fonte"], "|".join(p["stages"])] for p in P]
    rows += [["so_latencia", e["fam"], "", e["par"], "", "", "", "", "", "", "", e["gpu"], e["cpu"], e["lat_fonte"], ""] for e in E]
    with open(OUT / f"fig1_completo_{machine}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["tipo", "familia", "variante", "parametros", "receita", "n", "acc_media", "acc_dp", "tempo_min", "estado_antigo", "mem_MiB", "gpu_eager_ms", "cpu1_ms", "fonte_latencia", "estagios"])
        w.writerows(rows)
    return save(fig, f"fig1_completo_{machine}")


if __name__ == "__main__":
    for m in (sys.argv[1:] or ["5060", "1650"]):
        fig1_completo(m)
