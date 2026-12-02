# -*- coding: utf-8 -*-
"""Camada comum das figuras do PLS-Net (README 30.127): dados lidos DIRETO dos run/jsons ja gravados (nenhum numero digitado a mao), estilo (skill dataviz: superficie #fcfcfb, tinta #0b0b0b/#52514e, grade hairline solida,
marcadores >= 8 px com anel da superficie, linhas 2 px) e textos em indonesio ('id') ou ingles ('en'). Cores por ENTIDADE e fixas em todas as figuras: PLS-Net azul #2a78d6 (slot 1), ECN laranja #eb6834 (slot 2),
ResNet-8 aqua #1baf7a (slot 3); os demais modelos cinza neutro com marcador proprio e rotulo direto. Paleta validada (scripts/validate_palette.js --pairs all --mode light: tudo PASS; contraste do aqua 2,74:1 -> rotulos diretos e tabela CSV).
"""
from __future__ import annotations

import contextlib
import glob
import io
import json
import os
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import analyze_q1 as q  # noqa: E402
import common as C  # noqa: E402

LANG = os.environ.get("FIG_LANG", "id")
SURF, INK, INK2, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1", "#c9c8c3"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
# Warna per ENTITAS (README 30.157; divalidasi: merah, biru, toska lulus uji buta warna): merah HANYA untuk PLS-Net agar model kami menonjol
C_PLS, C_ECN, C_R8 = "#c8102e", "#1baf7a", "#2a78d6"
GRAY_D, GRAY_M, GRAY_L = "#5d5c57", "#8f8e88", "#a8a7a1"
OUT = C.RESULTS / "figures_pls" / LANG
OUT.mkdir(parents=True, exist_ok=True)

TXT = {  # chave: (id, en)
    "acc": ("Akurasi uji (%)", "Test accuracy (%)"), "min": ("Waktu latih (menit; skala log)", "Training time (min; log scale)"),
    "gpu": ("Latensi GPU eager, batch 1 (ms; log)", "GPU eager latency, batch 1 (ms; log)"), "cpu": ("Latensi CPU 1 utas (ms; log)", "CPU latency, 1 thread (ms; log)"),
    "mem": ("Memori puncak latih (MiB)", "Peak training memory (MiB)"), "macs": ("MACs (juta; log)", "MACs (millions; log)"), "par": ("Parameter inferensi (skala log)", "Inference parameters (log scale)"),
    "pls": ("PLS-Net", "PLS-Net"), "ecn": ("ECN", "ECN"), "rt": ("ResNet-tiny", "ResNet-tiny"), "rp": ("RepNet", "RepNet"), "r8": ("ResNet-8", "ResNet-8"),
    "better_up": ("lebih tinggi lebih baik", "higher is better"), "better_down": ("lebih rendah lebih baik", "lower is better"),
}


def t(k):
    return TXT[k][0 if LANG == "id" else 1]


def L(id_, en):
    return id_ if LANG == "id" else en


plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-", "font.size": 8.5, "axes.titlesize": 9.5, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 8, "figure.dpi": 100, "savefig.dpi": 220})

# ------------------------------------------------------------------ dados
ROWS5060 = [r for r in q.load() if "5060" in r.get("gpu", "") and r["dataset"] == "cifar10"]
ROWS1650 = [r for r in q.load() if "1650" in r.get("gpu", "") and not r["stage"].startswith(("XZ", "XA"))]
for _f in sorted(glob.glob(str(C.RESULTS / "pc1650" / "runs_X[ZA]*.jsonl"))):
    ROWS1650 += [json.loads(_l) for _l in open(_f, encoding="utf-8") if _l.strip()]
LAT5060 = json.loads((C.RESULTS / "latency_xz_5060.json").read_text(encoding="utf-8"))["entradas"]
PUB = C.RESULTS / "public"


def pick(rows, specs, ep=None):
    """specs: lista de (estagio, tag[, conjunto de seeds]); junta os run (um por seed; a primeira fonte vence)."""
    out = {}
    for sp in specs:
        stg, tag = sp[0], sp[1]
        seeds = sp[2] if len(sp) > 2 else None
        for r in rows:
            if r["stage"] == stg and r["tag"] == tag and (seeds is None or r["seed"] in seeds) and (ep is None or r["epochs"] == ep):
                out.setdefault(r["seed"], r)
    return [out[k] for k in sorted(out)]


def stats(rs):
    if not rs:
        return None
    a = [r["test_acc"] for r in rs]
    return {"n": len(rs), "acc": st.mean(a), "sd": st.stdev(a) if len(a) > 1 else 0.0, "min": st.mean(r["train_time_s"] for r in rs) / 60, "mem": st.mean(r["peak_mem_train_mib"] for r in rs),
            "par": rs[0]["params_deploy"], "macs": rs[0]["macs"] / 1e6}


def lat(key):
    e = LAT5060.get(f"cifar10|{key}")
    if not e:
        return None, None
    return e["gpu"]["fp32|NCHW|eager"]["median_ms"], e["cpu"]["threads1"]["median_ms"]


def with_lat(s, key):
    if s is None:
        return None
    g, c = lat(key)
    return {**s, "gpu": g, "cpu": c}


def style_ax(ax, grid_y=True, grid_x=False):
    ax.set_axisbelow(True)
    if grid_y:
        ax.grid(axis="y", color=GRID, linewidth=0.6)
    if grid_x:
        ax.grid(axis="x", color=GRID, linewidth=0.6)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(length=2.5, width=0.6, labelsize=7.5)


def kfmt(v, pos=None):
    return f"{v / 1000:g}K" if v < 1e6 else f"{v / 1e6:g}M"


def save(fig, name):
    p = OUT / f"{name}.png"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print("  gerada", p.name)
    return p
