# -*- coding: utf-8 -*-
"""Grafik besar (satu halaman penuh di laporan Word): bobot-akurasi dan latensi-akurasi, dengan GARIS penelitian lain.
Hanya CPU. Membaca results/public/analysis.json (dari analyze_public.py) dan titik literatur (angka yang dibaca dari PDF di papers/, sama dengan report_progress/make_figs.py).
Garis pada grafik bobot:
  (1) rata-rata penelitian lain = regresi linear akurasi terhadap log10(parameter) atas SEMUA titik literatur yang dipublikasikan (garis miring, pita +-1 simpangan sisa);
  (2) batas terbaik penelitian lain (frontier) = akurasi terbaik yang pernah dipublikasikan pada parameter <= x (garis patah yang menghubungkan titik frontier).
Garis pada grafik latensi: hanya frontier (literatur tidak melaporkan latensi; regresi dari 5 titik dua keluarga arsitektur tidak bermakna).
Menulis results/figures/big_*.png dan results/public/big_lines.json (angka garis dan selisih tiap model, dibaca oleh sec8.js)."""
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

ROOT = Path(__file__).resolve().parent.parent
ANA = json.loads((ROOT / "results" / "public" / "analysis.json").read_text(encoding="utf-8"))
INF = ANA["inferensi"]
FIG = ROOT / "results" / "figures"

SURF, INK, INK2, MUTED, GRID, AXIS, HEADBG = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#eef1f6"
C_OURS, C_RES, C_ECN = "#2a78d6", "#eb6834", "#1baf7a"
avail = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((f for f in ("Segoe UI", "Arial", "DejaVu Sans") if f in avail), "DejaVu Sans")
plt.rcParams.update({"font.family": FONT, "font.size": 8.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
                     "text.color": INK, "figure.facecolor": SURF, "axes.facecolor": SURF})
BOX = dict(fc=SURF, ec="none", pad=0.6, alpha=0.85)
TCRIT = {3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571}


def idn(x, d=2):
    return f"{x:.{d}f}".replace(".", ",")


def sg(x, d=2):
    return ("+" if x >= 0 else "−") + idn(abs(x), d)


# ---------------------------------------------------------------- titik literatur (dibaca dari PDF; sumber: ThriftyNets Tabel III/IV, He et al. Tabel 6, ECN Tabel 4/6/7)
OTH10 = [("ResNet-110", 1.7e6, 93.57), ("FitNet", 1.6e6, 91.10), ("SANet", 980e3, 95.52), ("Pruned ShuffleNets", 879e3, 93.05), ("DenseNet-BC", 800e3, 95.49), ("Pruned MobileNet", 671e3, 91.53),
         ("Wide-ResNet", 564e3, 93.15), ("IRKNets", 320e3, 92.82), ("ResNet-20", 270e3, 91.25), ("3-state Recurrent ResNet", 121e3, 92.53), ("Fully Recurrent ResNet", 39.7e3, 87.00),
         ("Tiny ResNet", 43.6e3, 86.72), ("Tiny DenseNet-BC", 39.6e3, 87.81), ("ResNet-32", 460e3, 92.49), ("ResNet-44", 660e3, 92.83), ("ResNet-56", 850e3, 93.03),
         ("CondenseNet-94", 330e3, 95.00), ("CondenseNet-86", 520e3, 95.00), ("DenseNet-40 pruned", 660e3, 94.81), ("ResNet-56 pruned", 730e3, 93.06), ("ResNet-164-B pruned", 1.21e6, 94.73),
         ("ThriftyNets T=15", 39600, 90.15), ("ThriftyNets T=45", 39600, 90.95)]
ECN10_B6 = [(19514, 88.59), (35370, 89.92), (66986, 91.02), (64106, 91.47), (117450, 93.36), (223754, 93.87), (228554, 93.59), (421770, 94.87), (806666, 94.82)]
ECN10_B5 = [(9066, 84.56), (17090, 87.90), (32946, 89.35), (28362, 89.78), (55418, 91.04), (108762, 92.64), (97674, 92.25), (195818, 93.96), (389034, 94.54)]
ECN10_2000 = [(421770, 95.24)]
OTH100 = [("FitNet", 2.5e6, 64.96), ("ResNet-164", 1.7e6, 75.67), ("IRKNets", 1.4e6, 79.15), ("SANet", 1.01e6, 77.39), ("DenseNet-BC", 800e3, 77.73), ("Wide-ResNet", 600e3, 69.11),
          ("CondenseNet-94", 330e3, 75.92), ("CondenseNet-86", 520e3, 76.36), ("DenseNet-40 pruned", 660e3, 74.72), ("ResNet-164-B pruned", 1.21e6, 76.09), ("ThriftyNets T=40", 600e3, 74.37)]
ECN100_B6 = [(25364, 61.95), (41220, 64.86), (72836, 66.71), (75716, 69.44), (129060, 71.34), (235364, 73.22), (251684, 74.25), (444900, 76.80), (829796, 76.93)]
ECN100_B5 = [(14916, 54.88), (22940, 59.96), (38796, 63.21), (39972, 64.85), (67028, 67.61), (120372, 70.36), (120804, 70.23), (218948, 73.70), (412164, 75.38)]
ECN100_2000 = [(444900, 78.99)]
LIT = {"cifar10": [(n, p, a, "lit") for n, p, a in OTH10] + [("ECN klaim", p, a, "ecn") for p, a in ECN10_B6 + ECN10_B5 + ECN10_2000],
       "cifar100": [(n, p, a, "lit") for n, p, a in OTH100] + [("ECN klaim", p, a, "ecn") for p, a in ECN100_B6 + ECN100_B5 + ECN100_2000]}

LAB2SID = {("cifar10", "ResNet-20"): "pub_resnet20_c10", ("cifar10", "ResNet-32"): "pub_resnet32_c10", ("cifar10", "ResNet-44"): "pub_resnet44_c10", ("cifar10", "ResNet-56"): "pub_resnet56_c10",
           ("cifar10", "ECN blok 6 16/3/4"): "pub_ecn_b6_16_34_c10", ("cifar10", "ThriftyRes T=15"): "ours_thriftyres_T15_c10", ("cifar10", "ThriftyRes T=30"): "ours_thriftyres_T30_c10",
           ("cifar10", "ThriftyRes T=45"): "ours_thriftyres_T45_c10", ("cifar10", "ThriftyStyle lama"): "ours_thrifty_old_c10", ("cifar10", "ResNet-tiny"): "ours_resnettiny_c10",
           ("cifar100", "ResNet-20"): "pub_resnet20_c100", ("cifar100", "ResNet-32"): "pub_resnet32_c100", ("cifar100", "ResNet-44"): "pub_resnet44_c100", ("cifar100", "ResNet-56"): "pub_resnet56_c100",
           ("cifar100", "ECN blok 6 64/3/4"): "pub_ecn_b6_64_34_c100", ("cifar100", "ResNet-tiny (R0)"): "ours_resnettiny_c100", ("cifar100", "ResNet-tiny final (KD+CutMix, 50k)"): "ours_resnettiny_c100"}
SHORT = {"ECN blok 6 16/3/4": "ECN 16/3/4", "ECN blok 6 64/3/4": "ECN 64/3/4", "ResNet-tiny final (KD+CutMix, 50k)": "ResNet-tiny final‡", "ResNet-tiny (R0)": "ResNet-tiny (R0)"}
# klaim makalah pada latensi yang kami ukur (ThriftyNets diletakkan pada rekonstruksi kami = proksi)
CLAIM_LAT = {"cifar10": [("klaim ResNet-20", 91.25, "pub_resnet20_c10"), ("klaim ResNet-32", 92.49, "pub_resnet32_c10"), ("klaim ResNet-44", 92.83, "pub_resnet44_c10"), ("klaim ResNet-56", 93.03, "pub_resnet56_c10"),
                         ("klaim ECN", 89.92, "pub_ecn_b6_16_34_c10"), ("klaim ThriftyNets T=15", 90.15, "ours_thriftyres_T15_c10"), ("klaim ThriftyNets T=45", 90.95, "ours_thriftyres_T45_c10")],
             "cifar100": [("klaim ECN 64/3/4", 76.80, "pub_ecn_b6_64_34_c100"), ("klaim ThriftyNets T=40", 74.37, "ours_thriftyres_T40_c100")]}
BUDGET = {"cifar10": 40000, "cifar100": 600000}
TITLE = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100"}


def model_points(ds):
    out = []
    for e in ANA["protokolB"][ds]:
        m = INF[LAB2SID[(ds, e["model"])]]
        ci = TCRIT[e["n"]] * e["sd"] / math.sqrt(e["n"]) if e["n"] >= 3 and e["sd"] else None
        out.append({"name": SHORT.get(e["model"], e["model"]), "raw": e["model"], "fam": e["fam"], "acc": e["mean"], "n": e["n"], "ci": ci, "par": m["params_deploy"], "lat": m["b1_fp16_cl_graph"]})
    return out


def k2_point():
    """Titik K2 (ECN blok 6 64/3/4 pada CIFAR-100 dengan jalur akhir kami: KD + CutMix + 50.000 gambar) dari results/runs_K2_w0.jsonl; None bila belum ada. Rata-rata n seed; IK95 hanya n >= 3."""
    p = ROOT / "results" / "runs_K2_w0.jsonl"
    if not p.exists():
        return None
    rs = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rs:
        return None
    t = [r["test_acc"] for r in rs]
    n = len(t)
    sd = float(np.std(t, ddof=1)) if n > 1 else None
    ci = TCRIT[n] * sd / math.sqrt(n) if n >= 3 and sd is not None else None
    return {"name": "ECN + jalur kami (K2)", "raw": "K2", "fam": "pub", "acc": float(np.mean(t)), "n": n, "ci": ci, "par": rs[0]["params_deploy"], "lat": None}


def lit_lines(ds):
    L = LIT[ds]
    x = np.log10([p for _, p, _, _ in L])
    y = np.array([a for _, _, a, _ in L])
    b, a0 = np.polyfit(x, y, 1)
    res = y - (a0 + b * x)
    sd = float(np.std(res, ddof=2))
    front = []
    best = -1e9
    for _, p, a, _ in sorted(L, key=lambda t: (t[1], -t[2])):
        if a > best:
            best = a
            front.append((p, a))
    return {"a": float(a0), "b": float(b), "sd": sd, "n": len(L), "front": front}


def avg_at(ln, par):
    return ln["a"] + ln["b"] * math.log10(par)


def front_at(ln, par):
    ys = [a for p, a in ln["front"] if p <= par]
    return max(ys) if ys else None


def lat_frontier(ds, pts):
    ref = [(INF[sid]["b1_fp16_cl_graph"], acc, nm) for nm, acc, sid in CLAIM_LAT[ds]] + [(p["lat"], p["acc"], p["name"]) for p in pts if p["fam"] == "pub"]
    ref.sort(key=lambda t: (t[0], -t[1]))
    front, best = [], -1e9
    for l, a, nm in ref:
        if a > best:
            best = a
            front.append((l, a))
    return front, ref


def lat_front_at(ref, lat):
    ys = [a for l, a, _ in ref if l <= lat]
    return max(ys) if ys else None


def layout(nrows):
    fig = plt.figure(figsize=(6.6, 8.1))
    ht = 0.215 * (nrows + 1) + 0.5
    leg = 0.66
    gs = GridSpec(3, 1, height_ratios=[8.1 - ht - leg - 0.55, leg, ht], hspace=0.2, figure=fig)
    ax, axl, axt = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    axl.axis("off")
    return fig, ax, axl, axt


def style(ax, xlabel):
    ax.set_xscale("log")
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel("Akurasi uji (%)", fontsize=9)
    ax.tick_params(labelsize=8.5, length=3)


def pfmt(v, _=None):
    return f"{v / 1e6:g} jt".replace(".", ",") if v >= 1e6 else f"{v / 1e3:g} rb".replace(".", ",")


def draw_table(ax, header, rows, colw):
    ax.axis("off")
    tb = ax.table(cellText=rows, colLabels=header, cellLoc="right", colWidths=colw, bbox=[0, 0, 1, 1])
    tb.auto_set_font_size(False)
    tb.set_fontsize(7.6)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_linewidth(0.6)
        if c == 0:
            cell.set_text_props(ha="left")
            cell._loc = "left"
        if r == 0:
            cell.set_facecolor(HEADBG)
            cell.set_text_props(weight="bold", color=INK)
        else:
            cell.set_facecolor(SURF)
            cell.set_text_props(color=INK2)


def colour(p):
    return C_OURS if p["fam"] == "ours" else (C_ECN if p["name"].startswith("ECN") else C_RES)


def draw_models(ax, pts, xkey, offs, skip=lambda p: False):
    for p in pts:
        x = p[xkey]
        col = colour(p)
        if p["n"] >= 3 and p["ci"]:
            ax.errorbar([x], [p["acc"]], yerr=[p["ci"]], fmt="none", ecolor=col, elinewidth=1.4, capsize=3, zorder=4)
            ax.scatter([x], [p["acc"]], s=62, color=col, edgecolors=SURF, linewidths=1.2, zorder=5)
        else:
            ax.scatter([x], [p["acc"]], s=70, facecolors=SURF, edgecolors=col, linewidths=1.8, zorder=5)
        if skip(p):
            continue
        dx, dy, ha = offs.get(p["name"], (7, -3, "left"))
        ax.annotate(p["name"], (x, p["acc"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.6, color=INK2, ha=ha, bbox=BOX, zorder=6)


def legend_handles(kind):
    h = [Line2D([], [], marker="o", ls="", color=MUTED, markersize=5, alpha=0.8, label="titik penelitian lain (angka yang mereka publikasikan)")]
    if kind == "weight":
        h += [Line2D([], [], color=INK, lw=1.8, label="rata-rata penelitian lain (regresi akurasi lawan log parameter)"),
              Line2D([], [], color=INK2, lw=1.4, ls=(0, (5, 3)), label="batas terbaik penelitian lain (frontier)")]
    else:
        h += [Line2D([], [], marker="x", ls="", color=MUTED, markersize=6, markeredgewidth=1.5, label="klaim makalah pada latensi yang kami ukur"),
              Line2D([], [], color=INK2, lw=1.4, ls=(0, (5, 3)), label="batas terbaik (klaim dan model publik yang kami ukur)")]
    h += [Line2D([], [], marker="o", ls="", color=C_RES, markersize=7, markeredgecolor=SURF, label="ResNet He et al. (kami latih, resep kami)"),
          Line2D([], [], marker="o", ls="", color=C_ECN, markersize=7, markeredgecolor=SURF, label="ECN (kami rekonstruksi dan latih, resep kami)"),
          Line2D([], [], marker="o", ls="", color=C_OURS, markersize=7, markeredgecolor=SURF, label="model kami"),
          Line2D([], [], marker="o", ls="", markerfacecolor=SURF, markeredgecolor=INK2, markeredgewidth=1.6, markersize=7, label="1 atau 2 seed (kosong); bar = IK 95% bila n ≥ 3")]
    return h


OFF_W = {"cifar10": {"ResNet-44": (-8, 7, "right"), "ResNet-56": (8, -5, "left")}, "cifar100": {"ResNet-tiny (R0)": (-9, 7, "right"), "ECN 64/3/4": (-7, 6, "right"), "ResNet-tiny final‡": (7, 4, "left"), "ResNet-32": (-8, -9, "right"), "ResNet-44": (9, -4, "left"), "ResNet-56": (9, -3, "left"), "ECN + jalur kami (K2)": (-10, 9, "right"), "ECN + jalur kami (K2) n=1": (-10, 9, "right"), "ECN + jalur kami (K2) n=2": (-10, 9, "right")}}
OFF_L = {"cifar10": {"ResNet-44": (-8, 8, "right"), "ResNet-56": (9, -3, "left"), "ECN 16/3/4": (7, 6, "left"), "ThriftyRes T=15": (7, -10, "left"), "ThriftyRes T=30": (0, 9, "center"), "ThriftyRes T=45": (8, -12, "left")},
         "cifar100": {"ResNet-tiny (R0)": (8, 9, "left"), "ECN 64/3/4": (8, -3, "left")}}
OFF_Z = {"ECN 16/3/4": (7, -12, "left"), "ThriftyRes T=15": (0, -15, "center"), "ThriftyRes T=30": (-8, 5, "right"), "ThriftyRes T=45": (8, -3, "left"), "ThriftyStyle lama": (8, -3, "left"), "ResNet-tiny": (8, -3, "left")}


def fig_weight(ds, zoom=False, out=None, include_k2=False):
    pts = model_points(ds)
    kp = k2_point() if (include_k2 and ds == "cifar100") else None
    if kp:
        pts.append(kp)
    ln = lit_lines(ds)
    budget = BUDGET[ds]
    nrows = len([p for p in pts if not (zoom and p["par"] > budget)])
    fig, ax, axl, axt = layout(nrows)
    style(ax, "Parameter inferensi (skala log)")
    L = LIT[ds]
    xs = np.array([p for _, p, _, _ in L])
    ax.scatter(xs, [a for _, _, a, _ in L], s=22, color=MUTED, alpha=0.55, linewidths=0, zorder=2)
    # garis rata-rata (miring) dan pita +- 1 simpangan sisa
    xl = np.logspace(math.log10(xs.min() * 0.9), math.log10(xs.max() * 1.1), 100)
    yl = ln["a"] + ln["b"] * np.log10(xl)
    ax.fill_between(xl, yl - ln["sd"], yl + ln["sd"], color=MUTED, alpha=0.13, linewidth=0, zorder=1)
    ax.plot(xl, yl, color=INK, lw=1.9, zorder=3)
    fx, fy = zip(*ln["front"])
    ax.plot(fx, fy, color=INK2, lw=1.5, ls=(0, (5, 3)), zorder=3, marker="D", markersize=3.2)
    draw_models(ax, pts, "par", OFF_W[ds] if not zoom else OFF_Z, skip=(lambda p: p["par"] <= budget) if (ds == "cifar10" and not zoom) else (lambda p: False))
    if kp:
        ax.scatter([kp["par"]], [kp["acc"]], marker="*", s=260, color=C_ECN, edgecolors=INK, linewidths=1.0, zorder=7)
    if zoom:
        ax.set_xscale("linear")
        ax.set_xlim(33000, 42000)
        ax.set_ylim(86.0, 91.6)
        ax.xaxis.set_major_locator(FixedLocator([34000, 36000, 38000, 40000, 42000]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e3:g} rb"))
        ax.set_xlabel("Parameter inferensi (skala linear, hanya model ≤ 40.000 par.)", fontsize=9)
        ax.axvline(budget, color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
        for n_, p_, a_, k_ in L:
            if 33000 <= p_ <= 42000 and a_ >= 86.0:
                dx, dy = (7, 4)
                ax.annotate(n_ if k_ == "lit" else "ECN klaim", (p_, a_), xytext=(dx, dy), textcoords="offset points", fontsize=6.8, color=MUTED, bbox=BOX, zorder=2)
    else:
        ax.set_xlim(*((8e3, 3.5e6) if ds == "cifar10" else (1.1e4, 5e6)))
        ax.set_ylim(*((84.0, 96.6) if ds == "cifar10" else (52.0, 80.8)))
        ax.xaxis.set_major_locator(FixedLocator([1e4, 3e4, 1e5, 3e5, 1e6, 3e6]))
        ax.xaxis.set_major_formatter(FuncFormatter(pfmt))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.axvline(budget, color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
        ax.text(budget * 1.04, ax.get_ylim()[0] + 0.3, f"anggaran {budget:,}".replace(",", ".") + " par.", fontsize=7.4, color=INK2, rotation=90, va="bottom", ha="left")
        if ds == "cifar10":
            ax.annotate("semua model ≤ 40 rb par.:\nlihat gambar zoom", (budget, 88.3), xytext=(16, -2), textcoords="offset points", fontsize=7.4, color=INK2, ha="left", va="center", bbox=BOX,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7), zorder=6)
    ax.set_title(f"{TITLE[ds]}: bobot lawan akurasi" + (" (zoom)" if zoom else "") + f" — garis rata-rata: akurasi ≈ {idn(ln['a'], 1)} + {idn(ln['b'], 2)}·log10(par.)", fontsize=8.6, loc="left", color=INK)
    axl.legend(handles=legend_handles("weight"), loc="center", ncol=2, frameon=False, fontsize=7.2, handlelength=1.8, columnspacing=1.2)
    # tabel selisih terhadap garis
    rows = []
    for p in sorted(pts, key=lambda q: q["par"]):
        if zoom and p["par"] > budget:
            continue
        av, fr = avg_at(ln, p["par"]), front_at(ln, p["par"])
        rows.append([p["name"] + ("" if p["n"] >= 3 else f" (n={p['n']})"), f"{p['par']:,}".replace(",", "."), idn(p["acc"]), sg(p["acc"] - av), "–" if fr is None else sg(p["acc"] - fr)])
    draw_table(axt, ["Model (resep kami)", "Parameter", "Akurasi", "Selisih vs rata-rata", "Selisih vs frontier"], rows, [0.36, 0.16, 0.13, 0.18, 0.17])
    axt.set_title("Selisih akurasi terhadap garis penelitian lain (poin; + = di atas garis)", fontsize=8.2, loc="left", color=INK2, pad=5)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.965, bottom=0.025)
    fig.savefig(FIG / (out or f"big_{ds}_weight.png"), dpi=200)
    plt.close(fig)
    return {"ds": ds, "avg": {k: ln[k] for k in ("a", "b", "sd", "n")}, "front": ln["front"],
            "rows": [{"name": p["name"], "n": p["n"], "par": p["par"], "acc": p["acc"], "d_avg": p["acc"] - avg_at(ln, p["par"]), "d_front": None if front_at(ln, p["par"]) is None else p["acc"] - front_at(ln, p["par"])} for p in pts]}


def fig_latency(ds):
    pts = model_points(ds)
    front, ref = lat_frontier(ds, pts)
    fig, ax, axl, axt = layout(len(pts))
    style(ax, "Latensi batch-1, FP16 CUDA graph, ms (skala log)")
    for nm, acc, sid in CLAIM_LAT[ds]:
        x = INF[sid]["b1_fp16_cl_graph"]
        ax.scatter([x], [acc], s=44, marker="x", color=MUTED, linewidths=1.7, zorder=2)
        if not nm.startswith("klaim ResNet"):   # klaim ResNet ditandai × saja (legenda); label-label itu bertumpuk dengan label model
            ax.annotate(nm, (x, acc), xytext=(7, 5), textcoords="offset points", fontsize=7.0, color=MUTED, bbox=BOX, zorder=3)
    fx, fy = zip(*front)
    ax.plot(fx, fy, color=INK2, lw=1.5, ls=(0, (5, 3)), zorder=3, marker="D", markersize=3.2)
    draw_models(ax, pts, "lat", OFF_L[ds])
    lats = [INF[s]["b1_fp16_cl_graph"] for _, _, s in CLAIM_LAT[ds]] + [p["lat"] for p in pts]
    ax.set_xlim(min(lats) / 1.5, max(lats) * 2.3)
    tk = [t for t in (0.1, 0.2, 0.5, 1, 2, 5) if min(lats) / 1.5 <= t <= max(lats) * 2.3]
    ax.xaxis.set_major_locator(FixedLocator(tk))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(*((85.5, 95.0) if ds == "cifar10" else (67.0, 78.0)))
    ax.set_title(f"{TITLE[ds]}: waktu inferensi lawan akurasi — garis = batas terbaik yang diketahui", fontsize=8.6, loc="left", color=INK)
    axl.legend(handles=legend_handles("lat"), loc="center", ncol=2, frameon=False, fontsize=7.2, handlelength=1.8, columnspacing=1.2)
    rows = []
    for p in sorted(pts, key=lambda q: q["lat"]):
        fr = lat_front_at(ref, p["lat"])
        rows.append([p["name"] + ("" if p["n"] >= 3 else f" (n={p['n']})"), idn(p["lat"], 3), idn(p["acc"]), "–" if fr is None else sg(p["acc"] - fr)])
    draw_table(axt, ["Model (resep kami)", "Latensi (ms)", "Akurasi", "Selisih vs frontier"], rows, [0.40, 0.18, 0.18, 0.24])
    axt.set_title("Selisih akurasi terhadap batas terbaik pada latensi yang sama atau lebih rendah (poin)", fontsize=8.2, loc="left", color=INK2, pad=5)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.965, bottom=0.025)
    fig.savefig(FIG / f"big_{ds}_latency.png", dpi=200)
    plt.close(fig)
    return {"ds": ds, "front": front, "rows": [{"name": p["name"], "n": p["n"], "lat": p["lat"], "acc": p["acc"], "d_front": None if lat_front_at(ref, p["lat"]) is None else p["acc"] - lat_front_at(ref, p["lat"])} for p in pts]}


def main():
    out = {"weight": {}, "latency": {}}
    out["weight"]["cifar10"] = fig_weight("cifar10")
    out["weight"]["cifar10_zoom"] = fig_weight("cifar10", zoom=True, out="big_cifar10_zoom.png")
    out["weight"]["cifar100"] = fig_weight("cifar100")
    out["latency"]["cifar10"] = fig_latency("cifar10")
    out["latency"]["cifar100"] = fig_latency("cifar100")
    fig_weight("cifar100", out="big_cifar100_weight_k2.png", include_k2=True)   # versi dengan titik K2 (bagian 12 laporan); tidak masuk big_lines.json
    (ROOT / "results" / "public" / "big_lines.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    for ds in ("cifar10", "cifar100"):
        a = out["weight"][ds]["avg"]
        print(f"{ds}: garis rata-rata akurasi = {a['a']:.2f} + {a['b']:.2f}*log10(par), sd sisa {a['sd']:.2f}, n={a['n']} titik")
        for r in out["weight"][ds]["rows"]:
            print(f"   {r['name']:<22} par {r['par']:>8,} acc {r['acc']:.2f} (n={r['n']}) | vs rata-rata {r['d_avg']:+.2f} | vs frontier " + ("-" if r["d_front"] is None else f"{r['d_front']:+.2f}"))
        for r in out["latency"][ds]["rows"]:
            print(f"   [lat] {r['name']:<22} lat {r['lat']:.3f} acc {r['acc']:.2f} | vs frontier " + ("-" if r["d_front"] is None else f"{r['d_front']:+.2f}"))
    print("selesai: results/figures/big_*.png dan results/public/big_lines.json")


if __name__ == "__main__":
    main()
