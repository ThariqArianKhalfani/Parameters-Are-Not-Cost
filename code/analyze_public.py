# -*- coding: utf-8 -*-
"""Analisis rekonstruksi model publik (README 21): tabel reproduksi (klaim makalah lawan hasil kami, protokol A), perbandingan protokol B, tabel inferensi, dan grafik
(parameter-akurasi dan latensi-akurasi). Hanya CPU. Membaca results/runs_*.jsonl dan results/public/inference_public.json; menulis results/public/analysis.json dan PNG di results/figures/.
Dapat dijalankan dengan data sebagian (mengabaikan yang belum ada)."""
from __future__ import annotations

import glob
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from common import RESULTS  # noqa: E402

OUT = RESULTS / "public"
FIG = RESULTS / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

SURF, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
C_OURS, C_RES, C_ECN = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "text.color": INK})

# klaim makalah (protokol A): (kunci run, label, params makalah, klaim, SD klaim atau None, sumber)
CLAIMS = [
    ("P1a|he_resnet20_protoA|cifar10", "ResNet-20", 270000, 91.25, None, "He et al. Tabel 6 (terbaik)"),
    ("P1a|he_resnet32_protoA|cifar10", "ResNet-32", 460000, 92.49, None, "He et al. Tabel 6 (terbaik)"),
    ("P1a|he_resnet44_protoA|cifar10", "ResNet-44", 660000, 92.83, None, "He et al. Tabel 6 (terbaik)"),
    ("P1a|he_resnet56_protoA|cifar10", "ResNet-56", 850000, 93.03, None, "He et al. Tabel 6 (terbaik)"),
    ("P3a|thriftynet_T15_protoA|cifar10", "ThriftyNets T=15", 39600, 90.15, 0.42, "ThriftyNets Tabel III (rata-rata 5 run)"),
    ("P3a|thriftynet_T45_protoA|cifar10", "ThriftyNets T=45", 39600, 90.95, 0.45, "ThriftyNets Tabel III (rata-rata 5 run)"),
    ("P2a|ecn_b6_16_34_protoA|cifar10", "ECN blok 6 16/3/4", 35370, 89.92, None, "ECN Tabel 6 (500 epoch)"),
    ("P2d|ecn_b6_64_34_protoA|cifar100", "ECN blok 6 64/3/4", 444900, 76.80, None, "ECN Tabel 7 (500 epoch)"),
]


def read_runs():
    rows = []
    for f in sorted(glob.glob(str(RESULTS / "runs_*.jsonl"))):
        for l in Path(f).read_text(encoding="utf-8").splitlines():
            if l.strip():
                rows.append(json.loads(l))
    return rows


def agg(rs):
    ta = [r["test_acc"] for r in rs]
    n = len(ta)
    m = sum(ta) / n
    sd = st.stdev(ta) if n > 1 else None
    ci = float(stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)) if n > 1 else None
    return {"n": n, "mean": m, "sd": sd, "ci": ci, "seeds": sorted(r["seed"] for r in rs), "tests": ta, "tta": sum(r["test_acc_tta"] for r in rs) / n,
            "val": sum(r["val_acc"] for r in rs) / n, "params_train": rs[0]["params_train"], "params_deploy": rs[0]["params_deploy"], "mac": rs[0]["macs"] / 1e6,
            "train_s": sum(r["train_time_s"] for r in rs) / n, "epoch_s": sum(r["epoch_time_median_s"] for r in rs) / n}


def key_of(r):
    return f"{r['stage']}|{r['tag']}|{r['dataset']}"


def verdict(a, claim):
    if a["n"] >= 3:
        lo, hi = a["mean"] - a["ci"], a["mean"] + a["ci"]
        if lo <= claim <= hi:
            return "tereproduksi (klaim di dalam IK 95%)"
    elif abs(a["mean"] - claim) <= 0.6:
        return "tereproduksi (dalam ±0,6 poin, n<3)"
    return "lebih rendah dari klaim" if a["mean"] < claim else "lebih tinggi dari klaim"


def latency_table():
    p = OUT / "inference_public.json"
    if not p.exists():
        return {}
    d = json.loads(p.read_text(encoding="utf-8"))
    res = {}
    for sid, meta in d["meta"].items():
        vals = {"b1_fp32_eager": [], "b1_fp16_cl_graph": [], "b1_fp16_cl_eager": [], "thr_b256_fp16": [], "mem": []}
        for rnd in d["putaran"]:
            b = rnd[sid]
            vals["b1_fp32_eager"].append(b["fp32|NCHW|eager"]["median_ms"])
            vals["b1_fp16_cl_graph"].append(b["fp16|CL|graph"]["median_ms"])
            vals["b1_fp16_cl_eager"].append(b["fp16|CL|eager"]["median_ms"])
            vals["thr_b256_fp16"].append(b["throughput_img_per_s_b256_CL"]["fp16"])
            vals["mem"].append(b["peak_mem_mib_b1_fp32"])
        res[sid] = {**meta, **{k: st.median(v) for k, v in vals.items()}, "drift_b1_fp32_pct": round(100 * abs(vals["b1_fp32_eager"][0] - vals["b1_fp32_eager"][-1]) / st.median(vals["b1_fp32_eager"]), 1)}
    return res


def fmt(x, d=2):
    return "–" if x is None else f"{x:.{d}f}"


def main():
    rows = read_runs()
    g = defaultdict(list)
    for r in rows:
        g[key_of(r)].append(r)
    A = {k: agg(v) for k, v in g.items()}
    lat = latency_table()
    out = {"reproduksi": [], "protokolB": [], "inferensi": lat}

    # ---------- Q1: reproduksi ----------
    print("== Q1 reproduksi (protokol A): klaim lawan hasil kami ==")
    for key, label, par, claim, csd, src in CLAIMS:
        if key not in A:
            print(f"  {label:<20} belum ada hasil")
            continue
        a = A[key]
        v = verdict(a, claim)
        rec = {"model": label, "klaim": claim, "klaim_sd": csd, "sumber": src, "n": a["n"], "mean": round(a["mean"], 2), "sd": None if a["sd"] is None else round(a["sd"], 2),
               "ci": None if a["ci"] is None else round(a["ci"], 2), "selisih": round(a["mean"] - claim, 2), "putusan": v, "params": a["params_train"], "tta": round(a["tta"], 2), "seeds": a["seeds"]}
        out["reproduksi"].append(rec)
        print(f"  {label:<20} klaim {claim:6.2f} | kami {a['mean']:6.2f} ± {fmt(a['sd'])} (n={a['n']}) | selisih {a['mean'] - claim:+.2f} | {v}")

    # ---------- Q2: protokol B ----------
    B_KEYS = [("pub", "ResNet-20", "P1b|he_resnet20_protoB|cifar10", "ours_none"), ("pub", "ResNet-32", "P1b|he_resnet32_protoB|cifar10", None),
              ("pub", "ResNet-44", "P1b|he_resnet44_protoB|cifar10", None), ("pub", "ResNet-56", "P1b|he_resnet56_protoB|cifar10", None),
              ("pub", "ECN blok 6 16/3/4", "P2b|ecn_b6_16_34_protoB|cifar10", None),
              ("pub", "ResNet-20", "P1c|he_resnet20_protoB|cifar100", None), ("pub", "ResNet-32", "P1c|he_resnet32_protoB|cifar100", None),
              ("pub", "ResNet-44", "P1c|he_resnet44_protoB|cifar100", None), ("pub", "ResNet-56", "P1c|he_resnet56_protoB|cifar100", None),
              ("pub", "ECN blok 6 64/3/4", "P2c|ecn_b6_64_34_protoB|cifar100", None)]
    LAT = {"ResNet-20|cifar10": "pub_resnet20_c10", "ResNet-32|cifar10": "pub_resnet32_c10", "ResNet-44|cifar10": "pub_resnet44_c10", "ResNet-56|cifar10": "pub_resnet56_c10",
           "ECN blok 6 16/3/4|cifar10": "pub_ecn_b6_16_34_c10", "ResNet-20|cifar100": "pub_resnet20_c100", "ResNet-32|cifar100": "pub_resnet32_c100",
           "ResNet-44|cifar100": "pub_resnet44_c100", "ResNet-56|cifar100": "pub_resnet56_c100", "ECN blok 6 64/3/4|cifar100": "pub_ecn_b6_64_34_c100"}
    pts = {"cifar10": [], "cifar100": []}
    for fam, label, key, _ in B_KEYS:
        if key in A:
            ds = key.split("|")[-1]
            pts[ds].append({"fam": "pub", "label": label, "agg": A[key], "lat": lat.get(LAT[f"{label}|{ds}"])})
    # milik kami (protokol B-setara): S6 thrifty (n=5), S8 ref + P3b (T=15), S8 T30 (1 seed), S9 T45 (1 seed), P3b resnettiny, S6 resnettiny C100
    ours = [("cifar10", "ThriftyRes T=15", ["S8|thriftyres_ref|cifar10", "P3b|thriftyres_T15_protoB|cifar10"], "ours_thriftyres_T15_c10"),
            ("cifar10", "ThriftyRes T=30", ["S8|thriftyres_T30|cifar10"], "ours_thriftyres_T30_c10"),
            ("cifar10", "ThriftyRes T=45", ["S9|thriftyres_T45_bs256|cifar10"], "ours_thriftyres_T45_c10"),
            ("cifar10", "ThriftyStyle lama", ["S6|thrifty|R0|cifar10"], "ours_thrifty_old_c10"),
            ("cifar10", "ResNet-tiny", ["P3b|resnettiny_protoB|cifar10"], "ours_resnettiny_c10"),
            ("cifar100", "ResNet-tiny (R0)", ["S6|resnettiny|R0|cifar100"], "ours_resnettiny_c100"),
            ("cifar100", "ResNet-tiny final (KD+CutMix, 50k)", ["S15|resnettiny_KD150_cutmix_50k|cifar100"], "ours_resnettiny_c100")]
    # catatan: "(KD+CutMix, 50k)" dibuang dari label grafik; resep final kami (distilasi + CutMix, 50k data) berbeda dari protokol B, dijelaskan di keterangan gambar.
    for ds, label, keys, lid in ours:
        rs = [r for k in keys for r in g.get(k, [])]
        if rs:
            pts[ds].append({"fam": "ours", "label": label, "agg": agg(rs), "lat": lat.get(lid)})
    out["protokolB"] = {ds: [{"fam": p["fam"], "model": p["label"], "n": p["agg"]["n"], "mean": round(p["agg"]["mean"], 2), "sd": None if p["agg"]["sd"] is None else round(p["agg"]["sd"], 2),
                              "params": p["agg"]["params_deploy"], "mac": round(p["agg"]["mac"], 1), "tta": round(p["agg"]["tta"], 2),
                              "b1_fp32_eager_ms": None if not p["lat"] else round(p["lat"]["b1_fp32_eager"], 3), "b1_fp16_graph_ms": None if not p["lat"] else round(p["lat"]["b1_fp16_cl_graph"], 3),
                              "thr_b256_fp16": None if not p["lat"] else round(p["lat"]["thr_b256_fp16"])} for p in pts[ds]] for ds in pts}
    print("== Q2 protokol B + inferensi ==")
    for ds in pts:
        for p in sorted(pts[ds], key=lambda q: q["agg"]["params_deploy"]):
            a = p["agg"]
            l = p["lat"]
            print(f"  {ds:<9} {p['label']:<36} par {a['params_deploy']:>9,} MAC {a['mac']:7.1f} | acc {a['mean']:6.2f} ± {fmt(a['sd'])} (n={a['n']}) | "
                  + (f"b1 fp32 {l['b1_fp32_eager']:.3f} ms, fp16-graph {l['b1_fp16_cl_graph']:.3f} ms, thr {l['thr_b256_fp16']:.0f}/s" if l else "latensi: belum diukur"))
    (OUT / "analysis.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding="utf-8")

    # ---------- grafik ----------
    # klaim makalah sebagai penanda konteks (x abu-abu): (label tampil atau None, klaim, id arsitektur untuk posisi x). Untuk ThriftyNets, posisi x memakai rekonstruksi kami (proksi).
    CLAIM_PTS = {"cifar10": [(None, 91.25, "pub_resnet20_c10"), (None, 92.49, "pub_resnet32_c10"), (None, 92.83, "pub_resnet44_c10"), (None, 93.03, "pub_resnet56_c10"),
                             ("klaim ECN", 89.92, "pub_ecn_b6_16_34_c10"), ("klaim T=15", 90.15, "ours_thriftyres_T15_c10"),
                             ("klaim T=45", 90.95, "ours_thriftyres_T45_c10")],
                 "cifar100": [("klaim ECN 64/3/4", 76.80, "pub_ecn_b6_64_34_c100"), ("klaim ThriftyNets T=40", 74.37, "ours_thriftyres_T40_c100")]}
    P_TICKS = {"cifar10": [1e4, 3e4, 1e5, 3e5, 1e6], "cifar100": [3e5, 5e5, 1e6]}
    L_TICKS = [0.1, 0.2, 0.5, 1, 2, 5]
    # tata letak label klaim: (dx, dy, ha) per (label, sumbu) agar tidak menabrak label titik kami
    CL_OFF = {("klaim ECN", "params"): (-6, -3, "right"), ("klaim T=15", "params"): (-6, 3, "right"), ("klaim T=45", "params"): (-6, 3, "right"),
              ("klaim ECN", "lat"): (6, -10, "left"), ("klaim T=15", "lat"): (-6, 3, "right"), ("klaim T=45", "lat"): (6, 3, "left"),
              ("klaim ECN 64/3/4", "params"): (6, 3, "left"), ("klaim ThriftyNets T=40", "params"): (6, -9, "left"),
              ("klaim ECN 64/3/4", "lat"): (6, 3, "left"), ("klaim ThriftyNets T=40", "lat"): (-6, 3, "right")}
    BOX = dict(fc=SURF, ec="none", pad=0.6, alpha=0.85)
    PT_OFF = {("ResNet-tiny (R0)", "cifar100"): (6, -13)}   # geser ke bawah agar label kedalaman ResNet-44 di dekatnya tidak tertutup

    def pareto_fig(ds, title_ds, budget):
        P = pts[ds]
        if not P:
            return
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 4.3))
        for ax, xkey, xl in ((a1, "params", "Parameter inferensi (skala log)"), (a2, "lat", "Latensi batch-1, FP16 CUDA graph, ms (skala log)")):
            ax.set_xscale("log")
            ax.grid(True, color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.set_xlabel(xl, fontsize=8.5)
            ax.set_ylabel("Akurasi uji (%)", fontsize=8.5)
            ax.tick_params(labelsize=8, length=3)
            xs = []
            for lab, cl, sid in CLAIM_PTS[ds]:
                m = lat.get(sid)
                if not m:
                    continue
                x = m["params_deploy"] if xkey == "params" else m["b1_fp16_cl_graph"]
                xs.append(x)
                ax.scatter([x], [cl], s=34, marker="x", color=MUTED, linewidths=1.5, zorder=2)
                clustered = ds == "cifar10" and budget and m["params_deploy"] <= budget
                if lab and not (clustered and xkey == "params") and not (clustered and lab == "klaim ECN"):
                    dx, dy, ha = CL_OFF.get((lab, xkey), (5, 2, "left"))
                    ax.annotate(lab, (x, cl), xytext=(dx, dy), textcoords="offset points", fontsize=6.2, color=MUTED, ha=ha, bbox=BOX, zorder=5)
            for p in P:
                a = p["agg"]
                x = a["params_deploy"] if xkey == "params" else (p["lat"]["b1_fp16_cl_graph"] if p["lat"] else None)
                if x is None:
                    continue
                xs.append(x)
                col = C_OURS if p["fam"] == "ours" else (C_ECN if p["label"].startswith("ECN") else C_RES)
                if a["n"] >= 3:   # IK 95% hanya untuk n >= 3 (selaras aturan 21.4); n=2 memberi IK t yang tidak informatif (+-6 poin)
                    ax.errorbar([x], [a["mean"]], yerr=[a["ci"]], fmt="none", ecolor=col, elinewidth=1.3, capsize=2.5, zorder=3)
                    ax.scatter([x], [a["mean"]], s=46, color=col, edgecolors=SURF, linewidths=1.1, zorder=4)
                else:
                    ax.scatter([x], [a["mean"]], s=52, facecolors=SURF, edgecolors=col, linewidths=1.6, zorder=4)
                tight = ds == "cifar10" and budget and a["params_deploy"] <= budget
                if tight and xkey == "params":
                    pass   # klaster <= 40.000 par.: lihat gambar zoom
                elif tight and p["label"].startswith("ECN"):
                    ax.annotate("ECN", (x, a["mean"]), xytext=(6, 5), textcoords="offset points", fontsize=6.6, color=INK2, bbox=BOX, zorder=5)
                elif p["fam"] == "pub" and p["label"].startswith("ResNet-"):
                    ax.annotate(p["label"].split("-")[1], (x, a["mean"]), xytext=(0, 6), textcoords="offset points", fontsize=6.8, color=INK2, ha="center", zorder=5)
                else:
                    ax.annotate(p["label"].replace(" final (KD+CutMix, 50k)", " final"), (x, a["mean"]), xytext=PT_OFF.get((p["label"], ds), (5, -3)), textcoords="offset points", fontsize=6.6, color=INK2, bbox=BOX, zorder=5)
            if xkey == "params" and budget:
                ax.axvline(budget, color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
                xs.append(budget)
                if ds == "cifar10":
                    ax.annotate("semua model ≤ 40 rb par.:\nlihat gambar zoom", (budget, 88.9), xytext=(14, -2), textcoords="offset points", fontsize=6.6, color=INK2, ha="left", va="center",
                                bbox=BOX, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7), zorder=5)
            if xs:
                lo, hi = (min(xs) / 3.0, max(xs) * 2.4) if ds == "cifar10" and xkey == "params" else (min(xs) / 1.5, max(xs) * 2.6)
                ax.set_xlim(lo, hi)
                cand = P_TICKS[ds] if xkey == "params" else L_TICKS
                tk = [t for t in cand if lo <= t <= hi]
                ax.xaxis.set_major_locator(FixedLocator(tk))
                ax.xaxis.set_minor_locator(NullLocator())
                if xkey == "params":
                    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e6:g} jt".replace(".", ",") if v >= 1e6 else f"{v / 1e3:g} rb".replace(".", ",")))
                else:
                    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
        a1.set_title(f"{title_ds}: bobot lawan akurasi", fontsize=9, loc="left", color=INK)
        a2.set_title(f"{title_ds}: waktu inferensi lawan akurasi", fontsize=9, loc="left", color=INK)
        h = [Line2D([], [], marker="o", ls="", color=C_OURS, markersize=7, markeredgecolor=SURF, label="Kami (model kami)"),
             Line2D([], [], marker="o", ls="", color=C_RES, markersize=7, markeredgecolor=SURF, label="ResNet He et al. (kami latih ulang, resep kami)"),
             Line2D([], [], marker="o", ls="", color=C_ECN, markersize=7, markeredgecolor=SURF, label="ECN (kami rekonstruksi dan latih, resep kami)"),
             Line2D([], [], marker="o", ls="", markerfacecolor=SURF, markeredgecolor=INK2, markeredgewidth=1.5, markersize=7, label="1 atau 2 seed (kosong); bar = IK 95% bila n ≥ 3"),
             Line2D([], [], marker="x", ls="", color=MUTED, markeredgewidth=1.5, markersize=6, label="klaim makalah (bukan hasil kami); angka di atas lingkaran oranye = kedalaman ResNet")]
        fig.legend(handles=h, loc="lower center", ncol=1, frameon=False, fontsize=7.2, bbox_to_anchor=(0.5, -0.005))
        fig.tight_layout(rect=(0, 0.22, 1, 1))
        fig.savefig(FIG / f"pareto_public_{ds}.png", dpi=220)
        plt.close(fig)

    pareto_fig("cifar10", "CIFAR-10", 40000)
    pareto_fig("cifar100", "CIFAR-100", 600000)

    # zoom CIFAR-10 <= 40.000 parameter: ECN, ThriftyRes, ThriftyStyle, ResNet-tiny berdesakan di sumbu log penuh, jadi digambar ulang dengan sumbu parameter LINEAR
    def zoom_c10():
        P = [p for p in pts["cifar10"] if p["agg"]["params_deploy"] <= 40000 and p["lat"]]
        if not P:
            return
        # (dx, dy, ha) per (label, sumbu); label klaim memakai nama yang sama dengan CLAIM_PTS
        ZO = {("ECN blok 6 16/3/4", "params"): (7, -11, "left"), ("ThriftyRes T=15", "params"): (0, -14, "center"), ("ThriftyRes T=30", "params"): (-7, 4, "right"),
              ("ThriftyRes T=45", "params"): (7, -3, "left"), ("ThriftyStyle lama", "params"): (7, -3, "left"), ("ResNet-tiny", "params"): (7, -3, "left"),
              ("ECN blok 6 16/3/4", "lat"): (7, -3, "left"), ("ThriftyRes T=15", "lat"): (-7, -12, "right"), ("ThriftyRes T=30", "lat"): (0, 8, "center"),
              ("ThriftyRes T=45", "lat"): (8, -12, "left"), ("ThriftyStyle lama", "lat"): (7, -3, "left"), ("ResNet-tiny", "lat"): (7, -3, "left")}
        ZC = {("klaim ECN", "params"): (-8, 3, "right"), ("klaim T=15", "params"): (6, 7, "left"), ("klaim T=45", "params"): (-7, 3, "right"),
              ("klaim ECN", "lat"): (6, -14, "left"), ("klaim T=15", "lat"): (-7, 5, "right"), ("klaim T=45", "lat"): (7, 3, "left")}
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.9))
        for ax, xkey, xl in ((a1, "params", "Parameter inferensi (skala linear)"), (a2, "lat", "Latensi batch-1, FP16 CUDA graph, ms (skala log)")):
            if xkey == "lat":
                ax.set_xscale("log")
            ax.grid(True, color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.set_xlabel(xl, fontsize=8.5)
            ax.set_ylabel("Akurasi uji (%)", fontsize=8.5)
            ax.tick_params(labelsize=8, length=3)
            for lab, cl, sid in CLAIM_PTS["cifar10"]:
                m = lat.get(sid)
                if not m or not lab or m["params_deploy"] > 40000:
                    continue
                x = m["params_deploy"] if xkey == "params" else m["b1_fp16_cl_graph"]
                ax.scatter([x], [cl], s=34, marker="x", color=MUTED, linewidths=1.5, zorder=2)
                dx, dy, ha = ZC.get((lab, xkey), (5, 2, "left"))
                ax.annotate(lab, (x, cl), xytext=(dx, dy), textcoords="offset points", fontsize=6.4, color=MUTED, ha=ha, bbox=BOX, zorder=5)
            for p in P:
                a = p["agg"]
                x = a["params_deploy"] if xkey == "params" else p["lat"]["b1_fp16_cl_graph"]
                col = C_OURS if p["fam"] == "ours" else (C_ECN if p["label"].startswith("ECN") else C_RES)
                if a["n"] >= 3:
                    ax.errorbar([x], [a["mean"]], yerr=[a["ci"]], fmt="none", ecolor=col, elinewidth=1.3, capsize=2.5, zorder=3)
                    ax.scatter([x], [a["mean"]], s=46, color=col, edgecolors=SURF, linewidths=1.1, zorder=4)
                else:
                    ax.scatter([x], [a["mean"]], s=52, facecolors=SURF, edgecolors=col, linewidths=1.6, zorder=4)
                dx, dy, ha = ZO.get((p["label"], xkey), (6, -3, "left"))
                ax.annotate((f"{p['label']} ({a['mean']:.2f})".replace(".", ",") if xkey == "params" else ("ECN" if p["label"].startswith("ECN") else p["label"])), (x, a["mean"]), xytext=(dx, dy), textcoords="offset points", fontsize=6.5, color=INK2, ha=ha, bbox=BOX, zorder=5)
            ax.set_ylim(86.0, 91.6)
            if xkey == "params":
                ax.axvline(40000, color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
                ax.set_xlim(33000, 42000)
                ax.xaxis.set_major_locator(FixedLocator([35000, 37500, 40000]))
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e3:g} rb".replace(".", ",")))
            else:
                ax.set_xlim(0.08, 3.2)
                ax.xaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.5, 1, 2]))
                ax.xaxis.set_minor_locator(NullLocator())
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
        a1.set_title("CIFAR-10 di anggaran 40.000 par.: bobot lawan akurasi", fontsize=8.6, loc="left", color=INK)
        a2.set_title("waktu inferensi lawan akurasi", fontsize=8.6, loc="left", color=INK)
        h = [Line2D([], [], marker="o", ls="", color=C_OURS, markersize=7, markeredgecolor=SURF, label="Kami (model kami)"),
             Line2D([], [], marker="o", ls="", color=C_ECN, markersize=7, markeredgecolor=SURF, label="ECN (kami rekonstruksi dan latih, resep kami)"),
             Line2D([], [], marker="o", ls="", markerfacecolor=SURF, markeredgecolor=INK2, markeredgewidth=1.5, markersize=7, label="1 atau 2 seed (kosong); bar = IK 95% bila n ≥ 3"),
             Line2D([], [], marker="x", ls="", color=MUTED, markeredgewidth=1.5, markersize=6, label="klaim makalah (bukan hasil kami); ThriftyNets diletakkan pada rekonstruksi kami")]
        fig.legend(handles=h, loc="lower center", ncol=1, frameon=False, fontsize=7.2, bbox_to_anchor=(0.5, -0.005))
        fig.tight_layout(rect=(0, 0.19, 1, 1))
        fig.savefig(FIG / "pareto_public_cifar10_zoom.png", dpi=220)
        plt.close(fig)

    zoom_c10()

    # dumbbell reproduksi
    R = out["reproduksi"]
    if R:
        fig, ax = plt.subplots(figsize=(7.2, 0.5 * len(R) + 1.6))
        for i, r in enumerate(R[::-1]):
            ax.plot([r["klaim"], r["mean"]], [i, i], color=AXIS, lw=1.6, zorder=1)
            ax.scatter([r["klaim"]], [i], s=60, facecolors=SURF, edgecolors=INK2, linewidths=1.6, zorder=3)
            col = C_OURS
            if r["ci"] and r["n"] >= 3:
                ax.errorbar([r["mean"]], [i], xerr=[r["ci"]], fmt="none", ecolor=col, elinewidth=1.3, capsize=2.5, zorder=3)
            ax.scatter([r["mean"]], [i], s=60, color=col, edgecolors=SURF, linewidths=1.1, zorder=4)
            ax.text(max(r["klaim"], r["mean"]) + 0.25, i, f"{r['selisih']:+.2f} poin", va="center", fontsize=7.6, color=INK2)
        ax.set_yticks(range(len(R)))
        ax.set_yticklabels([f"{r['model']} ({'C100' if '64/3/4' in r['model'] else 'C10'})" for r in R[::-1]], fontsize=8)
        ax.set_xlabel("Akurasi uji (%)", fontsize=8.5)
        ax.grid(True, axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(handles=[Line2D([], [], marker="o", ls="", markerfacecolor=SURF, markeredgecolor=INK2, markeredgewidth=1.6, markersize=7, label="klaim makalah"),
                           Line2D([], [], marker="o", ls="", color=C_OURS, markersize=7, markeredgecolor=SURF, label="hasil kami di GPU ini (bar = IK 95% bila n ≥ 3)")], loc="lower left", frameon=False, fontsize=7.6)
        fig.tight_layout()
        fig.savefig(FIG / "reproduksi_klaim.png", dpi=220)
        plt.close(fig)
    print("selesai: results/public/analysis.json dan results/figures/*.png")


if __name__ == "__main__":
    main()

