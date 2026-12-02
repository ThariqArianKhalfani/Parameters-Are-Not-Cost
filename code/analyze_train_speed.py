# -*- coding: utf-8 -*-
"""Kecepatan latih sebagai sumbu uji (README 27). Hanya CPU, membaca berkas hasil yang sudah ada. ANALISIS DESKRIPTIF PASCA-DATA (n=1).
Kelompok yang waktu latihnya bersih: G1 dan G2 (GTX 1650, fp32, protokol B, 200 epoch, SATU proses pada satu waktu). Kelompok RTX 5060 lain (Q, P) dilatih dengan sampai 3 proses bersamaan,
sehingga waktu latihnya terdistorsi dan TIDAK dipakai. Latensi inferensi dari inference_g_5060.json (batch 1, FP16, CUDA graph; README 21.3).
Dua keluaran: results/public/analysis_train_speed.json dan results/figures/fig_train_speed.png."""
import json
import statistics as st
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

sys.path.insert(0, str(Path(__file__).parent))
import make_big_figs as M  # noqa: E402
import analyze_g1 as G1  # noqa: E402

RES = M.ROOT / "results"
PUB = RES / "public"
SPEC = {"cifar10": ("G1", "runs_G1_1650.jsonl", "CIFAR-10 (G1)"), "cifar100": ("G2", "runs_G2_1650.jsonl", "CIFAR-100 (G2)")}
COMP = 1.0       # "hasil sebanding" = selisih akurasi uji mutlak <= 1,0 poin (ditetapkan setelah melihat data eksplorasi; dikunci untuk uji konfirmatori di README 27)


def load(fn):
    p = RES / fn
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def lat_map():
    d = json.loads((PUB / "inference_g_5060.json").read_text(encoding="utf-8"))
    out = {}
    for sid in d["meta"]:
        v = [rnd[sid]["fp16|CL|graph"]["median_ms"] for rnd in d["putaran"] if sid in rnd and "fp16|CL|graph" in rnd[sid]]
        if v:
            out[sid] = st.median(v)
    return out


def points(ds):
    stage, fn, _ = SPEC[ds]
    lat = lat_map()
    pts = []
    for r in load(fn):
        pts.append({"name": G1.label(r), "fam": r["model"], "ecn": r["model"] == "ecn", "params": r["params_deploy"], "acc": r["test_acc"], "min": r["train_time_s"] / 60, "s_epoch": r["epoch_time_median_s"],
                    "macs": r["macs"] / 1e6, "img_s": r["imgs_per_s"], "peak_mib": r["peak_mem_train_mib"], "lat": lat.get(f"{r['stage']}_{r['tag']}"), "eager": not r.get("cuda_graph", True)})
    return pts


def dominated(p, pts):
    for q in pts:
        if q is not p and q["min"] <= p["min"] and q["acc"] >= p["acc"] and (q["min"] < p["min"] or q["acc"] > p["acc"]):
            return q
    return None


def analyse(ds):
    pts = points(ds)
    front = sorted([p for p in pts if dominated(p, pts) is None], key=lambda p: p["min"])
    ours = [p for p in pts if not p["ecn"]]
    ecn = [p for p in pts if p["ecn"]]
    pairs = []
    for a in sorted(ours, key=lambda p: p["acc"]):
        for b in sorted(ecn, key=lambda p: p["acc"]):
            if abs(b["acc"] - a["acc"]) <= COMP:
                pairs.append({"ours": a["name"], "ecn": b["name"], "acc_ours": a["acc"], "acc_ecn": b["acc"], "d_acc": a["acc"] - b["acc"], "min_ours": a["min"], "min_ecn": b["min"], "ratio_time": b["min"] / a["min"],
                              "par_ours": a["params"], "par_ecn": b["params"], "ratio_par": a["params"] / b["params"], "lat_ours": a["lat"], "lat_ecn": b["lat"],
                              "ratio_lat": (b["lat"] / a["lat"]) if a["lat"] and b["lat"] else None, "fam_ours": a["fam"],
                              "macs_ours": a["macs"], "macs_ecn": b["macs"], "ratio_macs": b["macs"] / a["macs"], "s_mmac_ours": a["s_epoch"] / a["macs"], "s_mmac_ecn": b["s_epoch"] / b["macs"],
                              "ratio_permac": (b["s_epoch"] / b["macs"]) / (a["s_epoch"] / a["macs"]), "img_s_ours": a["img_s"], "img_s_ecn": b["img_s"]})
    ecn_dom = [{"ecn": b["name"], "dominated_by": dominated(b, pts)["name"]} for b in ecn if dominated(b, pts) is not None and not dominated(b, pts)["ecn"]]
    return {"n": len(pts), "points": pts, "front": front, "pairs": pairs, "ecn_dominated_by_ours": ecn_dom}


def figure(res):
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.5))
    MK = {"resnettiny": ("o", "ResNet-tiny"), "repnet": ("h", "RepNet"), "thriftyres": ("^", "ThriftyRes T=15")}
    for ax, ds in zip(axes, ("cifar10", "cifar100")):
        r = res[ds]
        ax.set_xscale("log")
        ax.grid(True, color=M.GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fx = [(p["min"], p["acc"]) for p in r["front"]]
        ax.plot([x for x, _ in fx], [y for _, y in fx], color=M.INK2, lw=1.4, ls=(0, (5, 3)), zorder=3)
        for p in r["points"]:
            if p["ecn"]:
                ax.scatter([p["min"]], [p["acc"]], marker="s", s=34, facecolors=M.SURF, edgecolors=M.C_ECN, linewidths=1.5, zorder=5)
            else:
                ax.scatter([p["min"]], [p["acc"]], marker=MK[p["fam"]][0], s=38, color=M.C_OURS, edgecolors=M.SURF, linewidths=0.7, zorder=6)
        ax.set_title(SPEC[ds][2] + ", GTX 1650 fp32, 200 epoch, 1 seed", fontsize=7.4, loc="left", color=M.INK)
        ax.set_xlabel("Waktu latih per run (menit, skala log)", fontsize=7.6)
        ax.xaxis.set_major_locator(FixedLocator([8, 15, 30, 60, 120, 240]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("Akurasi uji (%)", fontsize=7.6)
    h = [Line2D([], [], marker="o", ls="", color=M.C_OURS, markersize=5, label="kami: ResNet-tiny"), Line2D([], [], marker="h", ls="", color=M.C_OURS, markersize=5, label="kami: RepNet"),
         Line2D([], [], marker="^", ls="", color=M.C_OURS, markersize=5, label="kami: ThriftyRes T=15"), Line2D([], [], marker="s", ls="", markerfacecolor=M.SURF, markeredgecolor=M.C_ECN, markeredgewidth=1.4, markersize=5.5, label="ECN publik"),
         Line2D([], [], color=M.INK2, lw=1.3, ls=(0, (5, 3)), label="batas Pareto (waktu, akurasi)")]
    fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, fontsize=6.6, handlelength=1.4, columnspacing=1.0)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.93, bottom=0.26, wspace=0.22)
    fig.savefig(M.FIG / "fig_train_speed.png", dpi=200)
    plt.close(fig)


def main():
    res = {ds: analyse(ds) for ds in SPEC}
    (PUB / "analysis_train_speed.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    for ds in res:
        r = res[ds]
        print(f"\n== {SPEC[ds][2]}: {r['n']} run; batas Pareto (waktu latih, akurasi): {len(r['front'])} titik, milik kami: {sum(1 for p in r['front'] if not p['ecn'])}")
        for p in r["front"]:
            print(f"   {'ECN ' if p['ecn'] else 'KAMI'} {p['name']:<28} {p['min']:7.1f} mnt  acc {p['acc']:.2f}  par {p['params']:>7,}")
        print(f"   ECN yang didominasi model kami (waktu lebih pendek DAN akurasi >=): {len(r['ecn_dominated_by_ours'])} dari {sum(1 for p in r['points'] if p['ecn'])}")
        for e in r["ecn_dominated_by_ours"]:
            print(f"      {e['ecn']}  <-  {e['dominated_by']}")
        print(f"   pasangan sebanding (|selisih akurasi| <= {COMP}): {len(r['pairs'])}")
        for q in r["pairs"]:
            lat = "-" if q["ratio_lat"] is None else f"{q['ratio_lat']:.1f}x"
            print(f"      {q['ours']:<26} {q['acc_ours']:.2f} {q['min_ours']:5.1f}m | {q['ecn']:<22} {q['acc_ecn']:.2f} {q['min_ecn']:6.1f}m | waktu latih {q['ratio_time']:.1f}x lebih cepat, params {q['ratio_par']:.1f}x, inferensi {lat}, d_acc {q['d_acc']:+.2f}")
        if r["pairs"]:
            print(f"   median rasio waktu latih ECN/kami pada pasangan sebanding: {st.median(q['ratio_time'] for q in r['pairs']):.1f}x (min {min(q['ratio_time'] for q in r['pairs']):.1f}x, maks {max(q['ratio_time'] for q in r['pairs']):.1f}x)")
    for ds in res:
        fast = [q for q in res[ds]["pairs"] if q["fam_ours"] != "thriftyres"]
        slow = [q for q in res[ds]["pairs"] if q["fam_ours"] == "thriftyres"]
        res[ds]["ringkas"] = {"n_pairs_flat": len(fast), "ratio_time_min": min(q["ratio_time"] for q in fast), "ratio_time_max": max(q["ratio_time"] for q in fast), "ratio_time_median": st.median(q["ratio_time"] for q in fast),
                              "ratio_macs_median": st.median(q["ratio_macs"] for q in fast), "ratio_permac_median": st.median(q["ratio_permac"] for q in fast), "ratio_par_median": st.median(q["ratio_par"] for q in fast),
                              "ratio_lat_median": st.median(q["ratio_lat"] for q in fast if q["ratio_lat"]), "n_pairs_thrifty": len(slow),
                              "thrifty_ratio_time_min": min((q["ratio_time"] for q in slow), default=None), "thrifty_ratio_time_max": max((q["ratio_time"] for q in slow), default=None)}
        k = res[ds]["ringkas"]
        print(f"\n{ds}: pasangan model datar (RepNet/ResNet-tiny) {k['n_pairs_flat']}: waktu latih {k['ratio_time_min']:.1f}x sampai {k['ratio_time_max']:.1f}x (median {k['ratio_time_median']:.1f}x) = MAC median {k['ratio_macs_median']:.2f}x * waktu-per-MAC median {k['ratio_permac_median']:.2f}x; params kami {k['ratio_par_median']:.1f}x ECN; inferensi median {k['ratio_lat_median']:.1f}x; ThriftyRes {k['n_pairs_thrifty']} pasangan: {k['thrifty_ratio_time_min']}-{k['thrifty_ratio_time_max']}")
    (PUB / "analysis_train_speed.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    figure(res)
    print("\nselesai: results/public/analysis_train_speed.json dan results/figures/fig_train_speed.png")


if __name__ == "__main__":
    main()
