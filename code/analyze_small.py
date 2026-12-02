# -*- coding: utf-8 -*-
"""Analisis blok 5-15 rb parameter CIFAR-10 (README 22). Hanya CPU. Aturan putusan = README 22.4 (dikunci sebelum data).
Membaca results/runs_Q*.jsonl (+ inference_small.json bila ada), menulis results/public/analysis_small.json dan dua grafik penuh-halaman:
  results/figures/big_small_weight.png   (bobot lawan akurasi, 4 rb sampai 60 rb; garis penelitian lain)
  results/figures/big_small_latency.png  (latensi batch-1 lawan akurasi)
Jalankan dengan keluaran dialihkan ke berkas (jangan dipotong dengan Select-Object -First)."""
import glob
import json
import math
import statistics as st
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
import make_big_figs as M  # noqa: E402  (titik literatur, garis, gaya grafik; membaca analysis.json saat impor)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

ROOT = M.ROOT
RES = ROOT / "results"
OUT = RES / "public" / "analysis_small.json"
CAPS = {"S5": 5250, "S10": 10500, "S15": 15750}
STYLE = {  # keluarga: (label, penanda, kelompok)
    "ecn_b5": ("ECN blok 5 (skala 1/2)", "o", "publik"), "ecn_b6": ("ECN blok 6 (skala 1/2)", "s", "publik"), "ecn_b5_paper": ("ECN blok 5 16/1/2 (konfigurasi makalah)", "*", "publik"),
    "thriftyres_T15": ("ThriftyRes T=15", "^", "kami"), "thriftyres_T30": ("ThriftyRes T=30", "D", "kami"), "thriftyres_T45": ("ThriftyRes T=45", "v", "kami"),
    "thrifty_lama": ("ThriftyStyle lama", "P", "kami"), "resnettiny": ("ResNet-tiny", "X", "kami"), "repnet": ("RepNet", "h", "kami")}
SHORTN = {"ecn_b5": "ECN5", "ecn_b6": "ECN6", "ecn_b5_paper": "ECN5-makalah", "thriftyres_T15": "Thr T15", "thriftyres_T30": "Thr T30", "thriftyres_T45": "Thr T45", "thrifty_lama": "Style", "resnettiny": "ResNet-tiny", "repnet": "RepNet"}
TCRIT = lambda n: float(stats.t.ppf(0.975, n - 1))  # noqa: E731


def interp_claim(par):
    """Garis log-linear antara dua klaim ECN yang mengapit rentang (9.066 par. = 84,56; 17.090 par. = 87,90). BUKAN titik yang dipublikasikan: pembanding tambahan agar 'frontier' yang datar
    antara 9.066 dan 17.090 (hanya satu titik publik di rentang itu) tidak melebih-lebihkan posisi model di sekitar 15 rb."""
    return 84.56 + (87.90 - 84.56) * math.log10(par / 9066) / math.log10(17090 / 9066)


def load():
    rows = []
    for f in sorted(glob.glob(str(RES / "runs_Q1*.jsonl"))):          # hanya blok Q1 (bukan Q2s dari GTX 1650, yang dianalisis terpisah)
        with open(f, encoding="utf-8") as fh:
            rows += [json.loads(l) for l in fh if l.strip()]
    rows = [r for r in rows if str(r.get("stage", "")).startswith("Q1")]
    return rows


def key_of(r):
    slot = r["stage"].split("_")[-1]
    if r["stage"] == "Q1c":
        return None
    return slot, r["tag"][:-(len(slot) + 1)]


def agg(rs):
    t = [r["test_acc"] for r in rs]
    v = [r["val_acc"] for r in rs]
    n = len(t)
    sd = st.stdev(t) if n > 1 else None
    return {"n": n, "mean": st.mean(t), "sd": sd, "ci": (TCRIT(n) * sd / math.sqrt(n)) if n >= 3 and sd is not None else None, "val": st.mean(v), "val_seed0": next((r["val_acc"] for r in rs if r["seed"] == 0), None),
            "test_seed0": next((r["test_acc"] for r in rs if r["seed"] == 0), None), "seeds": sorted(r["seed"] for r in rs), "params": rs[0]["params_deploy"], "macs_juta": round(rs[0]["macs"] / 1e6, 2),
            "size": rs[0]["model_size"], "epoch_s": st.median([r["epoch_time_median_s"] for r in rs]), "tests": t}


def welch(a, b):
    """Selisih a - b dengan IK 95% (t Welch). a, b: daftar akurasi uji per seed."""
    na, nb = len(a), len(b)
    d = st.mean(a) - st.mean(b)
    va, vb = st.variance(a) / na, st.variance(b) / nb
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (na - 1) + vb ** 2 / (nb - 1)) if se > 0 else na + nb - 2
    tc = float(stats.t.ppf(0.975, df))
    return d, d - tc * se, d + tc * se, df


def verdict(d, lo, hi, params_ours, params_pub):
    if d >= 0.5 and lo > 0:
        v = "kami unggul"
        if params_ours > 1.05 * params_pub:
            v += " (dengan parameter lebih banyak: bukan kemenangan pada sumbu bobot)"
        return v
    if d <= -0.5 and hi < 0:
        return "publik unggul"
    return "tidak terselesaikan"


def load_inf(name="inference_small.json"):
    p = RES / "public" / name
    if not p.exists():
        return {}
    d = json.loads(p.read_text(encoding="utf-8"))
    out = {}
    for sid, meta in d["meta"].items():
        g = [rnd[sid]["fp16|CL|graph"]["median_ms"] for rnd in d["putaran"]]
        thr = [rnd[sid]["throughput_img_per_s_b256_CL"]["fp16"] for rnd in d["putaran"]]
        e32 = [rnd[sid]["fp32|NCHW|eager"]["median_ms"] for rnd in d["putaran"] if "median_ms" in rnd[sid]["fp32|NCHW|eager"]]
        out[sid] = {**meta, "lat": st.median(g), "lat_rounds": g, "drift_pct": round(100 * abs(g[0] - g[-1]) / st.median(g), 1), "thr": st.median(thr), "lat32_eager": st.median(e32) if e32 else None,
                    "gpu": d.get("gpu"), "torch": d.get("torch")}
    return out


def table_rows(ag):
    """Baris tabel grafik: semua ECN dan dua model kami terbaik (menurut validasi rata-rata) per slot; sisanya hanya di tabel laporan."""
    rows = []
    for slot in CAPS:
        fams = [(f, a) for (s, f), a in ag.items() if s == slot]
        ecn = [x for x in fams if STYLE[x[0]][2] == "publik"]
        ours = sorted([x for x in fams if STYLE[x[0]][2] == "kami"], key=lambda x: -x[1]["val"])[:2]
        rows += [((slot, f), a) for f, a in ecn + ours]
    return sorted(rows, key=lambda kv: kv[1]["params"])


def main():
    rows = load()
    inf = load_inf()
    groups = {}
    for r in rows:
        k = key_of(r)
        if k:
            groups.setdefault(k, []).append(r)
    ag = {k: agg(v) for k, v in groups.items()}
    lit = M.lit_lines("cifar10")
    res = {"slots": {}, "q1c": None, "avg_line": {k: lit[k] for k in ("a", "b", "sd", "n")}, "n_runs": len(rows), "inf": inf,
           "inf1650": load_inf("inference_small_1650.json")}
    for slot in CAPS:
        fams = {fam: ag[(slot, fam)] for (s, fam) in ag if s == slot}
        for fam, a in fams.items():
            a["lat"] = (inf.get(f"q_{fam}_{slot}") or {}).get("lat")
            a["thr"] = (inf.get(f"q_{fam}_{slot}") or {}).get("thr")
            a["d_avg"] = a["mean"] - M.avg_at(lit, a["params"])
            fr = M.front_at(lit, a["params"])
            a["d_front"] = None if fr is None else a["mean"] - fr
            a["d_interp"] = None if not (9066 <= a["params"] <= 17090) else a["mean"] - interp_claim(a["params"])
        entry = {"cap": CAPS[slot], "fams": fams, "pub_best": None, "ours_best": None, "race": None}
        adv = {f: a for f, a in fams.items() if a["n"] >= 3}
        pub = {f: a for f, a in adv.items() if STYLE[f][2] == "publik"}
        ours = {f: a for f, a in adv.items() if STYLE[f][2] == "kami"}
        if pub:
            entry["pub_best"] = max(pub, key=lambda f: pub[f]["val"])
        if ours:
            entry["ours_best"] = max(ours, key=lambda f: ours[f]["val"])
        if entry["pub_best"] and entry["ours_best"]:
            p, o = pub[entry["pub_best"]], ours[entry["ours_best"]]
            d, lo, hi, df = welch(o["tests"], p["tests"])
            entry["race"] = {"diff": d, "lo": lo, "hi": hi, "df": df, "verdict": verdict(d, lo, hi, o["params"], p["params"]), "params_ratio": o["params"] / p["params"]}
            # pembanding tambahan (tidak untuk putusan): kami terbaik lawan SETIAP ECN yang maju
            entry["race_all"] = {f: dict(zip(("diff", "lo", "hi", "df"), welch(o["tests"], pub[f]["tests"]))) for f in pub}
        res["slots"][slot] = entry
    c = [r for r in rows if r["stage"] == "Q1c"]
    if c:
        r = c[0]
        dq = r["test_acc"] - 84.56
        res["q1c"] = {"test": r["test_acc"], "val": r["val_acc"], "claim": 84.56, "diff": dq, "params": r["params_deploy"], "reproduced": abs(dq) <= 0.6, "epochs": r["epochs"],
                      "label": "tereproduksi (klaim dalam ±0,6)" if abs(dq) <= 0.6 else ("lebih tinggi dari klaim (di luar ±0,6)" if dq > 0 else "lebih rendah dari klaim (di luar ±0,6)")}
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    # ---------------- teks ringkas
    print(f"{len(rows)} run terbaca. Garis rata-rata: {lit['a']:.2f} + {lit['b']:.2f}*log10(par), sd {lit['sd']:.2f}")
    for slot, e in res["slots"].items():
        print(f"== {slot} (batas {e['cap']})")
        for fam, a in sorted(e["fams"].items(), key=lambda t: -t[1]["mean"]):
            lat = "" if a["lat"] is None else f" lat {a['lat']:.3f} ms"
            ci = "" if a["ci"] is None else f" ±{a['ci']:.2f}"
            fr = "-" if a["d_front"] is None else f"{a['d_front']:+.2f}"
            ip = "-" if a["d_interp"] is None else f"{a['d_interp']:+.2f}"
            print(f"   {fam:<16} size {a['size']!s:>3} par {a['params']:>6,} n={a['n']} test {a['mean']:.2f}{ci} val {a['val']:.2f} | vs rata-rata {a['d_avg']:+.2f} vs frontier {fr} vs interp.klaim {ip} | {a['macs_juta']} MMAC{lat}")
        if e["race"]:
            r_ = e["race"]
            print(f"   >> publik terbaik {e['pub_best']} vs kami terbaik {e['ours_best']}: selisih {r_['diff']:+.2f} IK95 [{r_['lo']:+.2f}, {r_['hi']:+.2f}] df {r_['df']:.1f} -> {r_['verdict']}")
    if res["q1c"]:
        q = res["q1c"]
        print(f"Q1c ECN 9.066 par. protokol makalah: uji {q['test']:.2f} vs klaim 84,56 (selisih {q['diff']:+.2f}) -> {q['label']}")
    figures(res, ag, inf, lit)


# ------------------------------------------------------------------------------------------------ grafik
FIG_H = 9.0
EAR_TAB = ("ECN 16/3/4", "ThriftyRes T=15", "ThriftyRes T=30", "ThriftyRes T=45", "ResNet-tiny")   # model 35-40 rb yang ikut di tabel (semua ikut di grafik)
FAM_LEG = {"ecn_b5": "ECN blok 5 (publik)", "ecn_b6": "ECN blok 6 (publik)", "ecn_b5_paper": "ECN 5 16/1/2, makalah (publik)", "thriftyres_T15": "ThriftyRes T=15 (kami)",
           "thriftyres_T30": "ThriftyRes T=30 (kami)", "thriftyres_T45": "ThriftyRes T=45 (kami)", "thrifty_lama": "ThriftyStyle lama (kami)", "resnettiny": "ResNet-tiny (kami)", "repnet": "RepNet (kami)"}


def layout2(nrows, leg=0.95):
    from matplotlib.gridspec import GridSpec
    fig = plt.figure(figsize=(6.6, FIG_H))
    ht = 0.2 * (nrows + 1) + 0.45
    gs = GridSpec(3, 1, height_ratios=[FIG_H - ht - leg - 0.5, leg, ht], hspace=0.24, figure=fig)
    ax, axl, axt = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    axl.axis("off")
    return fig, ax, axl, axt


def earlier_points():
    """Model CIFAR-10 35-40 rb dari blok sebelumnya (protokol B, README 21), sebagai kelanjutan kurva ke kanan."""
    out = []
    for e in M.ANA["protokolB"]["cifar10"]:
        if e["params"] <= 45000:
            m = M.INF[M.LAB2SID[("cifar10", e["model"])]]
            out.append({"name": M.SHORT.get(e["model"], e["model"]), "fam": e["fam"], "acc": e["mean"], "n": e["n"], "sd": e["sd"], "par": m["params_deploy"], "lat": m["b1_fp16_cl_graph"]})
    return out


def fig_weight(res, ag, lit):
    ear = earlier_points()
    adv = [(slot, fam, a) for (slot, fam), a in ag.items() if a["n"] >= 3]
    cand = [(slot, fam, a) for (slot, fam), a in ag.items() if a["n"] < 3]
    rows_tab = table_rows(ag)
    ear_tab = [p for p in ear if p["name"] in EAR_TAB]
    nrows = len(rows_tab) + len(ear_tab)
    fig, ax, axl, axt = layout2(nrows)
    M.style(ax, "Parameter inferensi (skala log)")
    L = M.LIT["cifar10"]
    xs = np.array([p for _, p, _, _ in L])
    inr = [(p, a) for _, p, a, _ in L if p <= 60000]
    ax.scatter([p for p, _ in inr], [a for _, a in inr], s=24, color=M.MUTED, alpha=0.6, linewidths=0, zorder=2)
    xl = np.logspace(math.log10(3600), math.log10(60000), 100)
    yl = lit["a"] + lit["b"] * np.log10(xl)
    ax.fill_between(xl, yl - lit["sd"], yl + lit["sd"], color=M.MUTED, alpha=0.13, linewidth=0, zorder=1)
    dmin = xs.min()
    ex = xl[xl <= dmin]
    ax.plot(xl[xl >= dmin], yl[xl >= dmin], color=M.INK, lw=1.9, zorder=3)
    ax.plot(ex, lit["a"] + lit["b"] * np.log10(ex), color=M.INK, lw=1.4, ls=(0, (1, 2)), zorder=3)
    fx = [(p, a) for p, a in lit["front"] if p <= 60000]
    ax.plot([p for p, _ in fx], [a for _, a in fx], color=M.INK2, lw=1.5, ls=(0, (5, 3)), marker="D", markersize=3.2, zorder=3)
    for slot, fam, a in cand:   # kandidat 1 seed: kecil dan pucat
        lab, mk, grp = STYLE[fam]
        ax.scatter([a["params"]], [a["mean"]], s=26, marker=mk, facecolors="none", edgecolors=M.C_ECN if grp == "publik" else M.C_OURS, linewidths=0.9, alpha=0.5, zorder=4)
    for slot, fam, a in sorted(adv, key=lambda t: t[2]["params"]):
        lab, mk, grp = STYLE[fam]
        col = M.C_ECN if grp == "publik" else M.C_OURS
        ax.errorbar([a["params"]], [a["mean"]], yerr=[a["ci"]], fmt="none", ecolor=col, elinewidth=1.2, capsize=2.5, zorder=5)
        ax.scatter([a["params"]], [a["mean"]], s=64 if mk != "*" else 120, marker=mk, color=col, edgecolors=M.SURF, linewidths=1.0, zorder=6)
    for p in ear:
        col = M.C_OURS if p["fam"] == "ours" else (M.C_ECN if p["name"].startswith("ECN") else M.C_RES)
        if p["n"] >= 3 and p["sd"]:
            ax.errorbar([p["par"]], [p["acc"]], yerr=[M.TCRIT[p["n"]] * p["sd"] / math.sqrt(p["n"])], fmt="none", ecolor=col, elinewidth=1.2, capsize=2.5, zorder=5)
            ax.scatter([p["par"]], [p["acc"]], s=48, color=col, edgecolors=M.SURF, linewidths=1.0, zorder=6)
        else:
            ax.scatter([p["par"]], [p["acc"]], s=54, facecolors=M.SURF, edgecolors=col, linewidths=1.6, zorder=6)
    # kurva ECN dan kurva kami terbaik per slot (rata-rata n=3)
    for who, c in (("pub_best", M.C_ECN), ("ours_best", M.C_OURS)):
        pts = [(res["slots"][s]["fams"][res["slots"][s][who]]["params"], res["slots"][s]["fams"][res["slots"][s][who]]["mean"]) for s in CAPS if res["slots"][s][who]]
        if len(pts) >= 2:
            ax.plot(*zip(*sorted(pts)), color=c, lw=1.1, alpha=0.7, zorder=4)
    ax.set_xlim(3600, 62000)
    ax.set_ylim(76.0, 92.0)
    ax.xaxis.set_major_locator(FixedLocator([4000, 5000, 7000, 10000, 15000, 20000, 30000, 40000, 60000]))
    ax.xaxis.set_major_formatter(FuncFormatter(M.pfmt))
    ax.xaxis.set_minor_locator(NullLocator())
    for xv, nm in ((5000, "5 rb"), (10000, "10 rb"), (15000, "15 rb")):
        ax.axvline(xv, color=M.GRID, lw=1.0, zorder=0)
    ax.set_title("CIFAR-10, 5 sampai 15 rb parameter: bobot lawan akurasi (sementara jika banyak n=1)", fontsize=8.4, loc="left", color=M.INK)
    h = [Line2D([], [], marker="o", ls="", color=M.MUTED, markersize=5, alpha=0.8, label="titik penelitian lain"),
         Line2D([], [], color=M.INK, lw=1.8, label="rata-rata penelitian lain (titik-titik = ekstrapolasi)"),
         Line2D([], [], color=M.INK2, lw=1.4, ls=(0, (5, 3)), label="batas terbaik penelitian lain")]
    for fam in STYLE:
        lab, mk, grp = STYLE[fam]
        h.append(Line2D([], [], marker=mk, ls="", color=M.C_ECN if grp == "publik" else M.C_OURS, markersize=7 if mk != "*" else 10, markeredgecolor=M.SURF, label=FAM_LEG[fam]))
    h.append(Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor=M.MUTED, markersize=6, label="pucat = 1 seed; terisi + bar = n ≥ 3"))
    axl.legend(handles=h, loc="center", ncol=3, frameon=False, fontsize=6.3, handlelength=1.4, columnspacing=0.9)

    def ip(a_par, a_acc):
        return "–" if not (9066 <= a_par <= 17090) else M.sg(a_acc - interp_claim(a_par))
    trows = []
    for (slot, fam), a in rows_tab:
        trows.append([f"{SHORTN[fam]} (ukuran {a['size']})" + ("" if a["n"] >= 3 else f" (n={a['n']})"), f"{a['params']:,}".replace(",", "."), M.idn(a["mean"]), M.sg(a["d_avg"]),
                      "–" if a["d_front"] is None else M.sg(a["d_front"]), ip(a["params"], a["mean"])])
    for p in sorted(ear_tab, key=lambda q: q["par"]):
        av, fr = M.avg_at(lit, p["par"]), M.front_at(lit, p["par"])
        trows.append([p["name"] + ("" if p["n"] >= 3 else f" (n={p['n']})"), f"{p['par']:,}".replace(",", "."), M.idn(p["acc"]), M.sg(p["acc"] - av), "–" if fr is None else M.sg(p["acc"] - fr), "–"])
    M.draw_table(axt, ["Model (resep kami)", "Parameter", "Akurasi", "vs rata-rata", "vs frontier", "vs interp. ECN"], trows, [0.31, 0.13, 0.11, 0.14, 0.14, 0.17])
    axt.set_title("Selisih terhadap garis penelitian lain (poin; + = di atas; penjelasan kolom di keterangan gambar)", fontsize=7.4, loc="left", color=M.INK2, pad=5)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.965, bottom=0.025)
    fig.savefig(M.FIG / "big_small_weight.png", dpi=200)
    plt.close(fig)


def fig_latency(res, ag, inf):
    if not inf:
        return
    pts = []
    for (slot, fam), a in ag.items():
        lat = (inf.get(f"q_{fam}_{slot}") or {}).get("lat")
        if lat is not None:
            pts.append((slot, fam, a, lat))
    anchors = [(sid, inf[sid]) for sid in ("pub_resnet20_c10", "pub_ecn_b6_16_34_c10", "ours_resnettiny_c10") if sid in inf]
    adv = [p for p in pts if p[2]["n"] >= 3]
    fig, ax, axl, axt = layout2(len(adv))
    M.style(ax, "Latensi batch-1, FP16 CUDA graph, ms (skala log)")
    # klaim makalah ECN 9.066 par. pada latensi yang kami ukur
    pk = [p for p in pts if p[1] == "ecn_b5_paper"]
    if pk:
        ax.scatter([pk[0][3]], [84.56], s=48, marker="x", color=M.MUTED, linewidths=1.7, zorder=2)
        ax.annotate("klaim ECN 9.066 par. (84,56)", (pk[0][3], 84.56), xytext=(-8, -14), textcoords="offset points", fontsize=7.0, color=M.MUTED, ha="right", bbox=M.BOX, zorder=3)
    for slot, fam, a, lat in pts:
        lab, mk, grp = STYLE[fam]
        col = M.C_ECN if grp == "publik" else M.C_OURS
        if a["n"] >= 3:
            ax.errorbar([lat], [a["mean"]], yerr=[a["ci"]], fmt="none", ecolor=col, elinewidth=1.2, capsize=2.5, zorder=5)
            ax.scatter([lat], [a["mean"]], s=64 if mk != "*" else 120, marker=mk, color=col, edgecolors=M.SURF, linewidths=1.0, zorder=6)
        else:
            ax.scatter([lat], [a["mean"]], s=26, marker=mk, facecolors="none", edgecolors=col, linewidths=0.9, alpha=0.5, zorder=4)
    # batas terbaik pada latensi: model publik yang kami ukur (ECN, jangkar ResNet-20) + klaim 9.066
    ref = [(lat, a["mean"]) for _, fam, a, lat in adv if STYLE[fam][2] == "publik"] + ([(pk[0][3], 84.56)] if pk else [])   # batas hanya dari model publik DI DALAM rentang parameter (ResNet-20 269 rb par. hanya titik rujukan di luar anggaran)
    ref.sort(key=lambda t: (t[0], -t[1]))
    front, best = [], -1e9
    for l_, a_ in ref:
        if a_ > best:
            best = a_
            front.append((l_, a_))
    ax.plot(*zip(*front), color=M.INK2, lw=1.5, ls=(0, (5, 3)), marker="D", markersize=3.2, zorder=3)
    ax.scatter([m["lat"] for sid, m in anchors if sid == "pub_resnet20_c10"], [92.42], s=40, marker="o", color=M.C_RES, edgecolors=M.SURF, zorder=5)
    lats = [p[3] for p in pts] + [m["lat"] for _, m in anchors]
    ax.set_xlim(min(lats) / 1.4, max(lats) * 1.6)
    tk = [t for t in (0.05, 0.1, 0.2, 0.5, 1, 2) if min(lats) / 1.4 <= t <= max(lats) * 1.6]
    ax.xaxis.set_major_locator(FixedLocator(tk))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(74.0, 93.5)
    ax.set_title("CIFAR-10, 5 sampai 15 rb parameter: waktu inferensi lawan akurasi (garis = batas terbaik yang diketahui)", fontsize=8.0, loc="left", color=M.INK)
    h = [Line2D([], [], marker="x", ls="", color=M.MUTED, markersize=6, markeredgewidth=1.5, label="klaim makalah pada latensi yang kami ukur"),
         Line2D([], [], color=M.INK2, lw=1.4, ls=(0, (5, 3)), label="batas terbaik di rentang ini (ECN hasil latih kita dan klaim 9.066)"),
         Line2D([], [], marker="o", ls="", color=M.C_RES, markersize=7, markeredgecolor=M.SURF, label="ResNet-20 (269 rb par., di luar anggaran; hanya rujukan)")]
    for fam in STYLE:
        lab, mk, grp = STYLE[fam]
        h.append(Line2D([], [], marker=mk, ls="", color=M.C_ECN if grp == "publik" else M.C_OURS, markersize=7 if mk != "*" else 10, markeredgecolor=M.SURF, label=lab))
    axl.legend(handles=h, loc="center", ncol=2, frameon=False, fontsize=6.6, handlelength=1.6, columnspacing=1.0)
    trows = []
    for slot, fam, a, lat in sorted(adv, key=lambda t: t[3]):
        fr = max([a_ for l_, a_ in ref if l_ <= lat], default=None)
        trows.append([f"{SHORTN[fam]} ({a['params']:,})".replace(",", "."), M.idn(lat, 3), M.idn(a["mean"]), "–" if fr is None else M.sg(a["mean"] - fr)])
    M.draw_table(axt, ["Model (resep kami; parameter)", "Latensi (ms)", "Akurasi", "Selisih vs frontier"], trows, [0.42, 0.18, 0.18, 0.22])
    axt.set_title("Selisih akurasi terhadap batas terbaik pada latensi yang sama atau lebih rendah (poin)", fontsize=8.0, loc="left", color=M.INK2, pad=5)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.965, bottom=0.025)
    fig.savefig(M.FIG / "big_small_latency.png", dpi=200)
    plt.close(fig)
    drift = {sid: m["drift_pct"] for sid, m in inf.items()}
    print("drift antar putaran (%):", {k: v for k, v in drift.items() if v > 5} or "semua <= 5")
    for sid, m in anchors:
        print(f"   jangkar {sid}: {m['lat']:.3f} ms (sesi 21.7: lihat inference_public.json)")


def fig_sec3(res, ag, lit):
    """Gambar 1b di bagian 3.1 laporan: zoom 4 rb sampai 60 rb, gaya yang sama dengan Gambar 1 (batas publik berupa garis tangga; titik publik ECN segitiga hijau; ThriftyNets persegi oranye)."""
    C_THR = "#eb6834"
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    M.style(ax, "Parameter inferensi (skala log)")
    L = [t for t in M.LIT["cifar10"] if t[1] <= 62000]
    fx, fy, best = [], [], -1
    for p, a in sorted([(t[1], t[2]) for t in M.LIT["cifar10"]]):
        if a > best:
            best = a
            fx.append(p)
            fy.append(a)
    fx, fy = [x for x in fx if x <= 62000] + [62000], [y for x, y in zip(fx, fy) if x <= 62000]
    fy = fy + [fy[-1]]
    ax.step(fx, fy, where="post", color=M.INK2, lw=1.0, alpha=0.85, zorder=1.5)
    for n_, p_, a_, k_ in L:
        if n_.startswith("ThriftyNets"):
            ax.errorbar([p_], [a_], yerr=[0.42 if "15" in n_ else 0.45], fmt="none", ecolor=C_THR, elinewidth=1.1, capsize=2.5, zorder=3.5)
            ax.scatter([p_], [a_], marker="s", s=46, color=C_THR, zorder=4, edgecolors=M.SURF, linewidths=1.1)
        elif k_ == "ecn":
            ax.scatter([p_], [a_], marker="^", s=34, color=M.C_ECN, zorder=3, edgecolors=M.SURF, linewidths=1.1)
        else:
            ax.scatter([p_], [a_], marker="D", s=20, color=M.MUTED, zorder=2, edgecolors=M.SURF, linewidths=1.1)
    for p in earlier_points():
        if p["fam"] != "ours":
            continue
        if p["n"] >= 3 and p["sd"]:
            ax.errorbar([p["par"]], [p["acc"]], yerr=[M.TCRIT[p["n"]] * p["sd"] / math.sqrt(p["n"])], fmt="none", ecolor=M.C_OURS, elinewidth=1.4, capsize=3, zorder=5)
            ax.scatter([p["par"]], [p["acc"]], marker="o", s=52, color=M.C_OURS, zorder=6, edgecolors=M.SURF, linewidths=1.3)
        else:
            ax.scatter([p["par"]], [p["acc"]], marker="o", s=60, facecolors=M.SURF, edgecolors=M.C_OURS, linewidths=1.7, zorder=6)
    for (slot, fam), a in ag.items():
        lab, mk, grp = STYLE[fam]
        if grp == "publik":
            ax.scatter([a["params"]], [a["mean"]], marker="s", s=44, facecolors=M.SURF, edgecolors=M.C_ECN, linewidths=1.5, zorder=5)
        else:
            if a["n"] >= 3:
                ax.errorbar([a["params"]], [a["mean"]], yerr=[a["ci"]], fmt="none", ecolor=M.C_OURS, elinewidth=1.4, capsize=3, zorder=5)
                ax.scatter([a["params"]], [a["mean"]], marker="o", s=52, color=M.C_OURS, zorder=6, edgecolors=M.SURF, linewidths=1.3)
            else:
                ax.scatter([a["params"]], [a["mean"]], marker="o", s=60, facecolors=M.SURF, edgecolors=M.C_OURS, linewidths=1.7, zorder=6)
    ax.set_xlim(4000, 65000)
    ax.set_ylim(78.0, 92.0)
    ax.xaxis.set_major_locator(FixedLocator([5000, 7000, 10000, 15000, 20000, 30000, 40000, 60000]))
    ax.xaxis.set_major_formatter(FuncFormatter(M.pfmt))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.axvline(40000, color=M.INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.set_title("CIFAR-10, zoom 4 rb sampai 60 rb parameter (hasil rentang kecil: SEMENTARA, kebanyakan 1 seed)", fontsize=8.8, loc="left", color=M.INK, pad=6)
    h = [Line2D([], [], marker="o", ls="", color=M.C_OURS, markersize=7, markeredgecolor=M.SURF, label="Kami: rata-rata beberapa seed (bar = IK 95%)"),
         Line2D([], [], marker="o", ls="", markerfacecolor=M.SURF, markeredgecolor=M.C_OURS, markeredgewidth=1.6, markersize=7, label="Kami: 1 seed (lingkaran kosong)"),
         Line2D([], [], marker="s", ls="", markerfacecolor=M.SURF, markeredgecolor=M.C_ECN, markeredgewidth=1.5, markersize=7, label="ECN publik, rekonstruksi kami, resep kami (1 seed)"),
         Line2D([], [], marker="s", ls="", color=C_THR, markersize=7, markeredgecolor=M.SURF, label="ThriftyNets (acuan terkunci; bar = ±SD)"),
         Line2D([], [], marker="^", ls="", color=M.C_ECN, markersize=7, markeredgecolor=M.SURF, label="ECN, klaim makalah, 500 epoch (blok 5 dan 6)"),
         Line2D([], [], marker="D", ls="", color=M.MUTED, markersize=5, markeredgecolor=M.SURF, label="Publik lainnya"),
         Line2D([], [], color=M.INK2, lw=1.0, label="Batas publik terbaik (akurasi tertinggi pada ≤ parameter itu)")]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=7.4, handletextpad=0.4, columnspacing=1.6, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    fig.savefig(M.FIG / "fig_c10_small.png", dpi=220)
    plt.close(fig)


def figures(res, ag, inf, lit):
    if not ag:
        print("belum ada run Q: grafik dilewati")
        return
    fig_sec3(res, ag, lit)
    fig_weight(res, ag, lit)
    fig_latency(res, ag, inf)
    print("selesai: results/figures/big_small_*.png dan results/public/analysis_small.json")


if __name__ == "__main__":
    main()
