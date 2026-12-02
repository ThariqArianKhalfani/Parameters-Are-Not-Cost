# -*- coding: utf-8 -*-
"""Analisis kelompok GTX 1650 G1 (README 23): CIFAR-10, 17 rb sampai 117 rb parameter, fp32, 1 seed. Hanya CPU.
Membaca results/runs_G1_1650.jsonl (salinan dari mesin kedua). Aturan: README 23.3 (n=1: hanya deskriptif; klaim ECN dengan jendela +-0,6).
Menulis results/public/analysis_g1.json dan results/figures/big_g1_weight.png. Jalankan dengan keluaran dialihkan ke berkas."""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import analyze_small as S  # noqa: E402  (earlier_points, layout2, STYLE; juga mengimpor make_big_figs sebagai S.M)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

M = S.M
RES = M.ROOT / "results"
SRC = RES / "runs_G1_1650.jsonl"
OUT = RES / "public" / "analysis_g1.json"
# klaim ECN (Tabel 6) per jumlah parameter CIFAR-10
CLAIM = {p: a for p, a in M.ECN10_B6 + M.ECN10_B5}
KINDOF = {}
for kind, arr in ((6, M.ECN10_B6), (5, M.ECN10_B5)):
    for p, a in arr:
        KINDOF[p] = kind
FAMLAB = {"resnettiny": "ResNet-tiny", "repnet": "RepNet", "thriftyres": "ThriftyRes T=15", "ecn": "ECN"}


def load():
    if not SRC.exists():
        return []
    return [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]


def label(r):
    if r["model"] == "ecn":
        b = r["model_blocks"]
        return f"ECN blok {b[0]} {r['model_size']}/{b[1]}/{b[2]}"
    return f"{FAMLAB[r['model']]} (ukuran {r['model_size']})"


def interp_curve(ecn_pts):
    """Garis log-linear melalui titik ECN yang kami reproduksi (G1, fp32, 1 seed); None di luar rentang titik."""
    pts = sorted(ecn_pts)

    def f(par):
        if len(pts) < 2 or par < pts[0][0] or par > pts[-1][0]:
            return None
        for (p0, a0), (p1, a1) in zip(pts, pts[1:]):
            if p0 <= par <= p1:
                return a0 + (a1 - a0) * (math.log10(par / p0) / math.log10(p1 / p0) if p1 > p0 else 0)
        return None
    return f


def main():
    rows = sorted(load(), key=lambda r: r["params_deploy"])
    lit = M.lit_lines("cifar10")
    out = []
    ecn_pts = [(r["params_deploy"], r["test_acc"]) for r in rows if r["model"] == "ecn"]
    curve = interp_curve(ecn_pts)
    for r in rows:
        p, a = r["params_deploy"], r["test_acc"]
        e = {"label": label(r), "model": r["model"], "size": r["model_size"], "blocks": r["model_blocks"], "params": p, "macs_juta": round(r["macs"] / 1e6, 1), "val": r["val_acc"], "test": a,
             "tta": r["test_acc_tta"], "minutes": round(r["train_time_s"] / 60, 1), "epoch_s": r["epoch_time_median_s"], "d_avg": a - M.avg_at(lit, p),
             "d_front": None if M.front_at(lit, p) is None else a - M.front_at(lit, p)}
        if r["model"] == "ecn":
            c = CLAIM.get(p)
            e["claim"] = c
            e["d_claim"] = None if c is None else a - c
            e["claim_label"] = None if c is None else ("tereproduksi (dalam ±0,6)" if abs(a - c) <= 0.6 else ("lebih tinggi dari klaim" if a > c else "lebih rendah dari klaim"))
        else:
            cv = curve(p)
            e["ecn_curve"] = cv
            e["d_ecn"] = None if cv is None else a - cv
        out.append(e)
    OUT.write_text(json.dumps({"n": len(out), "total": 19, "avg_line": {k: lit[k] for k in ("a", "b", "sd", "n")}, "rows": out}, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"{len(out)} dari 19 run G1 terbaca")
    for e in out:
        extra = f"klaim {e['claim']} selisih {e['d_claim']:+.2f} ({e['claim_label']})" if e["model"] == "ecn" and e.get("claim") is not None else ("vs kurva ECN-G1 " + ("-" if e.get("d_ecn") is None else f"{e['d_ecn']:+.2f}"))
        print(f"  {e['label']:<28} par {e['params']:>7,} {e['macs_juta']:>6.1f}M val {e['val']:.2f} test {e['test']:.2f} | vs rata-rata {e['d_avg']:+.2f} | {extra} | {e['minutes']} mnt")
    if out:
        figure(out, lit)
        print("selesai: results/figures/big_g1_weight.png dan results/public/analysis_g1.json")


def figure(out, lit):
    ear = S.earlier_points()
    ear_tab = [p for p in ear if p["name"] in S.EAR_TAB]
    nrows = len(out) + len(ear_tab)
    fig, ax, axl, axt = S.layout2(nrows, leg=0.85)
    M.style(ax, "Parameter inferensi (skala log)")
    L = [t for t in M.LIT["cifar10"] if 12000 <= t[1] <= 150000]
    ax.scatter([t[1] for t in L], [t[2] for t in L], s=24, color=M.MUTED, alpha=0.6, linewidths=0, zorder=2)
    xl = np.logspace(math.log10(12000), math.log10(150000), 100)
    yl = lit["a"] + lit["b"] * np.log10(xl)
    ax.fill_between(xl, yl - lit["sd"], yl + lit["sd"], color=M.MUTED, alpha=0.13, linewidth=0, zorder=1)
    ax.plot(xl, yl, color=M.INK, lw=1.9, zorder=3)
    fx = [(p, a) for p, a in lit["front"] if p <= 150000]
    ax.plot([p for p, _ in fx], [a for _, a in fx], color=M.INK2, lw=1.5, ls=(0, (5, 3)), marker="D", markersize=3.2, zorder=3)
    ecn = [e for e in out if e["model"] == "ecn"]
    for e in ecn:   # klaim makalah (segitiga hijau terisi) dihubungkan ke reproduksi kami (persegi hijau kosong)
        if e.get("claim") is not None:
            ax.scatter([e["params"]], [e["claim"]], marker="^", s=40, color=M.C_ECN, edgecolors=M.SURF, linewidths=1.0, zorder=5)
            ax.plot([e["params"]] * 2, [e["claim"], e["test"]], color=M.C_ECN, lw=0.8, alpha=0.6, zorder=4)
        ax.scatter([e["params"]], [e["test"]], marker="s", s=46, facecolors=M.SURF, edgecolors=M.C_ECN, linewidths=1.6, zorder=6)
    MK = {"resnettiny": "o", "repnet": "h", "thriftyres": "^"}
    for e in out:
        if e["model"] != "ecn":
            ax.scatter([e["params"]], [e["test"]], marker=MK[e["model"]], s=60, facecolors=M.SURF, edgecolors=M.C_OURS, linewidths=1.7, zorder=6)
    for p in ear:
        col = M.C_OURS if p["fam"] == "ours" else (M.C_ECN if p["name"].startswith("ECN") else M.C_RES)
        if p["n"] >= 3 and p["sd"]:
            ax.errorbar([p["par"]], [p["acc"]], yerr=[M.TCRIT[p["n"]] * p["sd"] / math.sqrt(p["n"])], fmt="none", ecolor=col, elinewidth=1.2, capsize=2.5, zorder=5)
            ax.scatter([p["par"]], [p["acc"]], s=40, color=col, edgecolors=M.SURF, linewidths=1.0, zorder=6, alpha=0.9)
        else:
            ax.scatter([p["par"]], [p["acc"]], s=44, facecolors=M.SURF, edgecolors=col, linewidths=1.3, zorder=6, alpha=0.9)
    ax.set_xlim(12000, 150000)
    ax.set_ylim(80.0, 95.0)
    ax.xaxis.set_major_locator(FixedLocator([15000, 20000, 30000, 40000, 60000, 80000, 120000]))
    ax.xaxis.set_major_formatter(FuncFormatter(M.pfmt))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_title("CIFAR-10, 15 rb sampai 120 rb parameter: GTX 1650, fp32, 1 seed (SEMENTARA bila belum 19 dari 19)", fontsize=8.0, loc="left", color=M.INK)
    h = [Line2D([], [], marker="o", ls="", color=M.MUTED, markersize=5, alpha=0.8, label="titik penelitian lain"),
         Line2D([], [], color=M.INK, lw=1.8, label="rata-rata penelitian lain"),
         Line2D([], [], color=M.INK2, lw=1.4, ls=(0, (5, 3)), label="batas terbaik penelitian lain"),
         Line2D([], [], marker="^", ls="", color=M.C_ECN, markersize=7, markeredgecolor=M.SURF, label="ECN klaim makalah (500 epoch)"),
         Line2D([], [], marker="s", ls="", markerfacecolor=M.SURF, markeredgecolor=M.C_ECN, markeredgewidth=1.5, markersize=7, label="ECN reproduksi kami (1650, fp32, 200 ep)"),
         Line2D([], [], marker="o", ls="", markerfacecolor=M.SURF, markeredgecolor=M.C_OURS, markeredgewidth=1.6, markersize=7, label="kami: ResNet-tiny (1 seed)"),
         Line2D([], [], marker="h", ls="", markerfacecolor=M.SURF, markeredgecolor=M.C_OURS, markeredgewidth=1.6, markersize=7, label="kami: RepNet (1 seed)"),
         Line2D([], [], marker="^", ls="", markerfacecolor=M.SURF, markeredgecolor=M.C_OURS, markeredgewidth=1.6, markersize=7, label="kami: ThriftyRes T=15 (1 seed)"),
         Line2D([], [], marker="o", ls="", color=M.C_OURS, markersize=6, alpha=0.9, label="kami, blok 35 sampai 40 rb (RTX 5060, bf16, n ≥ 3 bila terisi)")]
    axl.legend(handles=h, loc="center", ncol=3, frameon=False, fontsize=6.3, handlelength=1.4, columnspacing=0.9)
    trows = []
    for e in out:
        vs = e["d_claim"] if e["model"] == "ecn" else e.get("d_ecn")
        trows.append([e["label"], f"{e['params']:,}".replace(",", "."), M.idn(e["test"]), M.sg(e["d_avg"]), "–" if e["d_front"] is None else M.sg(e["d_front"]), "–" if vs is None else M.sg(vs)])
    for p in sorted(ear_tab, key=lambda q: q["par"]):
        av, fr = M.avg_at(lit, p["par"]), M.front_at(lit, p["par"])
        trows.append([p["name"] + ("" if p["n"] >= 3 else f" (n={p['n']})") + " [5060]", f"{p['par']:,}".replace(",", "."), M.idn(p["acc"]), M.sg(p["acc"] - av), "–" if fr is None else M.sg(p["acc"] - fr), "–"])
    M.draw_table(axt, ["Model (resep kami)", "Parameter", "Akurasi", "vs rata-rata", "vs frontier", "vs ECN"], trows, [0.33, 0.13, 0.11, 0.14, 0.14, 0.15])
    axt.set_title("Selisih (poin; + = di atas). 'vs ECN': ECN terhadap klaimnya; model kami terhadap kurva ECN reproduksi G1", fontsize=7.0, loc="left", color=M.INK2, pad=5)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.965, bottom=0.025)
    fig.savefig(M.FIG / "big_g1_weight.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
