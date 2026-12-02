# -*- coding: utf-8 -*-
"""Gambar untuk naskah gaya jurnal (docs/08_MANUSKRIP_JURNAL_EN.md): label berbahasa Inggris, serif, 300 dpi, palet kategorikal tervalidasi (skill dataviz: tiga kelas = slot 1 sampai 3 pada
semua-pasangan; kategori kernel = lima slot + abu-abu 'other'); kelas dibedakan juga dengan bentuk penanda dan label langsung (aturan relief untuk warna aqua).
Membaca hanya berkas hasil: results/public/*.json, results/mechanism_*.json. Keluaran: docs/figures_paper/fig1..fig4.png (+ .pdf). Aman dijalankan ulang."""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "docs" / "figures_paper"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8.5, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7, "figure.dpi": 150, "savefig.dpi": 300})
C_DENSE, C_EFF, C_SHARE = "#2a78d6", "#eda100", "#1baf7a"          # padat, depthwise, berbagi bobot (ECN)
C_PLS = "#c8102e"                                                   # merah HANYA untuk PLS-Net (README 30.157)
CLS = {"ResNet-tiny": ("Dense (ours)", C_DENSE, "o", "ResNet-tiny"), "RepNet": ("Dense (ours)", C_DENSE, "^", "RepNet"),
       "resnettiny": ("Dense (ours)", C_DENSE, "o", "ResNet-tiny"), "repnet": ("Dense (ours)", C_DENSE, "^", "RepNet"), "ResNet-8": ("Dense (public)", C_DENSE, "s", "ResNet-8"),
       "MobileNetV3-small": ("Depthwise-based", C_EFF, "v", "MobileNetV3-small"), "MobileNetV2": ("Depthwise-based", C_EFF, "D", "MobileNetV2"), "ShuffleNetV2": ("Depthwise-based", C_EFF, "P", "ShuffleNetV2"),
       "GhostNet": ("Depthwise-based", C_EFF, "X", "GhostNet"), "ECN b5 32/7/8": ("Weight-sharing", C_SHARE, "s", "ECN"), "ThriftyRes T15 (33K)": ("Weight-sharing", C_SHARE, "d", "ThriftyRes"),
       "ecn": ("Weight-sharing", C_SHARE, "s", "ECN"), "thriftyres": ("Weight-sharing", C_SHARE, "d", "ThriftyRes")}


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("tersimpan", OUT / f"{name}.png")


# ------------------------------------------------------------------------------------------------ Gambar 1: waktu latih lawan akurasi (G1 dan G2)
def fig1():
    d = json.loads((RES / "public" / "analysis_train_speed.json").read_text(encoding="utf-8"))
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.1), sharey=False)
    for ax, ds, title in ((axs[0], "cifar10", "CIFAR-10"), (axs[1], "cifar100", "CIFAR-100")):
        pts = d[ds]["points"]
        fams = {}
        for p in pts:
            fams.setdefault(p["fam"] if not p["ecn"] else "ecn", []).append(p)
        for fam, ps in fams.items():
            lab, col, mk, nm = CLS.get(fam, ("Weight-sharing", C_SHARE, "d", fam))
            ps = sorted(ps, key=lambda p: p["params"])
            if fam != "ecn":
                ax.plot([p["min"] for p in ps], [p["acc"] for p in ps], color=col, lw=0.8, alpha=0.55, zorder=1)
            filled = fam not in ("ecn",)
            ax.scatter([p["min"] for p in ps], [p["acc"] for p in ps], s=26, marker=mk, facecolors=col if filled else "white", edgecolors=col, linewidths=1.1, zorder=3, label=nm)
        ax.set_xscale("log")
        ax.set_xlabel("Training time per run (min, log scale)")
        ax.set_title(f"{title}, 200 epochs, one seed", loc="left")
        ax.text(0.04, 0.93, "Dense (ours)", transform=ax.transAxes, color=C_DENSE, fontsize=8.5, fontweight="bold", va="top")
        ax.text(0.97, 0.10, "ECN (reconstruction)", transform=ax.transAxes, color="#0f7a55", fontsize=8.5, fontweight="bold", ha="right", va="bottom")
        ax.grid(True, which="major", color="#e4e4e0", lw=0.5)
        ax.set_axisbelow(True)
    axs[0].set_ylabel("Test accuracy (%)")
    h, l = axs[0].get_legend_handles_labels()
    h2, l2 = axs[1].get_legend_handles_labels()
    seen = dict(zip(l, h))
    seen.update(dict(zip(l2, h2)))
    fig.legend(seen.values(), seen.keys(), loc="lower center", ncol=len(seen), frameon=False, bbox_to_anchor=(0.5, -0.07), handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout()
    save(fig, "fig1_time_vs_accuracy")


def pls_volumes():
    """Volume de ativacao (elementos por imagem) de PLS-Net e do ResNet alinhado a 32, 48 e 64 px, pelo MESMO metodo de analyze_mechanism_fit.py; em cache em results/public/analysis_pls_volume.json."""
    f = RES / "public" / "analysis_pls_volume.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import analyze_mechanism_fit as amf
    import measure_mechanism as mm
    from models import build
    fams = {x[0]: x for x in mm.families()}
    out = {}
    for lab in ("PLS-Net v1", "PLS-Net v2 (no repetition)", "PLS-Net v4", "PLS-Net v12", "Aligned ResNet 16/32/80"):
        _, model, size, blocks = fams[lab]
        for res in (32, 48, 64):
            out[f"{lab}|{res}"] = amf.activation_volume(lambda: build(model, 3, 10, size, blocks), res)[0]
    f.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


# ------------------------------------------------------------------------------------------------ Gambar 2: waktu langkah vs MAC dan vs volume aktivasi
def fig2():
    fit = json.loads((RES / "public" / "analysis_mech_fit.json").read_text(encoding="utf-8"))
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.6))
    for r, (tag, gname) in enumerate((("5060", "RTX 5060 (bf16)"), ("1650", "GTX 1650 (fp32)"))):
        m = json.loads((RES / f"mechanism_{tag}.json").read_text(encoding="utf-8"))["A_resolution_scaling"]
        pts = []
        for fam, rec in m.items():
            for res in (32, 48, 64):
                t = (rec.get(f"bs64_res{res}_graph") or {}).get("ms_step")
                mac = rec.get(f"macs_res{res}")
                v = fit["volume"].get(f"{fam}|{res}", {}).get("elemen_per_gambar")
                if t and mac and v:
                    pts.append((fam, res, t, mac / 1e6, v / 1e6))
        for c, (xi, xl, key) in enumerate(((3, "MACs per image (millions)", "R2_MAC"), (4, "Activation volume per image (millions of elements)", "R2_volume"))):
            ax = axs[r, c]
            x = np.log([p[xi] for p in pts])
            y = np.log([p[2] for p in pts])
            for fam in sorted({p[0] for p in pts}):
                q = [p for p in pts if p[0] == fam]
                lab, col, mk, nm = CLS.get(fam, ("Weight-sharing", C_SHARE, "d", fam))
                ax.scatter([p[xi] for p in q], [p[2] for p in q], s=22, marker=mk, color=col, edgecolors="white", linewidths=0.4, zorder=3, label=nm)
            b, a = np.polyfit(x, y, 1)
            xs = np.linspace(x.min(), x.max(), 50)
            ax.plot(np.exp(xs), np.exp(a + b * xs), color="#52514e", lw=0.9, ls="--", zorder=2)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel(xl)
            if c == 0:
                ax.set_ylabel(f"{gname}\nTraining step time (ms, batch 64)")
            ax.text(0.04, 0.93, f"$R^2$ = {fit[tag][key]:.2f}  (slope {b:.2f})", transform=ax.transAxes, fontsize=8, va="top")
            ax.grid(True, which="major", color="#e4e4e0", lw=0.5)
            ax.set_axisbelow(True)
    # PLS-Net e o ResNet denso alinhado (controle XN5) como pontos FORA DA AMOSTRA (nao entram na regressao), apenas na linha da RTX 5060 (README 30.41, 30.43)
    mpf = RES / "mechanism_5060_pls.json"
    if mpf.exists():
        mp = json.loads(mpf.read_text(encoding="utf-8"))["A_resolution_scaling"]
        vol = pls_volumes()
        styles = {"PLS-Net v1": ("o", C_PLS, "PLS-Net v1 (out of sample)"), "PLS-Net v2 (no repetition)": ("v", C_PLS, "PLS-Net v2, no repetition"), "PLS-Net v4": ("^", C_PLS, "PLS-Net v4"),
                  "PLS-Net v12": ("D", C_PLS, "PLS-Net v12"), "Aligned ResNet 16/32/80": ("p", C_DENSE, "Aligned ResNet 16/32/80")}
        for lab, (mk, col, nm) in styles.items():
            rec = mp.get(lab)
            if not rec:
                continue
            for c, key in enumerate(("mac", "vol")):
                xs_, ys_ = [], []
                for res in (32, 48, 64):
                    t = (rec.get(f"bs64_res{res}_graph") or {}).get("ms_step")
                    mac = rec.get(f"macs_res{res}")
                    v = vol.get(f"{lab}|{res}")
                    if t and mac and v:
                        xs_.append(mac / 1e6 if key == "mac" else v / 1e6)
                        ys_.append(t)
                axs[0, c].scatter(xs_, ys_, s=26, marker=mk, facecolors="white", edgecolors=col, linewidths=0.9, zorder=4, label=nm if c == 1 else None)
    h, l = axs[0, 1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.06), handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "fig2_step_time_vs_volume")


# ------------------------------------------------------------------------------------------------ Gambar 3: pangsa waktu kernel (XM2)
def fig3():
    m = json.loads((RES / "mechanism_1650_b64.json").read_text(encoding="utf-8"))["B_kernel_profile"]
    cats = [("conv_dense_or_gemm", "Dense convolution / GEMM", "#2a78d6"), ("depthwise", "Depthwise convolution", "#eb6834"), ("batchnorm", "Batch normalization", "#1baf7a"),
            ("elementwise", "Element-wise", "#eda100"), ("memory_ops", "Memory operations (copy, concat, pad)", "#e87ba4")]
    order = ["ResNet-8", "ResNet-tiny", "RepNet", "MobileNetV3-small", "MobileNetV2", "ShuffleNetV2", "GhostNet", "ThriftyRes T15 (33K)", "ECN b5 32/7/8"]
    order = [o for o in order if m.get(o, {}).get("cupti")]
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    for i, name in enumerate(order):
        sh = m[name]["cupti"]["share_time"]
        left = 0.0
        for key, lab, col in cats:
            v = 100 * sh.get(key, 0.0)
            ax.barh(i, v, left=left, color=col, edgecolor="white", linewidth=1.2, height=0.72, label=lab if i == 0 else None)
            if v >= 9:
                ax.text(left + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=7, color="white" if col in ("#2a78d6", "#eb6834") else "#0b0b0b")
            left += v
        other = 100 - left
        if other > 0.5:
            ax.barh(i, other, left=left, color="#c9c8c2", edgecolor="white", linewidth=1.2, height=0.72, label="Other" if i == 0 else None)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([CLS.get(o, ("", "", "", o))[3] if o != "ThriftyRes T15 (33K)" else "ThriftyRes (33 k)" for o in order])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of kernel time in one training step (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False, handlelength=1.0, columnspacing=1.2)
    fig.tight_layout()
    save(fig, "fig3_kernel_shares")


# ------------------------------------------------------------------------------------------------ Gambar 4: resep latih pada CIFAR-100
def fig4():
    rows = [("ResNet-tiny (582 k)", 71.54, None, 74.97, 0.82, None, None), ("ECN (445 k)", 73.22, None, 77.48, 0.12, 76.80, 78.99), ("ECN (219 k)", None, None, 75.25, 0.68, 73.70, None)]
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    for i, (nm, r0, _, rec, ci, pub1, pub2) in enumerate(rows):
        y = len(rows) - 1 - i
        if r0 is not None:
            ax.plot([r0, rec], [y, y], color="#b9b8b2", lw=1.2, zorder=1)
            ax.scatter([r0], [y], s=38, facecolors="white", edgecolors=C_DENSE, linewidths=1.3, zorder=3, label="R0 recipe (our run)" if i == 0 else None)
        ax.errorbar([rec], [y], xerr=[ci], fmt="o", color=C_DENSE, ms=5.5, capsize=3, lw=1.2, zorder=4, label="Distillation + CutMix recipe (our runs, 95% CI, n=3)" if i == 0 else None)
        for pv, mk, lab in ((pub1, "D", "Published (500 epochs)"), (pub2, "^", "Published (2000 epochs)")):
            if pv is not None:
                ax.scatter([pv], [y], s=30, marker=mk, color="#eb6834", zorder=3, label=lab if (i == 1 or (i == 2 and mk == "D" and False)) else None)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_xlabel("CIFAR-100 test accuracy (%)")
    ax.grid(True, axis="x", color="#e4e4e0", lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, frameon=False)
    fig.tight_layout()
    save(fig, "fig4_recipe")


# ------------------------------------------------------------------------------------------------ Gambar waktu-ke-akurasi (XT; README 30.23)
XT_STYLE = {"resnettiny": ("ResNet-tiny", C_DENSE, "o"), "repnet": ("RepNet", C_DENSE, "^"), "resnet8": ("ResNet-8", C_DENSE, "s"), "mbv3small": ("MobileNetV3-small", C_EFF, "v"),
            "mbv2": ("MobileNetV2", C_EFF, "D"), "shufflenetv2": ("ShuffleNetV2", C_EFF, "P"), "ghostnet": ("GhostNet", C_EFF, "X"), "ecn_b5_32_78": ("ECN (one seed)", C_SHARE, "s")}


def fig_tta(rows=None, name="fig5_time_to_accuracy"):
    """Akurasi uji lawan waktu latih pada panjang epoch 25, 50, 100, 200 (jadwal penuh tiap panjang). Keluarga yang belum lengkap tidak digambar; bila belum ada yang lengkap, gambar penanda 'pending'."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import analyze_q1 as q
    rows = q.load() if rows is None else rows
    by = {}
    for r in rows:
        if r["stage"] == "XT" and r["dataset"] == "cifar10" and "5060" in r["gpu"]:
            by.setdefault(r["tag"].split("_c117450_E")[0], {}).setdefault(r["epochs"], []).append(r)

    def complete(fam):
        need = 1 if fam.startswith("ecn") else 3
        return all(len(by.get(fam, {}).get(ep, [])) >= need for ep in (25, 50, 100, 200))
    done = [f for f in XT_STYLE if complete(f)]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    if not done:
        ax.text(0.5, 0.5, "Pending: the time-to-accuracy runs (XT) have not finished", ha="center", va="center", fontsize=9, color="#555555", transform=ax.transAxes)
        ax.set_axis_off()
        save(fig, name)
        return False
    lo, hi = 100.0, 0.0
    for fam in done:
        lab, col, mk = XT_STYLE[fam]
        pts = []
        for ep in (25, 50, 100, 200):
            rs = by[fam][ep]
            a = [r["test_acc"] for r in rs]
            pts.append((float(np.mean([r["train_time_s"] for r in rs])) / 60, float(np.mean(a)), float(np.std(a, ddof=1)) if len(a) > 1 else 0.0, ep))
        lo, hi = min(lo, min(p[1] for p in pts)), max(hi, max(p[1] for p in pts))
        filled = not fam.startswith("ecn")
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, lw=0.9, alpha=0.7, zorder=2)
        ax.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts], fmt=mk, ms=4.5, mfc=col if filled else "white", mec=col, ecolor=col, elinewidth=0.8, capsize=2, zorder=3, label=lab)
        if fam == "resnettiny":
            for t, a, _, ep in pts:
                ax.annotate(f"{ep}", (t, a), textcoords="offset points", xytext=(0, -8), ha="center", va="top", fontsize=6.5, color=col)
    # PLS-Net (post hoc; README 30.39): v1, v4 e v12 nos mesmos jadwals (v1 e v4 so ate 100 epocas antes do XN5)
    try:
        import analyze_apt as apt
        ra = apt.compute(rows)
        for n, (mk, nm) in (("PLS-Net v1", ("o", "PLS-Net v1 (post hoc)")), ("PLS-Net v4", ("^", "PLS-Net v4")), ("PLS-Net v12", ("D", "PLS-Net v12"))):
            pp = [(p["min"], p["acc"], p["sd"] or 0.0) for ep, p in sorted(ra["sp"][n].items())]
            lo, hi = min(lo, min(p[1] for p in pp)), max(hi, max(p[1] for p in pp))
            ax.plot([p[0] for p in pp], [p[1] for p in pp], color=C_PLS, lw=0.9, alpha=0.8, zorder=2)
            ax.errorbar([p[0] for p in pp], [p[1] for p in pp], yerr=[p[2] for p in pp], fmt=mk, ms=4.5, mfc=C_PLS, mec=C_PLS, ecolor=C_PLS, elinewidth=0.8, capsize=2, zorder=4, label=nm)
    except Exception as ex:  # noqa: BLE001
        print("aviso: PLS-Net nao adicionado a Fig. 2:", ex)
    xr = ax.get_xlim()[1]
    for T in (85, 88, 89, 90):
        ax.axhline(T, ls=":", lw=0.7, color="#a9a8a2", zorder=1)
        ax.text(xr, T, f" {T} %", va="center", ha="left", fontsize=7, color="#6b6a64", clip_on=False)
    ax.set_xscale("log")
    ax.set_ylim(max(70.0, lo - 1.0), min(95.0, hi + 1.0))
    ax.set_xlabel("Training time per run (min, log scale; labels: epochs of the ResNet-tiny schedule)")
    ax.set_ylabel("Test accuracy (%)")
    ax.grid(True, which="major", axis="x", color="#e4e4e0", lw=0.5)
    ax.set_axisbelow(True)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.14), handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout()
    save(fig, name)
    return True


# ------------------------------------------------------------------------------------------------ Gambar akurasi per waktu latih (PLS-Net; README 30.39; post hoc)
APT_STYLE = {"ResNet-tiny": ("ResNet-tiny", C_DENSE, "o", True), "RepNet": ("RepNet", C_DENSE, "^", True), "ResNet-8": ("ResNet-8", C_DENSE, "s", True), "MobileNetV3-small": ("MobileNetV3-small", C_EFF, "v", True),
             "MobileNetV2": ("MobileNetV2", C_EFF, "D", True), "ShuffleNetV2": ("ShuffleNetV2", C_EFF, "P", True), "GhostNet": ("GhostNet", C_EFF, "X", True), "ECN b5 32/7/8": ("ECN (one seed)", C_SHARE, "s", False),
             "PLS-Net v1": ("PLS-Net v1", C_PLS, "o", True), "PLS-Net v4": ("PLS-Net v4", C_PLS, "^", True), "PLS-Net v12": ("PLS-Net v12", C_PLS, "D", True),
             "PLS-Net v2": ("PLS-Net v2, no repetition (control)", C_PLS, "v", False), "Aligned ResNet": ("Aligned ResNet 16/32/80 (control)", C_DENSE, "p", False)}


def fig_apt(rows=None, name="fig6_accuracy_per_time"):
    """Akurasi uji lawan waktu latih (RTX 5060, CIFAR-10, R0; jadwal 25 sampai 200 epoch): keluarga XT, ECN, PLS-Net v1, v4, v12 (dan kontrol XN5 bila ada) dan himpunan non-dominasi dari rata-rata terukur."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import analyze_apt as apt
    import analyze_q1 as q
    rows = q.load() if rows is None else rows
    res = apt.compute(rows)
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    lo, hi = 100.0, 0.0
    for n in res["names"]:
        lab, col, mk, filled = APT_STYLE[n]
        ctrl = n in apt.CTRL_ORDER
        pts = [(p["min"], p["acc"], p["sd"] or 0.0) for ep, p in sorted(res["sp"][n].items())]
        lo, hi = min(lo, min(p[1] for p in pts)), max(hi, max(p[1] for p in pts))
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, lw=0.8 if not ctrl else 0.7, ls="-" if not ctrl else (0, (3, 2)), alpha=0.7 if not ctrl else 0.8, zorder=2)
        ax.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts], fmt=mk, ms=4.3, mfc=col if filled else "white", mec=col, ecolor=col, elinewidth=0.7, capsize=1.8, zorder=3 if not n.startswith("PLS") else 4, label=lab)
    fr = res["pareto"]
    ax.plot([f[0] for f in fr], [f[1] for f in fr], color="#222222", lw=0.9, ls=(0, (4, 2)), zorder=5, label="Non-dominated front (measured means)")
    xr = ax.get_xlim()[1]
    for T in (89, 90):
        ax.axhline(T, ls=":", lw=0.7, color="#a9a8a2", zorder=1)
        ax.text(xr, T, f" {T} %", va="center", ha="left", fontsize=7, color="#6b6a64", clip_on=False)
    ax.set_xscale("log")
    ax.set_ylim(max(70.0, lo - 1.0), min(95.0, hi + 1.0))
    ax.set_xlabel("Training time per run (min, log scale); points: 25, 50, 100 and 200 epochs, left to right")
    ax.set_ylabel("Test accuracy (%)")
    ax.grid(True, which="major", axis="x", color="#e4e4e0", lw=0.5)
    ax.set_axisbelow(True)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.27), handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout()
    save(fig, name)
    return True


# ------------------------------------------------------------------------------------------------ Gambar 7: benchmark multi-dataset (XW; README 30.46)
XW_STYLE = {"PLS-Net v1": ("o", C_PLS, True, "PLS-Net v1"), "PLS-Net v12": ("D", C_PLS, True, "PLS-Net v12"), "RepNet": ("^", C_DENSE, True, "RepNet"), "ResNet-8": ("s", C_DENSE, True, "ResNet-8"),
            "MobileNetV3-small": ("v", C_EFF, True, "MobileNetV3-small"), "ECN": ("s", C_SHARE, False, "ECN (one seed)")}


def fig_xw(rows=None, name="fig7_benchmark_datasets"):
    """Satu panel por dataset (50 epoch, RTX 5060, resep R0): selisih akurasi uji terhadap ResNet-tiny (poin; barra = selang Welch 95 %) lawan rasio waktu latih terhadap ResNet-tiny (skala log).
    Daerah hijau = kelas 'mendominasi' da regra K1 (rho_hi < 0,85 e limite inferior do intervalo >= -0,5). ResNet-tiny e a origem. Datasets sem dados ficam em branco."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import analyze_q1 as q
    import analyze_xw as xw
    rows = q.load() if rows is None else rows
    res = xw.compute(rows)
    fig, axs = plt.subplots(3, 3, figsize=(7.2, 7.0), sharex=True)
    for ax, ds in zip(axs.ravel(), xw.DS_ORDER):
        c = res["cells"][ds]
        rt = c.get("ResNet-tiny", {}).get(50)
        ax.axhline(0, color="#8a8984", lw=0.6, zorder=1)
        ax.axhline(-0.5, color="#1baf7a", lw=0.6, ls=":", zorder=1)
        ax.axvline(1, color="#8a8984", lw=0.6, zorder=1)
        ys_all = [0.0]
        if rt:
            ax.plot([1], [0], marker="o", ms=5, color=C_DENSE, mec="white", mew=0.5, zorder=4)
            for lab, (mk, col, filled, _) in XW_STYLE.items():
                a = c.get(lab, {}).get(50)
                if not a:
                    continue
                d = a["acc"] - rt["acc"]
                rho = a["min"] / rt["min"]
                lo = hi = None
                if a["n"] >= 2 and rt["n"] >= 2:
                    w = q.welch(a["accs"], rt["accs"])
                    lo, hi = w[1] - d, w[2] - d
                if lo is not None:
                    ax.errorbar([rho], [d], yerr=[[-lo], [hi]], fmt="none", ecolor=col, elinewidth=0.7, capsize=1.5, zorder=3)
                ax.plot([rho], [d], marker=mk, ms=4.6, mfc=col if filled else "white", mec=col, mew=0.9, ls="none", zorder=5)
                ys_all += [d + (hi or 0), d + (lo or 0)]
        lim = max(1.0, 1.15 * max(abs(v) for v in ys_all))
        ax.set_ylim(-lim, lim)
        ax.fill_between([0.28, 0.85], -0.5, lim, color="#e3f4ec", zorder=0, lw=0)      # regiao "mendominar" pelas estimativas pontuais (a classe K1 usa os limites dos intervalos)
        ax.set_xscale("log")
        ax.set_xlim(0.28, 40)
        ax.set_title(xw.DS_NAME[ds] + ("" if rt else " (pending)"), fontsize=8.5)
        ax.grid(True, which="major", color="#e4e4e0", lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=7)
    for ax in axs[:, 0]:
        ax.set_ylabel("Accuracy minus ResNet-tiny (points)", fontsize=7.5)
    for ax in axs[-1]:
        ax.set_xlabel("Training time / ResNet-tiny", fontsize=7.5)
    handles = [plt.Line2D([], [], marker=mk, ls="none", ms=5, mfc=col if filled else "white", mec=col, label=lab) for _, (mk, col, filled, lab) in XW_STYLE.items()]
    handles.insert(0, plt.Line2D([], [], marker="o", ls="none", ms=5, color=C_DENSE, label="ResNet-tiny (origin)"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01), handletextpad=0.3, columnspacing=1.0, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, name)
    return True


# ------------------------------------------------------------------------------------------------ Gambar 8: varredura de alinhamento de largura (XQ; README 30.48)
def fig_align(name="fig8_alignment"):
    """Tempo de um passo de treino contra a largura da rede (RTX 5060, CUDA graph, batch 256, bf16): (esquerda) ResNet-tiny com larguras (w, 2w, 4w), em ms por milhao de elementos de ativacao;
    (direita) PLS-Net v1 e ResNet (16, 32, c3) contra a largura c3 do ultimo estagio, em ms por passo. Larguras multiplas de 8 com marcador cheio. Sem dados: marca 'pendente'."""
    f = RES / "mechanism_5060_align.json"
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.1))
    if not f.exists():
        for ax in axs:
            ax.set_axis_off()
        axs[0].text(0.5, 0.5, "Pending: the width sweep (XQ) has not been run", ha="center", va="center", fontsize=9, color="#555555", transform=axs[0].transAxes)
        save(fig, name)
        return False
    d = json.loads(f.read_text(encoding="utf-8"))
    pts = [p for p in d["pontos"] if "ms_passo" in p]
    rt = sorted([p for p in pts if p["familia"] == "resnettiny"], key=lambda p: p["larguras"][0])
    ax = axs[0]
    for p in rt:
        w = p["larguras"][0]
        al = w % 8 == 0
        ax.plot([w], [p["ms_por_Melem"]], marker="D" if al else "o", ms=5, mfc=C_DENSE if al else "white", mec=C_DENSE, mew=0.9, ls="none", zorder=3)
    ax.plot([p["larguras"][0] for p in rt], [p["ms_por_Melem"] for p in rt], color="#a9a8a2", lw=0.7, zorder=2)
    ax.set_xlabel("Width w of ResNet-tiny (widths w, 2w, 4w)")
    ax.set_ylabel("Step time per million activation elements (ms)")
    ax.grid(True, color="#e4e4e0", lw=0.5)
    ax.set_axisbelow(True)
    ax = axs[1]
    for fam, col, mk, lab in (("pls1_c3", C_PLS, "o", "PLS-Net v1"), ("resnet_16_32_c3", C_DENSE, "s", "ResNet (16, 32, c3)")):
        q_ = sorted([p for p in pts if p["familia"] == fam], key=lambda p: p["larguras"][2])
        ax.plot([p["larguras"][2] for p in q_], [p["ms_passo"] for p in q_], color=col, lw=0.8, alpha=0.8, zorder=2)
        for p in q_:
            c3 = p["larguras"][2]
            ax.plot([c3], [p["ms_passo"]], marker=mk, ms=4.5, mfc=col if c3 % 8 == 0 else "white", mec=col, mew=0.9, ls="none", zorder=3)
        ax.plot([], [], marker=mk, ms=4.5, color=col, label=lab, ls="-", lw=0.8)
    ax.set_xlabel("Width c3 of the last stage")
    ax.set_ylabel("Training-step time (ms)")
    ax.legend(frameon=False, fontsize=7.5)
    ax.grid(True, color="#e4e4e0", lw=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, name)
    return True


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "tta":      # apenas a figura de waktu-ke-akurasi (rapido; dipakai build_manuscript.sh)
        fig_tta()
    elif len(sys.argv) > 1 and sys.argv[1] == "apt":    # apenas a figura de akurasi per waktu latih (PLS-Net; README 30.39)
        fig_apt()
    elif len(sys.argv) > 1 and sys.argv[1] == "xw":     # apenas a figura do benchmark multi-dataset (XW; README 30.46)
        fig_xw()
    elif len(sys.argv) > 1 and sys.argv[1] == "align":  # apenas a figura de alinhamento de largura (XQ; README 30.48)
        fig_align()
    elif len(sys.argv) > 1 and sys.argv[1] == "figs":   # as figuras rapidas do build_manuscript.sh
        fig_tta()
        fig_apt()
        fig_xw()
        fig_align()
    else:
        fig1()
        fig2()
        fig3()
        fig4()
        fig_tta()
        fig_apt()
