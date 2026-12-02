# -*- coding: utf-8 -*-
"""Mengisi sel tabel [TBD] di docs/08_MANUSKRIP_JURNAL_EN.md dari hasil run yang SUDAH selesai (README 30.27).

Hanya TABEL (Tabel 2, 3, 4 [slot 10 rb, QS], 5 [waktu-ke-akurasi], 8, 9, 10; dicari lewat kata kunci legenda, bukan nomor) yang diisi otomatis; narasi (kalimat, abstrak, kontribusi) ditulis tangan setelah angkanya terlihat.
Aman dijalankan kapan pun dan idempoten: sel yang datanya belum lengkap tetap [TBD]. Tidak ada ambang yang disetel di sini: semua aturan
dikunci di README 30.9 (V1, V2, V3) dan 30.23 (XT) SEBELUM data, dan dihitung oleh analyze_q1.py.

Pemakaian (Python proyek dengan PYTHONPATH ke venv tinynn):
    python fill_manuscript.py --status   hitung run per tahap dan [TBD] yang tersisa (tidak menulis apa pun)
    python fill_manuscript.py            uji kering: tampilkan tabel baru dan jumlah sel yang terisi
    python fill_manuscript.py --write    tulis ke docs/08 (cadangan lebih dulu di docs/_cadangan_manuskrip/)
Energi (Tabel 2) memakai results/public/analysis_energy.json: jalankan analyze_energy.py setelah menyalin log daya 1650 dengan scp.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_apt as apt  # noqa: E402
import analyze_q1 as q  # noqa: E402

ROOT = q.ROOT
MS = ROOT / "docs" / "08_MANUSKRIP_JURNAL_EN.md"
ENERGY = ROOT / "results" / "public" / "analysis_energy.json"
TBD = "[TBD]"
EPOCHS = (25, 50, 100, 200)
EXPECT = {"XE": 2, "XB": 9, "QS": 48, "K10": 9, "XT": 88, "XN1": 7, "XN2": 18, "XN3": 5, "XN4": 12, "XN5": 27, "XW1": 144, "XW1E": 8, "XW2": 48, "XW3": 72, "XA": 18, "T5": 1, "XD": 15, "XR": 4, "XD2": 3, "XJ1": 18}
MINUS = "−"


# ----------------------------------------------------------------------------------------------------------------- format
def thou(n):
    return f"{int(n):,}"


def sg(x, d=2):
    return f"{x:+.{d}f}".replace("-", MINUS)


def pm(m, s, d=2):
    return f"{m:.{d}f} ± {s:.{d}f}" if s is not None else f"{m:.{d}f}"


def acc_cell(vals):
    """Akurasi: n>=3 'rata ± SD'; n<3 dengan keterangan n; kosong -> [TBD]."""
    if not vals:
        return TBD
    n = len(vals)
    m = st.mean(vals)
    if n >= 3:
        return pm(m, st.stdev(vals))
    return f"{pm(m, st.stdev(vals) if n > 1 else None)} (n = {n})"


def pf(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def ci(d, lo, hi):
    return f"{sg(d)} ({sg(lo)} to {sg(hi)})"


def row(*cells):
    return "| " + " | ".join(cells) + " |"


# ----------------------------------------------------------------------------------------------------------------- dados
def energy_by_family():
    if not ENERGY.exists():
        return {}
    d = json.loads(ENERGY.read_text(encoding="utf-8"))
    out = {}
    for fam, spec in q.C10_1650.items():
        keys = set(spec)
        es = [p["energi_kJ"] for p in d["per_run"] if (p["stage"], p["tag"]) in keys and p["dataset"] == "cifar10" and p["gpu"] == "1650"]
        if es:
            out[fam] = (st.mean(es), len(es))
    return out


def stage_counts(rows):
    c = {}
    for r in rows:
        c[r["stage"]] = c.get(r["stage"], 0) + 1
    return c


# ----------------------------------------------------------------------------------------------------------------- Tabel 2
T2 = [("ResNet-tiny", "ResNet-tiny", 109260), ("RepNet", "RepNet", 113230), ("ResNet-8", "ResNet-8", 75050), ("MobileNetV3-small (0.2×)", "MobileNetV3-small", 87274),
      ("ECN (block 5, 32 ch., 7/8)", "ECN b5 32/7/8", 108762), ("MobileNetV2 (0.21×)", "MobileNetV2", 116074), ("ShuffleNetV2 (0.29×)", "ShuffleNetV2", 115420), ("GhostNet (0.16×)", "GhostNet", 112486)]


def build_t2(t1, en):
    out, short = [], []
    for label, fam, par in T2:
        s = t1.get(fam, {"n": 0})
        n = s["n"]
        p = thou(s["params"]) if n else thou(par)
        acc = acc_cell([r_ for r_ in s.get("acc", [])]) if n else TBD
        tim = f"{s['min_mean']:.1f}" if n else TBD
        e = TBD
        if fam in en:
            e = f"{en[fam][0]:.0f}"
            if en[fam][1] < 3:
                short.append((en[fam][1], label.split(" (")[0]))
        out.append(row(label, p, acc, tim, e))
    note = ""
    if short:
        groups = {}
        for k, name in short:
            groups.setdefault(k, []).append(name)

        def join_and(v):
            return v[0] if len(v) == 1 else ", ".join(v[:-1]) + " and " + v[-1]
        note = " Energy is the mean over the runs with a complete power record (" + "; ".join(f"n = {k} for {join_and(v)}" for k, v in sorted(groups.items())) + "; n = 3 for the others)."
    return ["Model", "Parameters", "Test accuracy (%)", "Training time (min)", "Energy (kJ)"], out, note


# ----------------------------------------------------------------------------------------------------------------- Tabel 3
T3_B = ["ResNet-8", "MobileNetV3-small", "MobileNetV2", "ShuffleNetV2", "GhostNet", "ECN b5 32/7/8"]
KELAS = {"A tidak lebih cepat": "A not faster", "A lebih cepat dan sebanding": "A faster, comparable", "A lebih cepat, B lebih akurat": "A faster, B more accurate"}


def build_t3(v1):
    pairs = {(r["A"], r["B"]): r for r in v1}
    n_done = sum(1 for r in v1 if "ratio" in r)
    complete = n_done == 12
    out = []
    for a in q.A_FAMS:
        for b in T3_B:
            r = pairs.get((a, b))
            lab_b = "ECN" if b.startswith("ECN") else b
            if r is None or "ratio" not in r:
                out.append(row(a, lab_b, TBD, TBD, TBD, TBD))
                continue
            p = r["p_acc_holm"] if complete else r["p_acc"]
            out.append(row(a, lab_b, f"{r['ratio']:.2f} ({r['ratio_lo']:.2f}–{r['ratio_hi']:.2f})", ci(r["dacc"], r["dacc_lo"], r["dacc_hi"]), pf(p), KELAS.get(r["kelas"], r["kelas"])))
    hdr = ["A", "B", "ρ (95 % CI)", "Δ (95 % CI)", "p (Holm)" if complete else "p (unadjusted)", "Verdict"]
    cap = ("Pre-specified verdicts for the 12 primary pairs (GTX 1650, CIFAR-10, n = 3 on both sides; ρ = training time of B / training time of A; Δ = accuracy of A − accuracy of B, in points; "
           "95 % CI in parentheses; p: Welch test for Δ, " + ("Holm-adjusted over the 12 pairs)." if complete else "unadjusted until all 12 pairs are available, then Holm-adjusted over the 12 pairs)."))
    return hdr, out, cap, n_done


# ----------------------------------------------------------------------------------------------------------------- Tabel QS (slot 10 rb)
QS_LAB = {"ECN b5 S10": "ECN", "ThriftyRes T30 S10": "ThriftyRes", "RepNet S10": "RepNet", "ResNet-tiny S10": "ResNet-tiny"}


def build_qs(rows):
    qs = q.qs_verdicts(rows)
    pares = {(r["A"], r["B"]): r for r in (qs["pares_200_epoch"] if qs else [])}
    out = []
    for a in q.QS_A:
        for b in q.QS_B:
            r = pares.get((a, b))
            if r is None or "ratio" not in r:
                out.append(row(QS_LAB[a], QS_LAB[b], TBD, TBD, TBD, TBD))
                continue
            out.append(row(QS_LAB[a], QS_LAB[b], f"{r['ratio']:.2f} ({r['ratio_lo']:.2f}–{r['ratio_hi']:.2f})", ci(r["dacc"], r["dacc_lo"], r["dacc_hi"]), pf(r["p_acc"]), KELAS.get(r["kelas"], r["kelas"])))
    return ["A", "B", "ρ (95 % CI)", "Δ (95 % CI)", "p (unadjusted)", "Verdict"], out, qs


# ----------------------------------------------------------------------------------------------------------------- Tabel V1 pada RTX 5060 (replikasi QB oleh run 200 epoch XT)
XT_B = ["ResNet-8", "MobileNetV3-small", "MobileNetV2", "ShuffleNetV2", "GhostNet"]


def build_xtv1(rows):
    xv = q.xt_v1(rows)
    pairs = {(r["A"], r["B"]): r for r in (xv["pasangan"] if xv else [])}
    n_done = sum(1 for r in pairs.values() if "ratio" in r)
    complete = n_done == 10
    out = []
    for a in q.A_FAMS:
        for b in XT_B:
            r = pairs.get((a, b))
            if r is None or "ratio" not in r:
                out.append(row(a, b, TBD, TBD, TBD, TBD))
                continue
            p = r["p_acc_holm"] if complete else r["p_acc"]
            out.append(row(a, b, f"{r['ratio']:.2f} ({r['ratio_lo']:.2f}–{r['ratio_hi']:.2f})", ci(r["dacc"], r["dacc_lo"], r["dacc_hi"]), pf(p), KELAS.get(r["kelas"], r["kelas"])))
    hdr = ["A", "B", "ρ (95 % CI)", "Δ (95 % CI)", "p (Holm)" if complete else "p (unadjusted)", "Verdict"]
    cap = ("Replication of Table 3 on the second GPU: pre-specified verdicts for the 10 pairs at 200 epochs (RTX 5060, bf16, CIFAR-10, recipe R0, n = 3 on both sides; ρ = training time of B / training time of A; "
           "Δ = accuracy of A − accuracy of B, in points; 95 % CI in parentheses; p: Welch test for Δ, " + ("Holm-adjusted over the 10 pairs)." if complete else "unadjusted until all 10 pairs are available, then Holm-adjusted over the 10 pairs)."))
    return hdr, out, cap


# ----------------------------------------------------------------------------------------------------------------- Tabel waktu-ke-akurasi
T4 = [("ResNet-tiny", "resnettiny", 109260), ("RepNet", "repnet", 113230), ("ResNet-8", "resnet8", 75050), ("MobileNetV3-small (0.2×)", "mbv3small", 87274), ("MobileNetV2 (0.21×)", "mbv2", 116074),
      ("ShuffleNetV2 (0.29×)", "shufflenetv2", 115420), ("GhostNet (0.16×)", "ghostnet", 112486), ("ECN (block 5, 32 ch., 7/8; n = 1)", "ecn_b5_32_78", 108762)]


def xt_complete(rows):
    """Keluarga -> True bila setiap seed yang diwajibkan (3; ECN 1) punya keempat panjang epoch."""
    by = {}
    for r in rows:
        if r["stage"] == "XT" and r["dataset"] == "cifar10" and "5060" in r["gpu"]:
            fam = r["tag"].split("_c117450_E")[0]
            by.setdefault(fam, {}).setdefault(r["seed"], set()).add(r["epochs"])
    ok = {}
    for fam, d in by.items():
        need = 1 if fam.startswith("ecn") else 3
        ok[fam] = len(d) >= need and all(set(EPOCHS) <= e for e in d.values())
    return ok


def build_t4(rows):
    tta = q.time_to_accuracy(rows)
    done = xt_complete(rows)
    out, upper = [], False
    for label, key, par in T4:
        rec = tta["keluarga"].get(key) if tta else None
        if rec is None or not done.get(key, False):
            out.append(row(label, thou(par), TBD, TBD, TBD, TBD, TBD))
            continue
        cells = []
        for T in q.XT_TARGETS:
            pt = rec["per_target"][str(int(T))]
            if pt["n_tercapai"] == pt["n"] and pt["n"] >= 1:
                c = pm(pt["mean_menit"], pt["sd_menit"], 1)
                if pt["batas_bawah_titik_pertama"]:
                    c, upper = "≤ " + c, True
                cells.append(c)
            else:
                cells.append("–")
        a200 = rec["akurasi_200"]
        out.append(row(label, thou(par), *cells, pm(st.mean(a200), st.stdev(a200) if len(a200) > 1 else None)))
    cap = ("Training time in minutes (mean ± SD over three seeds) to reach a test accuracy of 85, 88, 89 and 90 % (Eq. 3; RTX 5060, bf16, CIFAR-10, recipe R0). "
           "\"–\": not reached by every seed within 200 epochs. ECN: one seed." + (" \"≤\": the 25-epoch schedule already reaches the target, so the time is an upper bound." if upper else ""))
    return ["Model", "Parameters", "85 %", "88 %", "89 %", "90 %", "Accuracy at 200 epochs (%)"], out, cap, tta


# ----------------------------------------------------------------------------------------------------------------- Tabel 7
SLOTS = [("S5", 5136), ("S10", 9972), ("S15", 15102)]


def build_t7(rows):
    out = []
    for slot, par in SLOTS:
        r0 = [r["test_acc"] for r in rows if r["stage"] in (f"Q1a_{slot}", f"Q1b_{slot}") and r["tag"] == f"ecn_b5_{slot}" and r["dataset"] == "cifar10" and "5060" in r["gpu"]]
        rc = [r["test_acc"] for r in rows if r["stage"] == "K10" and r["tag"] == f"ecn_b5_{slot}_KD150_cutmix_50k"]
        c_r0 = acc_cell(r0)
        c_rc = acc_cell(rc)
        c_d = TBD
        if len(rc) >= 3 and len(r0) >= 3:
            w = q.welch(rc, r0)
            c_d = ci(w[0], w[1], w[2])
        out.append(row(thou(par), c_r0, c_rc, c_d))
    return ["Parameters", "R0", "Final recipe", "Δ (95 % CI)"], out


# ----------------------------------------------------------------------------------------------------------------- Tabel 8
CELLS = [("R0", "no", "no", "45,000", "00_45k"), ("KD only", "yes", "no", "45,000", "10_45k"), ("CutMix only", "no", "yes", "45,000", "01_45k"),
         ("KD + CutMix", "yes", "yes", "45,000", "11_45k"), ("Extra images only", "no", "no", "50,000", "00_50k"), ("Full recipe", "yes", "yes", "50,000", "11_50k")]


def build_t8(rows):
    ab = q.ablation(rows)
    con = {c["sel"]: c for c in ab["kontras_vs_00_45k"]}
    full = len(con) == 5 and all(ab["n"][c] >= 3 for _, _, _, _, c in CELLS)
    out = []
    for lab, kd, cm, img, cell in CELLS:
        vals = [r["test_acc"] for r in rows if r["stage"] == "XA" and r["tag"] == f"resnettiny_{cell}"]
        a = acc_cell(vals)
        if cell == "00_45k":
            out.append(row(lab, kd, cm, img, a, "–", "–"))
            continue
        c = con.get(cell)
        if c is not None and len(vals) >= 3 and ab["n"]["00_45k"] >= 3:
            out.append(row(lab, kd, cm, img, a, ci(c["selisih"], c["lo"], c["hi"]), pf(c["p_holm"]) if full else TBD))
        else:
            out.append(row(lab, kd, cm, img, a, TBD, TBD))
    return ["Cell", "KD", "CutMix", "Images", "Test accuracy (%)", "Δ against R0 (95 % CI)", "p (Holm)"], out, ab, full


# ----------------------------------------------------------------------------------------------------------------- Tabel 9
T9 = [("ResNet-tiny (w = 18)", "ResNet-tiny", 112016), ("RepNet (w = 19)", "RepNet", 116898), ("ResNet-8", "ResNet-8", 87400), ("MobileNetV3-small (0.15×)", "MobileNetV3-small", 80872),
      ("ECN (block 5, 7/8, 29 ch.)", "ECN b5 7/8", 109431)]


def build_t9(rows, t2):
    base = t2.get("ResNet-tiny", {"n": 0})
    rec_rt = [r["test_acc"] for r in rows if r["stage"] == "XR" and r["tag"] == "resnettiny_KD150_cutmix_trainval"]
    rec_ecn = [r["test_acc"] for r in rows if r["stage"] == "XR" and r["tag"] == "ecn_b5_78_KD150_cutmix_trainval"]
    out = []
    for label, fam, par in T9:
        s = t2.get(fam, {"n": 0})
        n = s["n"]
        if n == 0:
            out.append(row(label, thou(par), TBD, TBD, "1.00" if fam == "ResNet-tiny" else TBD, "–" if fam not in ("ResNet-tiny", "ECN b5 7/8") else TBD))
            continue
        ratio = "1.00" if fam == "ResNet-tiny" else (f"{s['min_mean'] / base['min_mean']:.2f}" if base["n"] else TBD)
        if fam == "ResNet-tiny":
            fr = acc_cell(rec_rt)
        elif fam == "ECN b5 7/8":
            fr = acc_cell(rec_ecn)
        else:
            fr = "–"
        out.append(row(label, thou(s["params"]), acc_cell(s["acc"]), f"{s['min_mean']:.1f}", ratio, fr))
    # PLS-Net variante 55 (XD2, README 30.71): v1 tem 125.512 par. com 200 classes (acima do teto 117.450); a 55 (16, 48, 48) tem 106.280
    pls = [r for r in rows if r["stage"] == "XD2" and r["tag"] == "pls55"]
    if len(pls) >= 3 and base["n"]:
        mn = sum(r["train_time_s"] for r in pls) / len(pls) / 60.0
        out.append(row("PLS-Net, variant 55 (16/48/48; narrowed to fit 200 classes)", thou(pls[0]["params_deploy"]), acc_cell([r["test_acc"] for r in pls]), f"{mn:.1f}", f"{mn / base['min_mean']:.2f}", "–"))
    return ["Model", "Parameters", "Test accuracy (%)", "Training time (min)", "Ratio to ResNet-tiny", "Final recipe (%)"], out


# ----------------------------------------------------------------------------------------------------------------- PLS-Net (README 30.39; post hoc, exploratorio)
def build_t13(rows):
    """Tabela 13: acuracia (menit) por jadwal e waktu ke 89 e 90 % (XT + ECN + PLS-Net v1, v4, v12 + controles XN5 quando existirem)."""
    res = apt.compute(rows)
    header = ["Model", "Parameters", "25 epochs", "50 epochs", "100 epochs", "200 epochs", "Time to 89 %", "Time to 90 %"]
    return header, [row(*r) for r in apt.table13_rows(res)], res


def build_t14(res):
    header = ["PLS-Net variant", "Epochs", "Time (min)", "Accuracy (%)", "Best XT family at that time", "Its accuracy (%)", "Difference (95 % CI)"]
    return header, [row(*r) for r in apt.table14_rows(res)]


def build_t15(res):
    """Tabela 15: controles XN5 (aturan K1, K2 dikunci em README 30.39); [TBD] enquanto o XN5 nao estiver completo (3 seeds em 50 e 100 epocas)."""
    header = ["Comparison (A against B at equal training time)", "A − B at 50 epochs (95 % CI)", "A − B at 100 epochs (95 % CI)", "Outcome of the pre-specified rule"]
    c = res["ctrl"]
    out = []
    for label, key in (("PLS-Net v1 against v2, no repetition (rule K1)", "K1"), ("PLS-Net v1 against the aligned ResNet (rule K2)", "K2_v1"), ("PLS-Net v12 against the aligned ResNet (rule K2)", "K2_v12")):
        v = c.get(key)
        if v is None:
            out.append(row(label, TBD, TBD, TBD))
        else:
            p50, p100 = v["pontos"]
            out.append(row(label, apt.fmt_d(p50), apt.fmt_d(p100), f"{v['veredito']} (lower bound above zero at {v['n_lo_positivo']} of 2 schedules)"))
    return header, out


def build_t16():
    """Tabela 16: outras especies de custo de PLS-Net (analyze_axes.py; medicoes de README 30.42 e energia de analyze_energy.py)."""
    import analyze_axes as ax

    res = ax.compute()
    header = ["Model", "Parameters", "MMAC", "Step (ms)", "Operations", "Latency on GPU, fp32 eager / fp16 graph (ms)", "Latency on CPU, one thread (ms)", "Energy of 100 epochs (kJ)"]
    return header, [row(*r) for r in ax.table16_rows(res)]


# ----------------------------------------------------------------------------------------------------------------- benchmark multi-dataset (XW; README 30.46)
def _xw():
    import analyze_xw as xw
    return xw


XW_MODELS = ("ResNet-tiny", "RepNet", "PLS-Net v1", "PLS-Net v12", "ResNet-8", "MobileNetV3-small", "ECN")


def build_t17():
    """Tabela 17: os dez datasets (tamanhos do dataset_smoke.json; Tiny-ImageNet e CIFAR-10 por constantes do protocolo)."""
    import json as _j
    sm = _j.loads((ROOT / "results" / "public" / "dataset_smoke.json").read_text(encoding="utf-8"))
    xw = _xw()
    aug = {"mnist": "crop", "kmnist": "crop", "svhn": "crop", "gtsrb": "crop"}
    cap = {"cifar100": "129,060", "tin32": "117,450"}
    names = dict(xw.DS_NAME)
    names["tin32"] = "Tiny-ImageNet (32×32)"
    note = {"cifar10": "", "cifar100": "", "tin32": "separate protocol (XD, XR)", "fmnist": "", "mnist": "", "kmnist": "Japanese characters", "svhn": "no extra images; unbalanced (4,194 to 12,519 per class)",
            "eurosat": "no official split: stratified 80/20 (ours); 64 to 32 px", "gtsrb": "26,640 training images of the torchvision archive; sign region cropped; unbalanced (132 to 1,361)", "bloodmnist": "MedMNIST v3 at 28×28; unbalanced (844 to 2,340)"}
    rows = []
    for ds in ("cifar10", "cifar100", "tin32", "fmnist", "mnist", "kmnist", "svhn", "eurosat", "gtsrb", "bloodmnist"):
        s = sm[ds]
        rows.append(row(names[ds], str(s["kelas"]), "×".join(str(x) for x in s["bentuk"]), f"{s['n_latih']:,} / {s['n_val']:,} / {s['n_uji']:,}", aug.get(ds, "crop + flip"), cap.get(ds, "117,450"), note[ds] or "–"))
    return ["Dataset", "Classes", "Input (C×H×W)", "Train / validation / test", "Augmentation", "Parameter limit", "Note"], rows


def _cell_acc(a, bal=False):
    if not a:
        return "–"
    v, sd = (a.get("bal"), None) if bal else (a["acc"], a["sd"])
    if v is None:
        return "–"
    if bal:
        return f"{v:.2f}"
    return f"{v:.2f}" + (f" ± {sd:.2f}" if sd is not None else "") + ("" if a["n"] >= 3 else " (n = 1)" if a["n"] == 1 else f" (n = {a['n']})")


def build_t18():
    xw = _xw()
    res = xw.compute(q.load())
    rows = []
    for ds in xw.DS_ORDER:
        rows.append(row(xw.DS_NAME[ds], *[_cell_acc(res["cells"][ds].get(m, {}).get(50)) for m in XW_MODELS]))
    for ds in xw.IMBALANCED:
        rows.append(row(xw.DS_NAME[ds] + " (balanced accuracy)", *[_cell_acc(res["cells"][ds].get(m, {}).get(50), bal=True) for m in XW_MODELS]))
    return ["Dataset"] + list(XW_MODELS), rows


def build_t19():
    xw = _xw()
    res = xw.compute(q.load())
    rows = []
    lrs = {m: [] for m in XW_MODELS}
    for ds in xw.DS_ORDER:
        c = res["cells"][ds]
        rt = c.get("ResNet-tiny", {}).get(50)
        cells = []
        for m in XW_MODELS:
            a = c.get(m, {}).get(50)
            cells.append("–" if not a else f"{a['min']:.2f}" + (" (n = 1)" if a["n"] == 1 else ""))
            if a and rt and m != "ResNet-tiny" and rt["min"] > 0:
                lrs[m].append(math.log(a["min"] / rt["min"]))
        rows.append(row(xw.DS_NAME[ds], *cells))
    rows.append(row("Geometric mean of the ratio to ResNet-tiny", *["1.00" if m == "ResNet-tiny" else (f"{math.exp(st.mean(lrs[m])):.2f}" if lrs[m] else "–") for m in XW_MODELS]))
    return ["Dataset"] + list(XW_MODELS), rows


def build_t20():
    xw = _xw()
    res = xw.compute(q.load())
    rows = []
    for ds in xw.DS_ORDER:
        cells = [xw.DS_NAME[ds]]
        for lab in ("PLS-Net v1", "PLS-Net v12"):
            k = res["k1"][ds][lab]
            cells += ["–", "–", "–"] if k is None else [ci(k["d"], k["lo"], k["hi"]), f"{k['rho']:.2f} ({k['rho_lo']:.2f}–{k['rho_hi']:.2f})", k["classe"]]
        rows.append(row(*cells))
    return ["Dataset", "v1: Δ accuracy (95 % CI)", "v1: ρ (95 % CI)", "v1: class", "v12: Δ accuracy (95 % CI)", "v12: ρ (95 % CI)", "v12: class"], rows


def build_t21():
    xw = _xw()
    res = xw.compute(q.load())
    rows = []
    for ds in xw.DS_ORDER:
        c = res["cells"][ds]
        a, b = c.get("PLS-Net v1", {}).get(200), c.get("ResNet-tiny", {}).get(200)
        k = res["k1_200"][ds]
        rows.append(row(xw.DS_NAME[ds], _cell_acc(b), _cell_acc(a), "–" if k is None else ci(k["d"], k["lo"], k["hi"]), "–" if k is None else f"{k['rho']:.2f} ({k['rho_lo']:.2f}–{k['rho_hi']:.2f})", "–" if k is None else k["classe"]))
    return ["Dataset", "ResNet-tiny (%)", "PLS-Net v1 (%)", "Δ accuracy (95 % CI)", "ρ (95 % CI)", "class"], rows


# ----------------------------------------------------------------------------------------------------------------- programa de penguatan (README 30.48 e 30.50)
def _gap():
    import analyze_gap as ag_
    return ag_


def build_t22():
    g = _gap()
    rows = q.load()
    xp = g.analyze_xp(rows)
    names = (("P0", "none", "–"), ("P32", "stage 1, 32×32", "P32"), ("P16", "stage 2, 16×16", "P16"), ("P8", "stage 3, 8×8", "P8"))
    out = []
    for n, where, key in names:
        a50, a200 = xp["celulas"][50].get(n), xp["celulas"][200].get(n)
        rho = (xp.get("rho") or {}).get(key)
        dl = (xp.get("delta") or {}).get(key)
        out.append(row(f"{n} ({where})" if n != "P0" else "P0 (no repetition)", f"{a200['params']:,}" if a200 else (f"{a50['params']:,}" if a50 else "–"),
                       f"{a50['acc']:.2f}" if a50 else "–", f"{a50['min']:.2f}" if a50 else "–", f"{a200['acc']:.2f}" if a200 else "–", f"{a200['min']:.2f}" if a200 else "–",
                       "1.00" if n == "P0" and a200 else (f"{rho['rho']:.2f} ({rho['lo']:.2f}–{rho['hi']:.2f})" if rho else "–"), "–" if n == "P0" else (ci(dl["d"], dl["lo"], dl["hi"]) if dl else "–")))
    return ["Variant (repeated block)", "Parameters", "Accuracy at 50 epochs (%)", "Time at 50 epochs (min)", "Accuracy at 200 epochs (%)", "Time at 200 epochs (min)", "ρ to P0 at 200 epochs (95 % CI)", "Δ to P0 at 200 epochs (95 % CI)"], out


def build_t23():
    g = _gap()
    xw = _xw()
    x4 = g.analyze_xw4(q.load())
    out = []
    for ds in xw.DS_ORDER:
        r = x4["por_dataset"][ds]
        k5, k6 = r.get("k5"), r.get("k6")
        out.append(row(xw.DS_NAME[ds], "–" if not k5 else ci(k5["d"], k5["lo"], k5["hi"]), "–" if not k5 else f"{k5['rho']['rho']:.2f}", "–" if not k5 else k5["classe"],
                       "–" if not k6 else ci(k6["d"], k6["lo"], k6["hi"]), "–" if not k6 else k6["classe"]))
    return ["Dataset", "v1 − aligned ResNet: Δ (95 % CI)", "ρ (v1 / aligned)", "K5 class", "v1 − v2: Δ (95 % CI)", "K6 class"], out


def build_t24():
    g = _gap()
    rows = q.load()
    xw = _xw()
    out = []

    def add(label, k):
        out.append(row(label, "–" if not k else ci(k["d"], k["lo"], k["hi"]), "–" if not k else f"{k['rho']:.2f} ({k['rho_lo']:.2f}–{k['rho_hi']:.2f})", "–" if not k else k["classe"]))
    base50 = xw.k1_class(g.ag(g.sel(rows, "XN2", "pls1_E50")), g.ag(g.sel(rows, "XT", "resnettiny_c117450_E50")))
    base200 = xw.k1_class(g.ag(g.sel(rows, "XN5", "pls1_E200")), g.ag(g.sel(rows, "XT", "resnettiny_c117450_E200")))
    add("Seeds 0–2, 50 epochs (Section 4.10)", base50)
    add("Seeds 0–2, 200 epochs (Section 4.10)", base200)
    xc = g.analyze_xc(rows)["por_epoca"]
    add("New seeds 3–7, 50 epochs (XC)", xc[50].get("k1"))
    add("New seeds 3–7, 200 epochs (XC)", xc[200].get("k1"))
    xs = g.analyze_xs(rows)["por_ajuste"]
    for key, lab in (("0.2|0.0005", "Learning rate 0.2 (XS)"), ("0.8|0.0005", "Learning rate 0.8 (XS)"), ("0.4|0.00025", "Weight decay 2.5e-4 (XS)"), ("0.4|0.001", "Weight decay 1e-3 (XS)")):
        add(lab, xs[key]["k1"])
    return ["Setting", "Δ accuracy (95 % CI)", "ρ (95 % CI)", "K1 class"], out


def build_t25():
    g = _gap()
    rows = q.load()
    items = (("ResNet-tiny, recipe R0", g.ag(g.sel(rows, "XT", "resnettiny_c117450_E200"))), ("ResNet-tiny, final recipe", g.ag(g.sel(rows, "XK", "resnettiny_KD150_cutmix_50k"))),
             ("PLS-Net v1, recipe R0", g.ag(g.sel(rows, "XN5", "pls1_E200"))), ("PLS-Net v1, final recipe", g.ag(g.sel(rows, "XK", "pls1_KD150_cutmix_50k"))))
    out = []
    for lab, a in items:
        out.append(row(lab, str(a["n"]) if a else "–", "–" if not a else f"{a['acc']:.2f}" + (f" ± {a['sd']:.2f}" if a["sd"] is not None else ""), "–" if not a else f"{a['min']:.1f}"))
    out.append(row("ECN, recipe R0 (GTX 1650; Section 4.2)", "3", f"{g.ECN_R0_117K:.2f} ± 0.06", "231.9"))
    out.append(row("ECN, recipe R0 (RTX 5060; Section 4.3)", "1", "91.84", "83.0"))
    return ["Model and recipe", "n", "Test accuracy (%)", "Training time (min)"], out


def build_t26():
    g = _gap()
    rows = q.load()
    xf = g.analyze_xf(rows)
    out = []
    for lab, k in (("ResNet-tiny", "rt"), ("PLS-Net v1", "v1"), ("PLS-Net v2 (no repetition)", "v2"), ("Aligned ResNet (16, 32, 80)", "alres")):
        a = xf.get(k)
        rho = None
        if a and k not in ("rt",) and xf.get("rt") and a["n"] >= 3:
            runs = {"v1": g.sel(rows, "XF", "pls1_c117450", "cifar10", "1650"), "v2": g.sel(rows, "XF", "pls2_c117450", "cifar10", "1650"), "alres": g.sel(rows, "XF", "alres1_c117450", "cifar10", "1650")}[k]
            keys = set(q.C10_1650.get("ResNet-tiny", ()))
            rt_runs = [r for r in rows if r["dataset"] == "cifar10" and "1650" in r["gpu"] and (r["stage"], r["tag"]) in keys]
            rho = g.ratio_ci(g.ag(runs), g.ag(rt_runs))
        out.append(row(lab, str(a["n"]) if a else "–", "–" if not a else f"{a['acc']:.2f}", "–" if not a else f"{a['min']:.1f}", "1.00" if k == "rt" and a else ("–" if not rho else f"{rho['rho']:.2f} ({rho['lo']:.2f}–{rho['hi']:.2f})")))
    return ["Model", "n", "Test accuracy (%)", "Training time (min)", "ρ to ResNet-tiny (95 % CI)"], out


# ----------------------------------------------------------------------------------------------------------------- estudo de melhoria XI (README 30.55 e 30.57)
XI_MEC = {1: "v1 (reference)", 31: "squeeze-and-excitation in the shared block", 32: "depthwise filter of its own per iteration", 33: "SiLU activation", 34: "six iterations at 8×8",
          35: "multi-scale fusion (pooled stage-2 and stage-3 features)", 36: "wider stage 2 (16, 40, 56)", 37: "control for 38 (16, 32, 56)", 38: "1×1 expansion head (56 to 96)",
          39: "inverted-residual shared block, c3 = 96, expansion 3", 40: "inverted-residual shared block, c3 = 112, expansion 2", 41: "36 + SE + depthwise per iteration + fusion", 42: "36 + head + SE + fusion"}


def build_t27():
    f = ROOT / "results" / "public" / "xi_selecao.json"
    if not f.exists():
        return ["Variant", "Change to v1", "Parameters", "Validation accuracy (%)", "Δ to v1 (points)", "Time per epoch (ratio to v1)", "Within the time limit (≤ 1.35)"], [row("–", "–", "–", "–", "–", "–", "–")]
    d = json.loads(f.read_text(encoding="utf-8"))
    out = []
    for v in sorted(int(k) for k in d["tabela"]):
        x = d["tabela"][str(v)]
        dv = x["d_val"]
        out.append(row("v1" if v == 1 else f"v{v}", XI_MEC.get(v, ""), f"{x['params']:,}", f"{x['val']:.2f}", "–" if v == 1 else f"{dv:+.2f}".replace("-", "\u2212"),
                       f"{x['razao_tempo']:.2f}", "–" if v == 1 else ("yes" if x["razao_tempo"] <= d["max_tempo"] else "no")))
    return ["Variant", "Change to v1", "Parameters", "Validation accuracy (%)", "Δ to v1 (points)", "Time per epoch (ratio to v1)", "Within the time limit (≤ 1.35)"], out


# ----------------------------------------------------------------------------------------------------------------- substituir no md
def try_replace(lines, cap_key, header, body):
    """Como replace_table, mas ignora (None) se a legenda ainda nao existe no manuscrito (secao do benchmark escrita depois dos dados)."""
    try:
        return replace_table(lines, cap_key, header, body)
    except SystemExit:
        return None


def replace_table(lines, cap_key, header, body, caption=None, caption_append=None):
    """Mencari legenda 'Table N. ...' yang memuat cap_key (nomor tabel dipertahankan); caption = isi baru legenda tanpa 'Table N. '."""
    i = next((k for k, l in enumerate(lines) if re.match(r"Table \d+\. ", l) and cap_key in l), None)
    if i is None:
        raise SystemExit(f"legenda tidak ditemukan: {cap_key}")
    prefix = re.match(r"(Table \d+\.) ", lines[i]).group(1)
    if caption:
        lines[i] = prefix + " " + caption
    if caption_append is not None:
        lines[i] = re.sub(r" Energy is the mean over the runs with a complete power record.*$", "", lines[i]) + caption_append
    j = i + 1
    while lines[j].strip() == "":
        j += 1
    k = j
    while k < len(lines) and lines[k].startswith("|"):
        k += 1
    new = [row(*header), "|" + "---|" * len(header)] + body
    changed = lines[j:k] != new
    lines[j:k] = new
    return changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    rows = q.load()
    cnt = stage_counts(rows)
    print("run selesai per tahap:", ", ".join(f"{k} {cnt.get(k, 0)}/{v}" for k, v in EXPECT.items()))
    raw = MS.read_bytes()
    crlf = b"\r\n" in raw
    text = raw.decode("utf-8").replace("\r\n", "\n")
    print(f"[TBD tersisa di naskah: {text.count('[TBD')} (sel tabel dan teks)")
    if a.status:
        return
    lines = text.split("\n")
    t1 = q.table(rows, q.C10_1650, "cifar10", "1650")
    v1 = q.verdicts(t1, q.A_FAMS, [f for f in q.C10_1650 if f not in q.A_FAMS])
    t2 = q.table(rows, q.TIN_5060, "tin32", "5060")
    en = energy_by_family()
    ch = {}
    h, b, note = build_t2(t1, en)
    ch["kesamaan parameter (117 rb)"] = replace_table(lines, "Test accuracy, training time and energy at the common budget", h, b, caption_append=note)
    h, b, cap, n_done = build_t3(v1)
    ch["putusan 12 pasangan"] = replace_table(lines, "Pre-specified verdicts for the 12 primary pairs", h, b, caption=cap)
    h, b, qsv = build_qs(rows)
    ch["slot 10 rb (QS)"] = replace_table(lines, "Pre-specified verdicts at the 10 k-parameter slot", h, b)
    h, b, cap, tta = build_t4(rows)
    ch["waktu-ke-akurasi (XT)"] = replace_table(lines, "Training time in minutes (mean ± SD over three seeds) to reach", h, b, caption=cap)
    h, b, cap = build_xtv1(rows)
    ch["V1 di RTX 5060 (XT 200 epoch)"] = replace_table(lines, "Replication of Table 3 on the second GPU", h, b, caption=cap)
    h, b = build_t7(rows)
    ch["ukuran kecil (K10)"] = replace_table(lines, "ECN (block 5) on CIFAR-10 at about 5 k, 10 k and 15 k parameters", h, b)
    h, b, ab, full = build_t8(rows)
    ch["ablasi (XA)"] = replace_table(lines, "Factorial ablation of the recipe on CIFAR-100", h, b)
    h, b = build_t9(rows, t2)
    ch["Tiny-ImageNet (XD, XR)"] = replace_table(lines, "Tiny-ImageNet at 32×32 (200 classes;", h, b)
    h, b, res_apt = build_t13(rows)
    ch["PLS-Net: jadwal (Tabel 13)"] = replace_table(lines, "Exploratory design study (PLS-Net) against the XT comparators", h, b)
    h, b = build_t14(res_apt)
    ch["PLS-Net: waktu sama (Tabel 14)"] = replace_table(lines, "Accuracy at equal training time", h, b)
    h, b = build_t15(res_apt)
    ch["PLS-Net: kontrol XN5 (Tabel 15)"] = replace_table(lines, "Control experiments (XN5;", h, b)
    h, b = build_t16()
    ch["PLS-Net: sumbu lain (Tabel 16)"] = replace_table(lines, "Other cost axes of PLS-Net", h, b)
    for key, fn, cap in (("benchmark: datasets (Tabel 17)", build_t17, "Public image-classification datasets of the benchmark"), ("benchmark: akurasi (Tabel 18)", build_t18, "Test accuracy (%) of the benchmark at 50 epochs"),
                         ("benchmark: waktu (Tabel 19)", build_t19, "Training time (min) of the benchmark at 50 epochs"), ("benchmark: putusan K1 (Tabel 20)", build_t20, "Pre-specified verdicts K1 of the benchmark"),
                         ("benchmark: 200 epoch (Tabel 21)", build_t21, "200-epoch comparison of ResNet-tiny and PLS-Net v1")):
        h, b = fn()
        r_ = try_replace(lines, cap, h, b)
        if r_ is not None:
            ch[key] = r_
    for key, fn, cap in (("penguatan: posisi (Tabel 22)", build_t22, "Position of the repeated block"), ("penguatan: kontrol lintas dataset (Tabel 23)", build_t23, "Controls of the repetition across datasets"),
                         ("penguatan: ketangguhan (Tabel 24)", build_t24, "Robustness of the advantage of PLS-Net v1"), ("penguatan: resep (Tabel 25)", build_t25, "The final recipe on CIFAR-10"),
                         ("penguatan: GTX 1650 (Tabel 26)", build_t26, "Replication on the GTX 1650")):
        h, b = fn()
        r_ = try_replace(lines, cap, h, b)
        if r_ is not None:
            ch[key] = r_
    h, b = build_t27()
    r_ = try_replace(lines, "Screening of twelve variants of PLS-Net", h, b)
    if r_ is not None:
        ch["perbaikan XI (Tabel 27)"] = r_
    if all(xt_complete(rows).get(k, False) for k in [t[1] for t in T4]):      # XT lengkap: gambar waktu-ke-akurasi nyata (make_paper_figs.py tta) menggantikan penanda
        lines = [ln.replace(" [TBD: placeholder figure until the time-to-accuracy runs have finished]", "") for ln in lines]
    new = "\n".join(lines)
    print("pasangan primer V1 dengan n=3 di kedua sisi:", n_done, "dari 12 | XT run:", (tta or {}).get("n_run", 0), "| XA n:", ab["n"])
    print("tabel yang berubah:", [k for k, v in ch.items() if v] or "tidak ada")
    print(f"[TBD tersisa setelah pengisian: {new.count('[TBD')}")
    if not a.write:
        print("(uji kering; tidak ada yang ditulis. Pakai --write.)")
        return
    if new == text:
        print("tidak ada perubahan.")
        return
    bk = ROOT / "docs" / "_cadangan_manuskrip"
    bk.mkdir(exist_ok=True)
    shutil.copyfile(MS, bk / f"08_{time.strftime('%Y%m%d_%H%M%S')}.md")
    MS.write_bytes((new.replace("\n", "\r\n") if crlf else new).encode("utf-8"))
    print("ditulis:", MS)


if __name__ == "__main__":
    main()
