# -*- coding: utf-8 -*-
"""Susun results/REPORT.md: tabel tiap tahap dan PENILAIAN TARGET README bagian 9 memakai aturan yang dikunci (tidak ada tafsiran bebas).

    python make_report.py
"""
from __future__ import annotations

import json
import math
from collections import defaultdict

import numpy as np
from scipy import stats

from analyze import ci95, speed_table, table
from common import RESULTS
from run_experiments import read_runs, settings

TARGETS = {"cifar10": {"param_max": 40_000, "ref": 91.0, "min": 91.0, "real": 91.6, "stretch": 92.0, "stretch_ci": True, "nama": "B10 CIFAR-10 (<= 40.000 parameter)"},
           "cifar100": {"param_max": 600_000, "ref": 74.3, "min": 74.3, "real": 75.2, "stretch": 76.0, "stretch_ci": False, "nama": "B100 CIFAR-100 (<= 600.000 parameter)"}}


def assess_accuracy(rows, st) -> str:
    out = ["### Penilaian target akurasi (S6, jadwal panjang)", "", "Aturan dikunci (README 9): minimum = rata-rata >= acuan; realistis = rata-rata >= acuan + 2 galat baku; stretch B10 = rata-rata >= 92,0 DAN batas bawah IK 95% > 91,0; "
           "stretch B100 = rata-rata >= 76,0. \"Melampaui acuan\" hanya bila rata-rata >= ambang DAN batas bawah IK 95% > acuan. Label \"SOTA per anggaran\" dilarang sebelum pemeriksaan literatur per anggaran.", "",
           "| target | konfigurasi | epoch | n | uji rata-rata ± SD | IK 95% | parameter inferensi | minimum | realistis | stretch | melampaui acuan (IK bawah > acuan) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for ds, tg in TARGETS.items():
        g = defaultdict(list)
        for r in rows:
            if r["stage"] == "S6" and r["dataset"] == ds:
                g[(r["tag"], r["epochs"])].append(r)
        if not g:
            out.append(f"| {tg['nama']} | (belum ada data S6) | | | | | | | | | |")
            continue
        for (tag, ep), rs in g.items():
            t = [r["test_acc"] for r in rs]
            m, c = float(np.mean(t)), ci95(t)
            lo = m - c if c == c else float("nan")
            p = rs[0]["params_deploy"]
            ok = lambda b: "YA" if b else "tidak"
            fits = p <= tg["param_max"]
            mn, rl = m >= tg["min"] and fits, m >= tg["real"] and fits
            stt = (m >= tg["stretch"] and (lo > 91.0 if tg["stretch_ci"] else True)) and fits
            beat = m >= tg["real"] and lo > tg["ref"] and fits
            sd = float(np.std(t, ddof=1)) if len(t) > 1 else float("nan")
            out.append(f"| {tg['nama']} | {tag} | {ep} | {len(t)} | {m:.2f} ± {sd:.2f} | [{lo:.2f}; {m + c:.2f}] | {p:,} ({'muat' if fits else 'MELEBIHI anggaran'}) | {ok(mn)} | {ok(rl)} | {ok(stt)} | {ok(beat)} |")
    return "\n".join(out) + "\n"


def assess_speed(rows) -> str:
    s1 = [r for r in rows if r["stage"] == "S1"]
    if not s1:
        return ""
    g = defaultdict(list)
    for r in s1:
        g[r["tag"]].append(r["epoch_time_median_s"])
    base = float(np.mean(g["cpu_fp32"]))
    best_tag = min(g, key=lambda t: np.mean(g[t]))
    x = base / float(np.mean(g[best_tag]))
    tier = "stretch (>= 8x)" if x >= 8 else "realistis (>= 4x)" if x >= 4 else "minimum (>= 2x)" if x >= 2 else "BELUM mencapai minimum (2x)"
    return (f"### Penilaian target kecepatan latih\n\nVarian tercepat: `{best_tag}` = {np.mean(g[best_tag]):.2f} dtk/epoch lawan {base:.2f} (data CPU FP32), percepatan **{x:.2f}x** -> {tier}.\n"
            f"(Model sekecil ini dibatasi overhead peluncuran kernel, bukan komputasi; lihat tabel S1.)\n")


def assess_efficiency(rows, st) -> str:
    inf_path = RESULTS / "inference.json"
    inf = json.loads(inf_path.read_text(encoding="utf-8")) if inf_path.exists() else {}
    best = st.get("best_arch_cifar10")
    if not best:
        return ""
    out = ["### Penilaian target C (efisiensi, CIFAR-10, jadwal 30 epoch, resep sama)", ""]
    ours_tag, base_tag = f"{best['model']}|{best['recipe']}", f"mbv3small_w1.0|{best['recipe']}"
    pool = {tag: [r for r in rows if r["stage"] == "S3" and r["tag"] == tag] for tag in (ours_tag, base_tag)}
    if not pool[ours_tag] or not pool[base_tag]:
        return "\n".join(out + ["(data S3 belum lengkap)", ""])
    a = [r["test_acc"] for r in pool[ours_tag]]
    b = [r["test_acc"] for r in pool[base_tag]]
    diff = float(np.mean(a) - np.mean(b))
    pw = stats.ttest_ind(a, b, equal_var=False).pvalue if len(a) > 1 and len(b) > 1 else float("nan")
    pr = pool[ours_tag][0]["params_deploy"] / pool[base_tag][0]["params_deploy"]

    def lat(tag):
        rid = next((r["run_id"] for r in pool[tag] if r["seed"] == 0), None)
        d = inf.get(rid.replace("|", "_")) if rid else None
        return None if d is None else d["bench"]["fp32|NCHW|eager"].get("median_ms")

    la, lb = lat(ours_tag), lat(base_tag)
    lr = (la / lb) if la and lb else float("nan")
    non_inf = diff >= -1.0
    out += [f"Model kami (terbaik menurut validasi S3): `{ours_tag}`; baseline: `{base_tag}` (lebar 1,0).", "",
            f"- Akurasi uji: {np.mean(a):.2f} lawan {np.mean(b):.2f}; selisih {diff:+.2f} poin (Welch p = {pw:.4f}); batas non-inferioritas -1,0 poin: **{'terpenuhi' if non_inf else 'TIDAK terpenuhi'}**.",
            f"- Parameter inferensi: {pool[ours_tag][0]['params_deploy']:,} lawan {pool[base_tag][0]['params_deploy']:,} -> rasio {pr:.3f} (target realistis <= 0,50: **{'YA' if pr <= 0.5 else 'tidak'}**).",
            f"- Latensi batch-1 FP32 eager (RTX 5060 Laptop): {('%.2f' % la) if la else '-'} ms lawan {('%.2f' % lb) if lb else '-'} ms -> rasio {lr:.3f} (target realistis <= 0,70: **{'YA' if lr == lr and lr <= 0.7 else 'tidak' if lr == lr else 'belum diukur'}**).", ""]
    return "\n".join(out)


def assess_inference() -> str:
    p = RESULTS / "inference.json"
    if not p.exists():
        return ""
    inf = json.loads(p.read_text(encoding="utf-8"))
    out = ["### S5 inferensi (RTX 5060 Laptop)", "",
           "| model | param inferensi | MAC (juta) | uji model latih | uji model inferensi | prediksi sama (%) | b1 FP32 eager (ms) | b1 FP16 CL eager (ms) | b1 FP16 CL graph (ms) | throughput b256 FP16 (gambar/dtk) | puncak memori b1 (MiB) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in sorted(inf.items()):
        b = r["bench"]
        g = lambda key: b.get(key, {}).get("median_ms", float("nan"))
        thr = b["throughput_img_per_s_b256_CL"].get("fp16")
        out.append(f"| {k[:58]} | {r['params_deploy']:,} | {r['macs'] / 1e6:.1f} | {r['test_acc_train_fp32']:.2f} | {r['test_acc_deploy_fp32']:.2f} | {r['prediksi_sama_persen']:.2f} | {g('fp32|NCHW|eager'):.2f} | {g('fp16|CL|eager'):.2f} | {g('fp16|CL|graph'):.2f} | "
                   f"{thr if isinstance(thr, str) else f'{thr:,.0f}'} | {b['peak_mem_mib_b1_fp32']:.0f} |")
    return "\n".join(out) + "\n"


def main():
    rows, st = read_runs(), settings()
    parts = ["# Laporan otomatis (dibuat oleh code/make_report.py)", "", f"Jumlah run tercatat: {len(rows)}. Keputusan data-dependen: `{json.dumps(st, ensure_ascii=False)}`", ""]
    parts.append(speed_table())
    parts.append(assess_speed(rows))
    for stage, ref, ep, ds, title in (("T", "teacher", None, None, "Guru"), ("S2a", "lr0.2_wd0.0005", 30, None, "S2a"), ):
        parts.append(table([stage], ref, ep, ds, title))
    parts.append(table(["S2", "S2b"], "R0", None, "cifar10", "S2 ablasi resep (CIFAR-10, resnettiny, anggaran 40.000; epoch 30, R6 = 60)"))
    parts.append(table(["S3"], "resnettiny|R0", 30, "cifar10", "S3 arsitektur CIFAR-10 (anggaran 40.000, kecuali mbv3small_w1.0)"))
    parts.append(table(["S4"], "mbv3small_w1.0|R0", 30, "cifar100", "S4 CIFAR-100 (anggaran 600.000, kecuali mbv3small_w1.0)"))
    parts.append(table(["S6"], "", None, None, "S6 jadwal panjang"))
    parts.append(assess_accuracy(rows, st))
    parts.append(assess_efficiency(rows, st))
    parts.append(assess_inference())
    txt = "\n".join(p for p in parts if p)
    (RESULTS / "REPORT.md").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
