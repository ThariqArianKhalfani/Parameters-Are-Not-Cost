# -*- coding: utf-8 -*-
"""Analisis statistik hasil (README bagian 8): rata-rata, SD, IK 95% (t), selisih terhadap acuan, uji Welch, bootstrap IK selisih, d Cohen, Holm,
McNemar per pasangan seed, tabel kecepatan (S1). Keluaran: results/tables/<tahap>.md

    python analyze.py --stage S2 --ref R0
"""
from __future__ import annotations

import argparse
import math
from collections import defaultdict

import numpy as np
from scipy import stats

from common import RESULTS, test_labels
from run_experiments import read_runs


def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float("nan")
    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))


def boot_diff(a, b, B=10_000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = np.array([rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(B)])
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def preds_path(r):
    return RESULTS / "preds" / f"{r['run_id'].replace('|', '_')}.npy"


def mcnemar_p(ra, rb, y):
    pa, pb = np.load(preds_path(ra)), np.load(preds_path(rb))
    ca, cb = pa == y, pb == y
    b, c = int((ca & ~cb).sum()), int((~ca & cb).sum())
    return 1.0 if b + c == 0 else float(stats.binomtest(min(b, c), b + c, 0.5).pvalue)


def fmt(x, d=2):
    return "-" if x is None or (isinstance(x, float) and x != x) else f"{x:.{d}f}"


def group_rows(rows, stage, epochs=None, dataset=None):
    g = defaultdict(list)
    for r in rows:
        if r["stage"] in stage and (epochs is None or r["epochs"] == epochs) and (dataset is None or r["dataset"] == dataset):
            g[(r["dataset"], r["tag"], r["epochs"])].append(r)
    return g


def table(stage_names, ref_tag, epochs=None, dataset=None, title=""):
    rows = read_runs()
    g = group_rows(rows, stage_names, epochs, dataset)
    if not g:
        return f"### {title}\n\n(belum ada data)\n"
    out = [f"### {title}", "", f"Acuan perbandingan: `{ref_tag}`. Akurasi uji dalam persen; n = jumlah seed. Seleksi memakai akurasi validasi.", "",
           "| dataset | konfigurasi | epoch | n | uji rata-rata ± SD | IK 95% | uji TTA | validasi | param inferensi | MAC (juta) | s/epoch | selisih vs acuan | p Welch | p Holm | d | IK 95% bootstrap selisih | McNemar (seed p<0,05) |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    keys = sorted(g)
    for ds in sorted({k[0] for k in keys}):
        sub = [k for k in keys if k[0] == ds]
        refk = next((k for k in sub if k[1] == ref_tag), None)
        res = {}
        for k in sub:
            rs = g[k]
            t = [r["test_acc"] for r in rs]
            row = {"n": len(rs), "m": float(np.mean(t)), "sd": float(np.std(t, ddof=1)) if len(t) > 1 else float("nan"), "ci": ci95(t),
                   "tta": float(np.mean([r["test_acc_tta"] for r in rs])), "val": float(np.mean([r["val_acc"] for r in rs])), "p": rs[0]["params_deploy"],
                   "macs": rs[0]["macs"] / 1e6, "ep": float(np.mean([r["epoch_time_median_s"] for r in rs]))}
            if refk and k != refk and len(t) > 1 and len(g[refk]) > 1:
                tr = [r["test_acc"] for r in g[refk]]
                tt = stats.ttest_ind(t, tr, equal_var=False)
                sp = math.sqrt((np.var(t, ddof=1) + np.var(tr, ddof=1)) / 2)
                lo, hi = boot_diff(t, tr)
                y = test_labels(ds)
                seeds_a, seeds_b = {r["seed"]: r for r in rs}, {r["seed"]: r for r in g[refk]}
                pairs = [(seeds_a[s], seeds_b[s]) for s in seeds_a if s in seeds_b]
                try:
                    mc = [mcnemar_p(a_, b_, y) for a_, b_ in pairs]
                    mcs = f"{sum(p < 0.05 for p in mc)}/{len(mc)}"
                except Exception:  # noqa: BLE001
                    mcs = "-"
                row.update({"diff": row["m"] - float(np.mean(tr)), "pw": float(tt.pvalue), "d": (row["m"] - float(np.mean(tr))) / sp if sp > 0 else float("nan"), "boot": f"[{lo:+.2f}; {hi:+.2f}]", "mc": mcs})
            res[k] = row
        comp = [k for k in sub if "pw" in res[k]]
        for k, pa in zip(comp, holm([res[k]["pw"] for k in comp])):
            res[k]["ph"] = pa
        for k in sub:
            r = res[k]
            out.append(f"| {ds} | {k[1]} | {k[2]} | {r['n']} | {fmt(r['m'])} ± {fmt(r['sd'])} | ±{fmt(r['ci'])} | {fmt(r['tta'])} | {fmt(r['val'])} | {r['p']:,} | {fmt(r['macs'], 1)} | {fmt(r['ep'], 1)} | "
                       f"{('%+.2f' % r['diff']) if 'diff' in r else '(acuan)' if k == refk else '-'} | {fmt(r.get('pw'), 4)} | {fmt(r.get('ph'), 4)} | {fmt(r.get('d'))} | {r.get('boot', '-')} | {r.get('mc', '-')} |")
    return "\n".join(out) + "\n"


def speed_table():
    rows = [r for r in read_runs() if r["stage"] == "S1"]
    if not rows:
        return "### S1 kecepatan latih\n\n(belum ada data)\n"
    g = defaultdict(list)
    for r in rows:
        g[r["tag"]].append(r)
    base = np.mean([r["epoch_time_median_s"] for r in g["cpu_fp32"]]) if "cpu_fp32" in g else float("nan")
    out = ["### S1 kecepatan latih (CIFAR-10, resnettiny B10, median s/epoch setelah 1 epoch pemanasan, rata-rata 3 pengulangan)", "",
           "| varian | s/epoch | ± SD | gambar/detik | percepatan vs data-CPU FP32 | puncak memori latih (MiB) | akurasi uji (4 epoch; bukan target) |", "|---|---|---|---|---|---|---|"]
    for t in ("cpu_fp32", "gpu_fp32", "gpu_bf16", "gpu_bf16_cl", "gpu_bf16_cl_bs512"):
        if t not in g:
            continue
        e = [r["epoch_time_median_s"] for r in g[t]]
        out.append(f"| {t} | {np.mean(e):.2f} | {np.std(e, ddof=1) if len(e) > 1 else float('nan'):.2f} | {np.mean([r['imgs_per_s'] for r in g[t]]):,.0f} | {base / np.mean(e):.2f}x | "
                   f"{np.mean([r['peak_mem_train_mib'] for r in g[t]]):.0f} | {np.mean([r['test_acc'] for r in g[t]]):.2f} |")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--ref", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--dataset", default=None)
    a = ap.parse_args()
    (RESULTS / "tables").mkdir(parents=True, exist_ok=True)
    s = a.stage
    if s == "S1":
        txt = speed_table()
    elif s == "S2a":
        txt = table(["S2a"], "lr0.2_wd0.0005", a.epochs, title="S2a pindai LR dan weight decay (1 seed; dipilih menurut validasi)")
    elif s == "S2":
        txt = table(["S2", "S2b"], a.ref or "R0", a.epochs, title="S2 ablasi resep (CIFAR-10, resnettiny, anggaran 40.000)")
    elif s == "S3":
        txt = table(["S3"], a.ref or "resnettiny|R0", a.epochs, "cifar10", "S3 arsitektur CIFAR-10 (anggaran 40.000, kecuali mbv3small_w1.0)")
    elif s == "S4":
        txt = table(["S4"], a.ref or "mbv3small_w1.0|R0", a.epochs, "cifar100", "S4 CIFAR-100 (anggaran 600.000, kecuali mbv3small_w1.0)")
    elif s == "S6":
        txt = table(["S6"], a.ref or "", None, None, "S6 jadwal panjang (uji target)")
    elif s == "T":
        txt = table(["T"], "teacher", None, None, "Guru (ResNet-18)")
    else:
        raise SystemExit("tahap tidak dikenal")
    (RESULTS / "tables" / f"{s}.md").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
