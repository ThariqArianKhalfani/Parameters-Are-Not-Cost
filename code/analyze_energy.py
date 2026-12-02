# -*- coding: utf-8 -*-
"""Analisis energi per run (README 29.3 dan 30.9 V5; didefinisikan SEBELUM data).

Energi run = integral waktu (trapesium) dari daya papan GPU (nvidia-smi power.draw, 1 sampel/detik) antara `wall_start` dan `wall_end` rekam hasil (detik epoch).
Cap waktu log daya = waktu lokal mesin pencatat (format 'YYYY/MM/DD HH:MM:SS.mmm'), diubah ke detik epoch dengan zona waktu lokal laptop ini (kedua mesin berjam sama,
selisih < 1 detik pada 2026-11-11). Hanya run yang mempunyai wall_start/wall_end (kode train.py sejak 2026-11-11 02:05) dan log daya yang menutup seluruh selang
(tanpa celah > 3 detik) yang dihitung; sisanya dilaporkan sebagai "tanpa energi". Hanya DAYA PAPAN GPU (bukan CPU, memori sistem, pendingin); rasio hanya sah di dalam satu mesin.
Pemakaian: python analyze_energy.py [--log5060 logs/power_5060.csv] [--log1650 results/power_1650.csv]   (berkas 1650 diambil dari mesin kedua dengan scp)
Keluaran: results/public/analysis_energy.json
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import statistics as st
import time
from pathlib import Path

import analyze_q1 as q

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "public" / "analysis_energy.json"


def read_log(path):
    ts, w = [], []
    for line in open(path, encoding="utf-8", errors="replace"):
        p = [x.strip() for x in line.split(",")]
        if len(p) < 2:
            continue
        try:
            t = time.mktime(time.strptime(p[0].split(".")[0], "%Y/%m/%d %H:%M:%S")) + float("0." + p[0].split(".")[1] if "." in p[0] else 0)
            ts.append(t)
            w.append(float(p[1]))
        except (ValueError, IndexError):
            continue
    return ts, w


def energy(ts, w, t0, t1):
    """Energi (joule), daya rata-rata (W), dan cakupan; None bila log tidak menutup selang atau ada celah > 3 detik."""
    if not ts or t0 < ts[0] or t1 > ts[-1]:
        return None
    i, j = bisect.bisect_left(ts, t0), bisect.bisect_right(ts, t1)
    seg = list(zip(ts[i:j], w[i:j]))
    if len(seg) < 2:
        return None
    if max(b[0] - a[0] for a, b in zip(seg, seg[1:])) > 3.0 or seg[0][0] - t0 > 3.0 or t1 - seg[-1][0] > 3.0:
        return None
    e = sum((b[0] - a[0]) * (a[1] + b[1]) / 2 for a, b in zip(seg, seg[1:]))
    return e, e / (seg[-1][0] - seg[0][0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log5060", default=str(ROOT / "logs" / "power_5060.csv"))
    ap.add_argument("--log1650", default=str(ROOT / "results" / "power_1650.csv"))
    a = ap.parse_args()
    logs = {}
    for tag, path in (("5060", a.log5060), ("1650", a.log1650)):
        if Path(path).exists():
            logs[tag] = read_log(path)
            print(f"log daya {tag}: {len(logs[tag][0])} sampel, {time.strftime('%F %T', time.localtime(logs[tag][0][0]))} sampai {time.strftime('%F %T', time.localtime(logs[tag][0][-1]))}")
    rows = q.load()
    per_run, skipped = [], 0
    for r in rows:
        if "wall_start" not in r:
            continue
        tag = "5060" if "5060" in r["gpu"] else ("1650" if "1650" in r["gpu"] else None)
        if tag not in logs:
            skipped += 1
            continue
        e = energy(*logs[tag], r["wall_start"], r["wall_end"])
        if e is None:
            skipped += 1
            continue
        per_run.append({"run_id": r["run_id"], "stage": r["stage"], "tag": r["tag"], "dataset": r["dataset"], "seed": r["seed"], "gpu": tag, "energi_kJ": e[0] / 1e3, "daya_rata2_W": e[1],
                        "detik": r["wall_end"] - r["wall_start"], "train_time_s": r["train_time_s"], "test_acc": r["test_acc"], "resumed_from_ep": r.get("resumed_from_ep")})
    print(f"{len(per_run)} run punya energi; {skipped} run punya wall_start tetapi log daya tidak menutup selangnya")
    by = {}
    for p in per_run:
        by.setdefault((p["stage"], p["tag"], p["dataset"]), []).append(p)
    fam = {}
    for (stg, tg, ds), v in sorted(by.items()):
        ek = [x["energi_kJ"] for x in v]
        fam[f"{stg}|{tg}|{ds}"] = {"n": len(v), "energi_kJ_mean": st.mean(ek), "energi_kJ_sd": st.stdev(ek) if len(ek) > 1 else None, "daya_W_mean": st.mean([x["daya_rata2_W"] for x in v]), "wh_per_run": st.mean(ek) / 3.6,
                                   "acc_mean": st.mean([x["test_acc"] for x in v])}
    pairs = []
    for name, spec_map, ds, gsub in (("cifar10_gtx1650", q.C10_1650, "cifar10", "1650"), ("tin32_rtx5060", q.TIN_5060, "tin32", "5060")):
        def grp(f):
            keys = set(spec_map[f])
            return [p for p in per_run if (p["stage"], p["tag"]) in keys and p["dataset"] == ds and p["gpu"] == gsub]
        for A in q.A_FAMS:
            for B in spec_map:
                if B in q.A_FAMS or B == A:
                    continue
                ga, gb = grp(A), grp(B)
                if not ga or not gb:
                    continue
                ea, eb = [x["energi_kJ"] for x in ga], [x["energi_kJ"] for x in gb]
                row = {"kelompok": name, "A": A, "B": B, "nA": len(ea), "nB": len(eb), "energi_A_kJ": st.mean(ea), "energi_B_kJ": st.mean(eb), "rasio_titik": st.mean(eb) / st.mean(ea),
                       "daya_A_W": st.mean([x["daya_rata2_W"] for x in ga]), "daya_B_W": st.mean([x["daya_rata2_W"] for x in gb])}
                if len(ea) >= 3 and len(eb) >= 3:
                    w = q.welch([math.log(x) for x in eb], [math.log(x) for x in ea])
                    row.update({"rasio": math.exp(w[0]), "rasio_lo": math.exp(w[1]), "rasio_hi": math.exp(w[2])})
                pairs.append(row)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"per_run": per_run, "per_konfigurasi": fam, "pasangan": pairs, "run_tanpa_energi": skipped}, indent=1, ensure_ascii=False), encoding="utf-8")
    for k, v in fam.items():
        print(f"  {k:60s} n={v['n']} energi {v['energi_kJ_mean']:.0f} kJ ({v['wh_per_run']:.0f} Wh), daya rata-rata {v['daya_W_mean']:.1f} W")
    for p in pairs:
        extra = f", IK95 {p['rasio_lo']:.2f}-{p['rasio_hi']:.2f}" if "rasio" in p else " (belum n=3)"
        print(f"  {p['kelompok']}: energi {p['B']}/{p['A']} = {p['rasio_titik']:.2f}x{extra}; daya rata-rata A {p['daya_A_W']:.1f} W, B {p['daya_B_W']:.1f} W")
    print("tersimpan", OUT)


if __name__ == "__main__":
    main()
