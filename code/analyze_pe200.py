# -*- coding: utf-8 -*-
"""Analisis PE200 (aturan di README 30.181; ditulis sebelum hasil terkumpul). PLS-Net 200 epoch lawan ECN 50 epoch pada 20 dataset.

Pembanding: ECN R0 50 epoch seperti analisis resmi (analyze_20.py, diimpor apa adanya) dan, bila pemenang tuning bukan R0, ECN disetel (RVE2).
Keluaran: results/public/analysis_pe200.json. Selama run belum lengkap, keluaran ditandai PARSIAL dan tidak ada putusan.
Pakai (di code/): python analyze_pe200.py
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import statistics as st

import numpy as np
from scipy import stats as sps

with contextlib.redirect_stdout(io.StringIO()):
    import analyze_20 as A
import models_extra
import run_experiments as RE
from common import IN_CH, NUM_CLASSES
from models import build, deploy_params

models_extra.PLS_VARIANTS[2528] = dict(c=(16, 40, 76), stem="s1", share=3, n1=1, kind="ir", ir_e=4)

D, S = A.D, list(A.S)
ECN = "ECN b5 32/7/8"
PUB = A.C.RESULTS / "public"
UTAMA = ("pls2528", "pls2028")
KONTROL = ("resnettiny", "repnet")
SETS = {"20": S, "D9": [d for d in S if d in A.OLD], "C11": [d for d in S if d in A.NEWA + A.NEWB]}
B, SEED = 10_000, 20261211


def boot_ci(x):
    x = np.asarray(x, dtype=float)
    m = x[np.random.RandomState(SEED).randint(0, len(x), size=(B, len(x)))].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def wil(x):
    x = np.asarray(x, dtype=float)
    return float(sps.wilcoxon(x, alternative="two-sided").pvalue) if np.any(x != 0) else 1.0


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [0.0] * len(ps), 0.0
    for j, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - j) * ps[i]))
        out[i] = run
    return out


path = A.C.RESULTS / "pilot" / "runs_PE200.jsonl"
rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
cell = {}
for r in rows:
    cell.setdefault((r["tag"].rsplit("_E200", 1)[0], r["dataset"]), {})[r["seed"]] = r
lengkap = {t: [d for d in S if len(cell.get((t, d), {})) == 3] for t in UTAMA + KONTROL}

ecn = {"ECN R0 50": {d: D[(d, ECN)]["acc"] for d in S}}
sel_path = PUB / "rv_selected_hp.json"
sel = json.loads(sel_path.read_text(encoding="utf-8")) if sel_path.exists() else {}
ecn_status = "belum dipilih"
if "ecn" in sel:
    if sel["ecn"]["is_r0"]:
        ecn_status = "R0 menang (tidak ada pembanding kedua)"
    else:
        tuned = {}
        for r in RE.read_runs():
            if r.get("stage") == "RVE2":
                tuned.setdefault(r["dataset"], {})[r["seed"]] = r["test_acc"]
        if all(len(tuned.get(d, {})) == 3 for d in S):
            ecn["ECN disetel 50"] = {d: st.mean(tuned[d].values()) for d in S}
            ecn_status = "disetel, lengkap"
        else:
            ecn_status = "disetel, RVE2 belum lengkap"

ecn_params = {d: deploy_params(build("ecn", IN_CH[d], NUM_CLASSES[d], 32, (5, 7, 8))) for d in S}
oficial = all(len(lengkap[t]) == len(S) for t in UTAMA) and ecn_status in ("R0 menang (tidak ada pembanding kedua)", "disetel, lengkap")
res = {"oficial": oficial, "ecn_status": ecn_status, "lengkap": {t: len(v) for t, v in lengkap.items()}, "hasil": {}}
print("dataset lengkap (3 seed):", res["lengkap"], "| ECN:", ecn_status)
print("STATUS:", "RESMI" if oficial else "PARSIAL, tanpa putusan")

keluarga = []
for t in UTAMA + KONTROL:
    ds = lengkap[t]
    if not ds:
        continue
    acc = {d: st.mean(r["test_acc"] for r in cell[(t, d)].values()) for d in ds}
    menit = {d: st.mean(r["train_time_s"] for r in cell[(t, d)].values()) / 60 for d in ds}
    par = {d: next(iter(cell[(t, d)].values()))["params_deploy"] for d in ds}
    rasio = [menit[d] / D[(d, ECN)]["min"] for d in ds]
    out = {"n": len(ds), "rata_acc": st.mean(acc.values()), "lebih_cepat_dari_ECN50": sum(x < 1 for x in rasio), "rasio_waktu_geo": math.exp(st.mean(map(math.log, rasio))),
           "rasio_waktu_maks": max(rasio), "param_tidak_lebih_banyak": sum(par[d] <= ecn_params[d] for d in ds), "lawan": {}}
    for nama, base in ecn.items():
        v = {}
        for s_nama, s_ds in SETS.items():
            dd = [d for d in s_ds if d in acc]
            if len(dd) < 2:
                continue
            dif = [acc[d] - base[d] for d in dd]
            v[s_nama] = {"n": len(dd), "rata_selisih": st.mean(dif), "ic95": boot_ci(dif), "p": wil(dif), "di_depan": sum(x > 0 for x in dif), "di_belakang": sum(x < 0 for x in dif)}
        out["lawan"][nama] = v
        if t in UTAMA and "20" in v:
            keluarga.append((t, nama, v["20"]))
    res["hasil"][t] = out

for (t, nama, v), ph in zip(keluarga, holm([k[2]["p"] for k in keluarga])):
    v["p_holm"] = ph
    v["menang_akurasi"] = bool(oficial and v["rata_selisih"] > 0 and ph < 0.05)

for t, o in res["hasil"].items():
    print(f"\n{t}: n={o['n']} | akurasi rata-rata {o['rata_acc']:.2f} | lebih cepat dari ECN-50 pada {o['lebih_cepat_dari_ECN50']}/{o['n']} (rasio geo {o['rasio_waktu_geo']:.2f}, maks {o['rasio_waktu_maks']:.2f})"
          f" | param <= ECN pada {o['param_tidak_lebih_banyak']}/{o['n']}")
    for nama, v in o["lawan"].items():
        for s_nama, x in v.items():
            extra = f" Holm {x['p_holm']:.4f}" if "p_holm" in x else ""
            print(f"   - {nama:14s} {s_nama:3s} (n={x['n']:2d}): {x['rata_selisih']:+.2f} IC95 [{x['ic95'][0]:+.2f}, {x['ic95'][1]:+.2f}] p {x['p']:.4f}{extra} | depan {x['di_depan']} belakang {x['di_belakang']}")

if oficial:
    m = res["hasil"]
    h1 = all(v["20"]["menang_akurasi"] for v in m["pls2528"]["lawan"].values())
    res["dugaan"] = {"H1_v2528_menang_signifikan": h1, "H2_v2528_lebih_cepat_20_dari_20": m["pls2528"]["lebih_cepat_dari_ECN50"] == len(S),
                     "H3_ResNet-tiny_di_atas_ECN50": (m["resnettiny"]["lawan"]["ECN R0 50"]["20"]["rata_selisih"] > 0) if len(lengkap["resnettiny"]) == len(S) else None,
                     "H4_v2528_v2028_selisih<0,3": abs(m["pls2528"]["rata_acc"] - m["pls2028"]["rata_acc"]) < 0.3}
    print("\ndugaan:", json.dumps(res["dugaan"]))

PUB.mkdir(parents=True, exist_ok=True)
(PUB / "analysis_pe200.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
print("\ngravado results/public/analysis_pe200.json")
