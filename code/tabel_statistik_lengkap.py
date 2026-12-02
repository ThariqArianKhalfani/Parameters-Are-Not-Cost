# -*- coding: utf-8 -*-
"""Tabel estatistica COMPLETA de todos os sumbus em todos os 9 datasets (RTX 5060, R0, 50 epocas), a pedido do usuario (15 de novembro de 2026): acuracia de teste (media, DP, n), tempo de treino, memoria de pico de treino
(por dataset, dos proprios run), latencia GPU eager e CPU 1 thread, MACs e parametros (CIFAR-10, sessao unica), e diferencas de acuracia com IC95 Welch (v2028 e v1 contra ECN, ResNet-8, RepNet e ResNet-tiny).
Reaproveita as fontes de rank_5sumbu_datasets.py (mesmas run). Saidas: results/public/statistik_semua_sumbu_9dataset.csv e results/public/statistik_semua_sumbu_9dataset.json. Uso: python tabel_statistik_lengkap.py"""
from __future__ import annotations

import contextlib
import csv
import io
import json
import statistics as st

with contextlib.redirect_stdout(io.StringIO()):
    import rank_5sumbu_datasets as R

q, C, rows, DS, NM = R.q, R.C, R.rows, R.DS, R.NM
M = [m for m in R.M if m not in ("PLS-Net v2002", "PLS-Net v2006")]
PUB = C.RESULTS / "public"
long = []
stat = {}
for d in DS:
    for m in M:
        accs = R.pegar_acc(R.ACC[m], d)
        sp = [s for s in R.CUSTO[m] if len(s) == 2 or d in s[2]]
        rr = [r for s in sp for r in rows if r["stage"] == s[0] and r["tag"] == s[1] and r["dataset"] == d]
        t = [r["train_time_s"] / 60 for r in rr]
        mem = [r["peak_mem_train_mib"] for r in rr]
        lat = R.LAT[m]
        rec = {"dataset": NM[d], "modelo": m, "n": len(accs), "acc_media": st.mean(accs), "acc_dp": st.stdev(accs) if len(accs) > 1 else 0.0, "tempo_min": st.mean(t), "tempo_dp": st.stdev(t) if len(t) > 1 else 0.0,
               "mem_mib": st.mean(mem), "gpu_eager_ms": lat["lat_gpu"], "cpu1_ms": lat["lat_cpu"], "macs_M": lat["macs"] / 1e6, "params": lat["params"]}
        long.append(rec)
        stat[(d, m)] = (accs, rec)
with open(PUB / "statistik_semua_sumbu_9dataset.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(long[0]))
    w.writeheader()
    w.writerows(long)
order = sorted(M, key=lambda m: st.mean(stat[(d, m)][1]["acc_media"] for d in DS), reverse=True)
hdr = " ".join(f"{NM[d]:>11s}" for d in DS)
print("1) ACURACIA DE TESTE (%) media ± DP (n) — 50 epocas, R0\n")
print(f"{'modelo':20s} {hdr}")
for m in order:
    print(f"{m:20s} " + " ".join(f"{stat[(d, m)][1]['acc_media']:6.2f}±{stat[(d, m)][1]['acc_dp']:4.2f}" for d in DS) + f"   n={stat[('cifar10', m)][1]['n']}/{stat[('mnist', m)][1]['n']}")
print("\n2) TEMPO DE TREINO (min, media)\n")
print(f"{'modelo':20s} {hdr}")
for m in order:
    print(f"{m:20s} " + " ".join(f"{stat[(d, m)][1]['tempo_min']:11.2f}" for d in DS))
print("\n3) MEMORIA DE PICO DE TREINO (MiB, media; derau alto)\n")
print(f"{'modelo':20s} {hdr}")
for m in order:
    print(f"{m:20s} " + " ".join(f"{stat[(d, m)][1]['mem_mib']:11.0f}" for d in DS))
print("\n4) SUMBUS ESTATICOS (CIFAR-10, sessao unica; iguais para todos os datasets)\n")
print(f"{'modelo':20s} {'GPU eager ms':>13s} {'CPU 1thr ms':>12s} {'MACs M':>8s} {'params':>9s}")
for m in order:
    r = stat[("cifar10", m)][1]
    print(f"{m:20s} {r['gpu_eager_ms']:13.2f} {r['cpu1_ms']:12.2f} {r['macs_M']:8.1f} {r['params']:9,d}")
print("\n5) DIFERENCA DE ACURACIA (A - B, pontos) com IC95 Welch; * = A 'unggul' (IC > 0), # = A 'kalah' (IC < 0), sem marca = seri\n")
pares = (("PLS-Net v2028", "ECN b5 32/7/8"), ("PLS-Net v2028", "ResNet-8"), ("PLS-Net v2028", "RepNet"), ("PLS-Net v2028", "ResNet-tiny"), ("PLS-Net v1", "ResNet-8"), ("PLS-Net v1", "ResNet-tiny"), ("PLS-Net v1", "ECN b5 32/7/8"))
res5 = {}
for A, B in pares:
    cel = []
    for d in DS:
        a, b = stat[(d, A)][0], stat[(d, B)][0]
        dd, lo, hi = q.welch(a, b)[:3]
        marca = "*" if lo > 0 else ("#" if hi < 0 else " ")
        cel.append(f"{dd:+5.2f}{marca}")
        res5[f"{A} - {B} | {NM[d]}"] = {"d": dd, "lo": lo, "hi": hi}
    nu = sum(1 for c in cel if c.endswith("*"))
    nk = sum(1 for c in cel if c.endswith("#"))
    print(f"{A[:13]:13s} - {B[:13]:13s} " + " ".join(f"{c:>11s}" for c in cel) + f"   unggul {nu} | kalah {nk} | seri {9 - nu - nk}")
print("   (kolom: " + ", ".join(NM[d] for d in DS) + ")")
(PUB / "statistik_semua_sumbu_9dataset.json").write_text(json.dumps({"long": long, "diferencas": res5}, indent=1, ensure_ascii=False), encoding="utf-8")
print("\ntersimpan results/public/statistik_semua_sumbu_9dataset.csv e .json")
