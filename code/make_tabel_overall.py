# -*- coding: utf-8 -*-
"""Tabelas OVERALL (README 30.144; atas permintaan do usuario): (1) acuracia media de cada modelo nos 20 datasets; (2) tempo de treino de cada modelo em cada um dos 20 datasets e totais; (3) tempo de inferencia (GPU eager batch 1, CPU 1 thread).
Mesmos dados e mesmas regras de analyze_20.py (importado; nada e re-decidido). Saida: results/public/tabel_overall.json (resumo por modelo + matrizes modelo x dataset). Uso (em code/): python make_tabel_overall.py"""
from __future__ import annotations

import contextlib
import io
import json
import math
import statistics as st

with contextlib.redirect_stdout(io.StringIO()):
    import analyze_20 as A

D, M, S, R5, LAT, AGG = A.D, A.M, A.S, A.R5, A.LAT, None
PUB = A.C.RESULTS / "public"
a20 = json.loads((PUB / "analysis_20.json").read_text(encoding="utf-8"))
AGG = a20["agg"]
V2 = "PLS-Net v2002"
assert len(S) == 20

acc = {m: {d: {"media": st.mean(D[(d, m)]["accs"]), "sd": (st.stdev(D[(d, m)]["accs"]) if len(D[(d, m)]["accs"]) > 1 else 0.0), "n": len(D[(d, m)]["accs"])} for d in S} for m in M}
tempo = {m: {d: D[(d, m)]["min"] for d in S} for m in M}
resumo = {}
for m in M:
    resumo[m] = {
        "acc_media": st.mean(acc[m][d]["media"] for d in S),
        "acc_posto": st.mean(R5[d][m]["acc"] for d in S),
        "acc_n_melhor": sum(1 for d in S if R5[d][m]["acc"] == 1),
        "tempo_total_min": sum(tempo[m][d] for d in S),
        "tempo_geo_v2002": math.exp(st.mean(math.log(tempo[m][d] / tempo[V2][d]) for d in S)),
        "tempo_posto": st.mean(R5[d][m]["min"] for d in S),
        "tempo_n_mais_rapido": sum(1 for d in S if R5[d][m]["min"] == 1),
        "gpu_ms": LAT[m]["lat_gpu"], "cpu_ms": LAT[m]["lat_cpu"], "macs": LAT[m]["macs"], "params": LAT[m]["params"],
        "n_seed1": sum(1 for d in S if acc[m][d]["n"] < 2),
    }
out = {"datasets": [{"key": d, "nome": A.NM[d]} for d in S], "modelos": M, "acc": acc, "tempo": tempo, "resumo": resumo,
       "vencedor": {"acc": max(M, key=lambda m: resumo[m]["acc_media"]), "tempo": min(M, key=lambda m: resumo[m]["tempo_geo_v2002"]), "gpu": min(M, key=lambda m: resumo[m]["gpu_ms"]), "cpu": min(M, key=lambda m: resumo[m]["cpu_ms"])}}
(PUB / "tabel_overall.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
print(f"{'modelo':20s} {'acc %':>7s} {'posto':>6s} | {'tempo total min':>15s} {'x v2002':>8s} {'posto':>6s} {'#1':>3s} | {'GPU ms':>7s} {'CPU ms':>7s} {'MACs M':>7s} {'par':>8s}")
for m in sorted(M, key=lambda k: -resumo[k]["acc_media"]):
    r = resumo[m]
    print(f"{m:20s} {r['acc_media']:7.2f} {r['acc_posto']:6.2f} | {r['tempo_total_min']:15.1f} {r['tempo_geo_v2002']:8.2f} {r['tempo_posto']:6.2f} {r['tempo_n_mais_rapido']:3d} | {r['gpu_ms']:7.2f} {r['cpu_ms']:7.2f} {r['macs'] / 1e6:7.1f} {r['params']:8,d}")
print("vencedores:", out["vencedor"])
print("tersimpan results/public/tabel_overall.json")
