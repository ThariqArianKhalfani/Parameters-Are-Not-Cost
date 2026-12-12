# -*- coding: utf-8 -*-
"""Pontua as dugaan P1 a P3 de R4b pelas regras L1 a L4 de README 30.190 (nada e redigitado): le results/public/bench_ort.json (latencia oficial = 1a execucao limpa) e
acc_int8_r4b.json; escreve results/public/r4b_scoring.json. Uso (em code/): python score_r4b.py"""
import json
from pathlib import Path

PUB = Path(__file__).resolve().parent.parent / "results" / "public"
B = json.loads((PUB / "bench_ort.json").read_text(encoding="utf-8"))["modelos"]
A = json.loads((PUB / "acc_int8_r4b.json").read_text(encoding="utf-8"))["modelos"]
ref = B["resnettiny"]["int8"]["1t"]["mediana_ms"]
p1_ratios = {t: B[t]["int8"]["1t"]["mediana_ms"] / ref for t in ("pls2002", "pls2006", "pls2028")}
perdas = {t: v["perda_int8"] for t, v in A.items()}
assert len(perdas) == 11 and all("erro" not in v for v in A.values())
p3_ratio = B["ecn"]["fp32"]["1t"]["mediana_ms"] / B["resnettiny"]["fp32"]["1t"]["mediana_ms"]
res = {
    "P1": {"texto": "PLS-Net nao e mais rapido que ResNet-tiny na inferencia int8 (1 thread): razao >= 0,9 para v2002, v2006 e v2028", "razoes": p1_ratios, "cumprida": all(r >= 0.9 for r in p1_ratios.values())},
    "P2": {"texto": "perda de acuracia int8 <= 1,0 ponto para os 11 modelos", "perdas": perdas, "maior_perda": max(perdas.values()), "cumprida": all(p <= 1.0 for p in perdas.values())},
    "P3": {"texto": "mediana fp32 1 thread do ECN >= 2x a do ResNet-tiny", "razao": p3_ratio, "cumprida": p3_ratio >= 2.0},
    "nota": "P1 e P3 nao sao limpas: latencias intermediarias do passo que falhou foram vistas antes da v3 (README 30.191); P2 limpa para 10 de 11 (ECN medido depois de ver os outros 10).",
}
res["met"] = sum(1 for k in ("P1", "P2", "P3") if res[k]["cumprida"])
res["total"] = 3
(PUB / "r4b_scoring.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
print({k: res[k]["cumprida"] for k in ("P1", "P2", "P3")}, f"{res['met']} de {res['total']}", {k: round(v, 2) for k, v in p1_ratios.items()}, round(p3_ratio, 2), round(max(perdas.values()), 2))
