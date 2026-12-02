# -*- coding: utf-8 -*-
"""Analise XE2 + XW7 (README 30.101; regra, variantes e previsoes E1 a E5 gravadas ANTES dos dados): PLS-Net v2028 e v2030 contra ECN b5 32/7/8 em 9 datasets, 50 epocas, R0, RTX 5060.
ECN: seed 0 de XW1E (CIFAR-10: XT) + seeds 1 e 2 de XE2 (n = 3; tempo so das seeds 1 e 2). PLS: XW7 seeds 0 a 2 (n = 3). Selecao Welch 95 % da diferenca de acuracia (PLS - ECN); razao de tempo ECN/PLS (Welch no log).
Classe: unggul (limite inferior > 0), seri (intervalo contem zero), kalah (limite superior < 0); 'nao pior' se limite inferior >= -0,5. Claim permitido so se UMA variante e 'unggul' em >= 3 de 9 datasets.
Saida: results/public/analysis_xe2.json. Uso: python analyze_xe2.py"""
from __future__ import annotations

import json
import math
import statistics as st

import analyze_q1 as q
import common as C

NM = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "fmnist": "Fashion-MNIST", "mnist": "MNIST", "kmnist": "KMNIST", "svhn": "SVHN", "eurosat": "EuroSAT", "gtsrb": "GTSRB", "bloodmnist": "BloodMNIST"}
rows = [r for r in q.load() if "5060" in r.get("gpu", "")]


def pick(stage, tag, ds, seeds):
    return {r["seed"]: r for r in rows if r["stage"] == stage and r["tag"] == tag and r["dataset"] == ds and r["seed"] in seeds}


out, cont = {}, {}
for ds in NM:
    e0 = pick("XT", "ecn_b5_32_78_c117450_E50", ds, {0}) if ds == "cifar10" else pick("XW1E", "ecn_E50", ds, {0})
    e12 = pick("XE2", "ecn_E50", ds, {1, 2})
    ecn_acc = [r["test_acc"] for _, r in sorted({**e0, **e12}.items())]
    ecn_min = [r["train_time_s"] / 60 for _, r in sorted(e12.items())]
    out[ds] = {"n_ecn": len(ecn_acc), "ecn_acc": st.mean(ecn_acc) if ecn_acc else None, "arms": {}}
    for v in (2028, 2030):
        P = pick("XW7", f"pls{v}_E50", ds, {0, 1, 2})
        if not P:
            continue
        pa = [r["test_acc"] for _, r in sorted(P.items())]
        pm = [r["train_time_s"] / 60 for _, r in sorted(P.items())]
        rec = {"n": len(pa), "acc": st.mean(pa)}
        if len(pa) >= 2 and len(ecn_acc) >= 2:
            d, lo, hi = q.welch(pa, ecn_acc)[:3]
            rec.update({"d": d, "lo": lo, "hi": hi, "classe": "unggul" if lo > 0 else ("kalah" if hi < 0 else "seri"), "nao_pior": lo >= -0.5})
            if len(ecn_min) >= 2 and len(pm) >= 2:
                w = q.welch([math.log(x) for x in ecn_min], [math.log(x) for x in pm])
                rec["razao_tempo"] = math.exp(w[0])
        out[ds]["arms"][str(v)] = rec
completo = all(out[ds]["n_ecn"] == 3 for ds in NM) and all(len(out[ds]["arms"].get(str(v), {}) and [1]) for ds in NM for v in (2028, 2030) if not (ds == "gtsrb" and v == 2030))
print(f"{'dataset':14s} {'ECN(n)':>9s} | " + " | ".join(f"v{v}: PLS    dif [IC95]            classe  tempoECN/PLS" for v in (2028, 2030)))
for ds, o in out.items():
    s = f"{NM[ds]:14s} {o['ecn_acc'] if o['ecn_acc'] is not None else float('nan'):6.2f}({o['n_ecn']}) | "
    for v in (2028, 2030):
        r = o["arms"].get(str(v))
        s += (f"{r['acc']:6.2f} {r['d']:+5.2f} [{r['lo']:+5.2f},{r['hi']:+5.2f}] {r['classe']:>6s} {r.get('razao_tempo', float('nan')):5.1f}x | " if r and "d" in r else "  (sem dados)                                  | ")
    print(s)
resumo = {}
for v in (2028, 2030):
    cl = [o["arms"][str(v)]["classe"] for o in out.values() if str(v) in o["arms"] and "classe" in o["arms"][str(v)]]
    npior = [o["arms"][str(v)]["nao_pior"] for o in out.values() if str(v) in o["arms"] and "classe" in o["arms"][str(v)]]
    resumo[v] = {"unggul": cl.count("unggul"), "seri": cl.count("seri"), "kalah": cl.count("kalah"), "nao_pior": sum(npior), "n": len(cl)}
    print(f"\nv{v}: unggul {resumo[v]['unggul']} | seri {resumo[v]['seri']} | kalah {resumo[v]['kalah']} | nao pior (lb >= -0,5) {resumo[v]['nao_pior']} de {resumo[v]['n']} datasets")
claim = any(r["unggul"] >= 3 for r in resumo.values())
print(f"\nCLAIM 'PLS-Net unggul atas ECN em varios datasets' (>= 3 de 9 para uma variante): {'PERMITIDO' if claim else 'NAO TERCAPAI'}  [{'COMPLETO' if completo else 'INCOMPLETO: so informativo'}]")
itens = []
if completo:
    mx = max(r["unggul"] for r in resumo.values())
    itens += [("(E1a) alguma variante unggul em >= 1 dataset", mx >= 1, str(mx)), ("(E1b) alguma variante unggul em >= 3 datasets", mx >= 3, str(mx)),
              ("(E2) alguma variante nao pior em >= 5 de 9", max(r["nao_pior"] for r in resumo.values()) >= 5, str(max(r["nao_pior"] for r in resumo.values())))]
    for ds in ("cifar10", "cifar100", "gtsrb", "svhn", "kmnist", "mnist", "fmnist"):
        arms = [out[ds]["arms"].get(str(v), {}).get("classe") for v in (2028, 2030)]
        itens.append((f"(E3/E4) {NM[ds]}: alguma variante unggul", "unggul" in arms, str(arms)))
    rts = [r["razao_tempo"] for o in out.values() for r in o["arms"].values() if "razao_tempo" in r]
    itens.append(("(E5) razao de tempo ECN/PLS >= 8x em todos", all(x >= 8 for x in rts), f"min {min(rts):.1f}x"))
    print("\nPLACAR DAS PREVISOES (30.101):")
    for i, o, v in itens:
        print(f"  {'OK    ' if o else 'FALHOU'} {i}: {v}")
(C.RESULTS / "public" / "analysis_xe2.json").write_text(json.dumps({"completo": completo, "datasets": out, "resumo": {str(k): v for k, v in resumo.items()}, "claim": claim, "itens": [{"item": i, "ok": bool(o), "valor": v} for i, o, v in itens]}, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
print("\ntersimpan results/public/analysis_xe2.json")
