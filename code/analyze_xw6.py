# -*- coding: utf-8 -*-
"""Analise do XW6 (README 30.97; regra, numero de seeds e previsoes S1 a S6 gravados ANTES dos dados): PLS-Net v1 contra ResNet-tiny em 9 datasets, 50 epocas, R0, RTX 5060, n = 10 por celula (seeds 0 a 2 de XW5 [CIFAR-10: XT e XN2/XN5] + seeds 3 a 9 de XW6).
Acuracia: seeds 0 a 9. Razao de tempo: so run do MESMO estado da maquina (8 datasets: XW5 e XW6; CIFAR-10: so XW6). Regra K1/K2 de 30.46 sem alteracao (analyze_xw.k1_class). Analise OFICIAL somente com os 126 run de XW6 concluidos (indica 'INCOMPLETO' caso contrario).
Saida: results/public/analysis_xw6.json. Uso: python analyze_xw6.py"""
from __future__ import annotations

import json

import analyze_q1 as q
import analyze_xw as xw
import common as C

NM = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "fmnist": "Fashion-MNIST", "mnist": "MNIST", "kmnist": "KMNIST", "svhn": "SVHN", "eurosat": "EuroSAT", "gtsrb": "GTSRB", "bloodmnist": "BloodMNIST"}
rows = [r for r in q.load() if "5060" in r.get("gpu", "")]


def pick(stage_tags, ds, seeds=None):
    out = []
    for stage, tag in stage_tags:
        out += [r for r in rows if r["stage"] == stage and r["tag"] == tag and r["dataset"] == ds and (seeds is None or r["seed"] in seeds)]
    return {r["seed"]: r for r in out}                       # um run por seed


def grp(acc_runs, tempo_runs):
    A = [r for _, r in sorted(acc_runs.items())]
    T = [r for _, r in sorted(tempo_runs.items())]
    return {"n": len(A), "accs": [r["test_acc"] for r in A], "mins": [r["train_time_s"] / 60 for r in T], "seeds": sorted(acc_runs), "n_tempo": len(T)}


old = json.loads((C.RESULTS / "public" / "analysis_xw.json").read_text(encoding="utf-8"))
res, n_total = {}, 0
for ds in NM:
    if ds == "cifar10":
        p_old = pick([("XN2", "pls1_E50"), ("XN5", "pls1_E50")], ds, {0, 1, 2})
        r_old = pick([("XT", "resnettiny_c117450_E50")], ds, {0, 1, 2})
        p_new, r_new = pick([("XW6", "pls1_E50")], ds), pick([("XW6", "resnettiny_E50")], ds)
        P = grp({**p_old, **p_new}, p_new)
        Rr = grp({**r_old, **r_new}, r_new)
    else:
        p_old, r_old = pick([("XW5", "pls1_E50")], ds, {0, 1, 2}), pick([("XW5", "resnettiny_E50")], ds, {0, 1, 2})
        p_new, r_new = pick([("XW6", "pls1_E50")], ds), pick([("XW6", "resnettiny_E50")], ds)
        P = grp({**p_old, **p_new}, {**p_old, **p_new})
        Rr = grp({**r_old, **r_new}, {**r_old, **r_new})
    n_total += len(p_new) + len(r_new)
    k = xw.k1_class(P, Rr) if P["n"] >= 3 and Rr["n"] >= 3 and P["n_tempo"] >= 3 and Rr["n_tempo"] >= 3 else None
    k3 = (old["k1"].get(ds, {}).get("PLS-Net v1") if ds != "cifar10" else None)
    res[ds] = {"n_pls": P["n"], "n_rt": Rr["n"], "acc_pls": sum(P["accs"]) / max(1, P["n"]), "acc_rt": sum(Rr["accs"]) / max(1, Rr["n"]), "k1": k, "k1_n3": (k3["classe"] if k3 else None)}
completo = n_total == 126
print(f"run de XW6 encontrados: {n_total} de 126 -> {'COMPLETO (analise oficial)' if completo else 'INCOMPLETO (so informativo)'}\n")
print(f"{'dataset':14s} {'n':>3s} {'PLS v1':>7s} {'RT':>7s} | {'dif':>6s} {'IC 95%':>16s} {'tempo/RT':>9s} {'classe (n=10)':>13s} | n=3")
cl = {}
for ds, r in res.items():
    k = r["k1"]
    if k:
        cl[ds] = k["classe"]
        print(f"{NM[ds]:14s} {r['n_pls']:3d} {r['acc_pls']:7.2f} {r['acc_rt']:7.2f} | {k['d']:+6.2f} [{k['lo']:+5.2f}, {k['hi']:+5.2f}] {k['rho']:9.2f} {k['classe']:>13s} | {r['k1_n3'] or '(CIFAR-10: ver XN5)'}")
    else:
        print(f"{NM[ds]:14s} {r['n_pls']:3d} {r['acc_pls']:7.2f} {r['acc_rt']:7.2f} | (sem classe: n insuficiente)")
nD = sum(1 for c in cl.values() if c in ("D", "D+"))
nDp = sum(1 for c in cl.values() if c == "D+")
veredito = "didukung" if nD >= 7 else ("sebagian" if nD >= 5 else "tidak didukung")
nmin = min((r["n_pls"] for r in res.values()), default=0)
print(f"\nK2 (n minimo por celula = {nmin}{'; OFICIAL' if completo else '; NAO OFICIAL: XW6 incompleto'}): D ou D+ em {nD} de {len(cl)} datasets ({nDp} D+) -> {veredito}  [XW1, n=3: 5 de 9, 'sebagian']")
piores = [ds for ds, r in res.items() if r["k1"] and r["k1"]["hi"] < 0]
itens = []
if completo:
    itens += [("(S1a) K2 >= 7 de 9", nD >= 7, f"{nD} de 9"), ("(S1b) K2 >= 8 de 9", nD >= 8, f"{nD} de 9"), ("(S1c) todos os 9", nD == 9, f"{nD} de 9"),
              ("(S2) D+ em >= 5 de 9", nDp >= 5, f"{nDp} de 9"), ("(S3) nenhum dataset com PLS significativamente pior", not piores, str(piores or "nenhum"))]
    for ds, nome, a, b in (("cifar100", "CIFAR-100", "D ou D+", "D+"), ("eurosat", "EuroSAT", "D ou D+", "D+"), ("gtsrb", "GTSRB", "D ou D+", "D+"), ("bloodmnist", "BloodMNIST", "D ou D+", "D+")):
        c = cl.get(ds)
        itens.append((f"(S4/S5) {nome}: D ou D+", c in ("D", "D+"), str(c)))
        itens.append((f"(S4/S5) {nome}: D+", c == "D+", str(c)))
    rhos = [r["k1"]["rho"] for r in res.values() if r["k1"]]
    itens.append(("(S6) razao de tempo v1/ResNet-tiny entre 0,55 e 0,70 em todos os 9", all(0.55 <= x <= 0.70 for x in rhos), f"{min(rhos):.2f} a {max(rhos):.2f}"))
    print("\nPLACAR DAS PREVISOES (30.97):")
    for i, o, v in itens:
        print(f"  {'OK    ' if o else 'FALHOU'} {i}: {v}")
(C.RESULTS / "public" / "analysis_xw6.json").write_text(json.dumps({"completo": completo, "n_xw6": n_total, "datasets": res, "K2_n10": {"nD": nD, "nDplus": nDp, "veredito": veredito}, "itens": [{"item": i, "ok": bool(o), "valor": v} for i, o, v in itens]}, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
print("\ntersimpan results/public/analysis_xw6.json")
