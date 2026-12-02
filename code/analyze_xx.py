# -*- coding: utf-8 -*-
"""Analise XX (README 30.133; regras e previsoes N1 a N9 gravadas ANTES dos dados): sete datasets MedMNIST NAO saturados (RetinaMNIST, DermaMNIST, OrganCMNIST, OrganSMNIST, OCTMNIST, PathMNIST, TissueMNIST), 50 epocas, R0, RTX 5060.
XX1 = 11 modelos x seeds 0 a 2; XX2 = ECN (seeds 0 a 2 nos 4 pequenos; seed 0 nos 3 grandes). Acuracia de teste (primaria) e acuracia balanceada (secundaria; media do recall por classe, das previsoes gravadas).
Classe de cada diferenca (Welch 95 %): 'unggul' (limite inferior > 0), 'kalah' (limite superior < 0), senao 'seri'; n = 1 (ECN nos grandes) so indicativo. Ranking de 5 sumbus como em 30.122 (acuracia, tempo, memoria: dos proprios run do estagio XX, mesma sessao;
latencia GPU e CPU: sessao CIFAR-10 de results/public/analysis_xz_pareto_5060.json) e regra 'lidera' de 30.122 (margem >= 0,20 nos 5 E nos 4 sumbus). Saida: results/public/analysis_xx.json. Uso: python analyze_xx.py"""
from __future__ import annotations

import json
import statistics as st

import numpy as np

import analyze_q1 as q
import common as C

PUB = C.RESULTS / "public"
DS = ("retinamnist", "dermamnist", "organcmnist", "organsmnist", "octmnist", "pathmnist", "tissuemnist")
NM = {"retinamnist": "RetinaMNIST", "dermamnist": "DermaMNIST", "organcmnist": "OrganCMNIST", "organsmnist": "OrganSMNIST", "octmnist": "OCTMNIST", "pathmnist": "PathMNIST", "tissuemnist": "TissueMNIST"}
SMALL = ("retinamnist", "dermamnist", "organcmnist", "organsmnist")
MOD = {"pls1": "PLS-Net v1", "pls2002": "PLS-Net v2002", "pls2006": "PLS-Net v2006", "pls2028": "PLS-Net v2028", "resnettiny": "ResNet-tiny", "repnet": "RepNet", "resnet8": "ResNet-8",
       "mbv3small": "MobileNetV3-small", "mbv2": "MobileNetV2", "shufflenetv2": "ShuffleNetV2", "ghostnet": "GhostNet", "ecn": "ECN"}
PLS = ("PLS-Net v1", "PLS-Net v2002", "PLS-Net v2006", "PLS-Net v2028")
rows = [r for r in q.load() if "5060" in r.get("gpu", "") and r["stage"] in ("XX1", "XX2")]
P = json.loads((PUB / "analysis_xz_pareto_5060.json").read_text(encoding="utf-8"))
LAT = {"PLS-Net v1": P["cand"]["1"], "PLS-Net v2002": P["cand"]["2002"], "PLS-Net v2006": P["cand"]["2006"], "PLS-Net v2028": P["cand"]["2028"], "ResNet-tiny": P["rivais"]["ResNet-tiny"], "RepNet": P["rivais"]["RepNet"],
       "ResNet-8": P["rivais"]["ResNet-8"], "MobileNetV3-small": P["rivais"]["MobileNetV3-small"], "MobileNetV2": P["rivais"]["MobileNetV2"], "ShuffleNetV2": P["rivais"]["ShuffleNetV2"], "GhostNet": P["rivais"]["GhostNet"], "ECN": P["rivais"]["ECN"]}


def bal_acc(r):
    f = C.RESULTS / "preds" / (r["run_id"].replace("|", "_").replace("/", "x") + ".npy")
    if not f.exists():
        return None
    pred, y = np.load(f), C.test_labels(r["dataset"])
    if len(pred) != len(y):
        return None
    return float(np.mean([(pred[y == c] == c).mean() for c in np.unique(y)])) * 100


cel = {}
for r in rows:
    tag = r["tag"].rsplit("_E", 1)[0]
    cel.setdefault((r["dataset"], MOD[tag]), []).append(r)
A = {}
for (d, m), rs in cel.items():
    by = {r["seed"]: r for r in rs}
    rr = [by[k] for k in sorted(by)]
    ba = [b for b in (bal_acc(r) for r in rr) if b is not None]
    A[(d, m)] = {"n": len(rr), "accs": [r["test_acc"] for r in rr], "acc": st.mean(r["test_acc"] for r in rr), "sd": st.stdev([r["test_acc"] for r in rr]) if len(rr) > 1 else 0.0,
                 "bal": st.mean(ba) if ba else None, "min": st.mean(r["train_time_s"] for r in rr) / 60, "mem": st.mean(r["peak_mem_train_mib"] for r in rr), "val": st.mean(r["val_acc"] for r in rr)}
nrun = len(rows)
print(f"run de XX encontrados: {nrun} de 246 (XX1 231 + XX2 15)\n")
if not A:
    print("(sem dados)")
M = [m for m in MOD.values()]
print("1) ACURACIA DE TESTE % (media ± DP; n) e ACURACIA BALANCEADA %\n")
print(f"{'modelo':18s} " + " ".join(f"{NM[d][:11]:>14s}" for d in DS))
for m in M:
    if not any((d, m) in A for d in DS):
        continue
    print(f"{m:18s} " + " ".join((f"{A[(d, m)]['acc']:6.2f}±{A[(d, m)]['sd']:4.2f}({A[(d, m)]['n']})" if (d, m) in A else f"{'-':>14s}") for d in DS))
print("  balanceada:")
for m in M:
    if any((d, m) in A and A[(d, m)]["bal"] is not None for d in DS):
        print(f"{m:18s} " + " ".join((f"{A[(d, m)]['bal']:14.2f}" if (d, m) in A and A[(d, m)]["bal"] is not None else f"{'-':>14s}") for d in DS))
itens, out = [], {"acc": {f"{d}|{m}": {k: v for k, v in x.items() if k != "accs"} for (d, m), x in A.items()}}
comp = [d for d in DS if all((d, m) in A for m in M)]
print("\n2) NAO SATURACAO (N1, N2): melhor acuracia e dispersao entre os modelos")
nsat = nsp = 0
for d in DS:
    ms = [m for m in M if (d, m) in A]
    if len(ms) < 8:
        continue
    best = max(A[(d, m)]["acc"] for m in ms)
    spread = best - min(A[(d, m)]["acc"] for m in ms)
    nsat += best <= 95.0
    nsp += spread >= 3.0
    print(f"  {NM[d]:12s} melhor {best:6.2f} | pior {min(A[(d, m)]['acc'] for m in ms):6.2f} | dispersao {spread:5.2f} | melhor <= 95: {best <= 95.0} | dispersao >= 3: {spread >= 3.0}")
if len(comp) == len(DS):
    itens += [("(N1) melhor acuracia <= 95 % em >= 6 de 7 datasets", nsat >= 6, f"{nsat} de 7"), ("(N2) dispersao entre modelos >= 3 pontos em >= 5 de 7", nsp >= 5, f"{nsp} de 7")]


def cmp(a, b):
    if not a or not b or a["n"] < 2 or b["n"] < 2:
        return None
    d, lo, hi = q.welch(a["accs"], b["accs"])[:3]
    return {"d": d, "lo": lo, "hi": hi, "classe": "unggul" if lo > 0 else ("kalah" if hi < 0 else "seri")}


print("\n3) DIFERENCAS DE ACURACIA (PLS-Net - rival; * unggul, # kalah, . seri; ? n = 1 indicativo)")
cont = {}
for pls in PLS:
    for riv in ("ECN", "ResNet-8", "RepNet", "ResNet-tiny"):
        cs = []
        for d in DS:
            a, b = A.get((d, pls)), A.get((d, riv))
            if not a or not b:
                cs.append("   -   ")
                continue
            c = cmp(a, b)
            cs.append((f"{c['d']:+5.2f}{'*#.'[0 if c['classe'] == 'unggul' else (1 if c['classe'] == 'kalah' else 2)]}" if c else f"{a['acc'] - b['acc']:+5.2f}?"))
            if c:
                cont.setdefault((pls, riv), [0, 0, 0])[0 if c["classe"] == "unggul" else (1 if c["classe"] == "kalah" else 2)] += 1
        k = cont.get((pls, riv), [0, 0, 0])
        print(f"  {pls:14s} - {riv:12s} " + " ".join(f"{x:>7s}" for x in cs) + f"   unggul {k[0]} | kalah {k[1]} | seri {k[2]}")
out["contagens"] = {f"{a} - {b}": v for (a, b), v in cont.items()}

# 4) ranking 5 sumbus dentro dos datasets completos
print("\n4) RANKING DE 5 SUMBUS (acuracia, tempo, memoria, latencia GPU, latencia CPU; 1 = melhor) por dataset")


def postos(vals, mb):
    o = sorted(vals, key=lambda k: -vals[k] if mb else vals[k])
    return {k: i + 1 for i, k in enumerate(o)}


R5 = {}
for d in DS:
    ms = [m for m in M if (d, m) in A]
    if len(ms) < len(M):
        continue
    pa = postos({m: A[(d, m)]["acc"] for m in ms}, True)
    pt = postos({m: A[(d, m)]["min"] for m in ms}, False)
    pm = postos({m: A[(d, m)]["mem"] for m in ms}, False)
    pg = postos({m: LAT[m]["lat_gpu"] for m in ms}, False)
    pc = postos({m: LAT[m]["lat_cpu"] for m in ms}, False)
    R5[d] = {m: {"acc": pa[m], "min": pt[m], "mem": pm[m], "gpu": pg[m], "cpu": pc[m]} for m in ms}
if R5:
    def media(ax, w=None):
        w = w or {}
        return {m: st.mean(sum(R5[d][m][a] * w.get(a, 1) for a in ax) / sum(w.get(a, 1) for a in ax) for d in R5) for m in M}
    five, four = media(["acc", "min", "mem", "gpu", "cpu"]), media(["acc", "min", "gpu", "cpu"])
    f3 = media(["acc", "min", "mem", "gpu", "cpu"], {"acc": 3})
    for m in sorted(M, key=lambda k: five[k]):
        print(f"  {m:18s} 5 sumbus {five[m]:5.2f} | 4 sumbus {four[m]:5.2f} | acuracia 3x {f3[m]:5.2f} | " + "/".join(f"{st.mean(R5[d][m][a] for d in R5):.1f}" for a in ("acc", "min", "mem", "gpu", "cpu")) + f" (acc/tempo/mem/GPU/CPU) [{len(R5)} datasets completos]")
    pl = [m for m in M if m.startswith("PLS")]
    nao = [m for m in M if not m.startswith("PLS")]
    lid = {}
    for nome, V in (("5 sumbus", five), ("4 sumbus (sem memoria)", four)):
        bp, bn = min(pl, key=lambda m: V[m]), min(nao, key=lambda m: V[m])
        lid[nome] = (bp, V[bp], bn, V[bn], V[bn] - V[bp])
        print(f"  REGRA 'lidera' {nome:24s}: melhor PLS {bp} {V[bp]:.2f} | melhor nao-PLS {bn} {V[bn]:.2f} | margem {V[bn] - V[bp]:+.2f} -> {'LIDERA com margem' if V[bn] - V[bp] >= 0.2 else 'NAO'}")
    out["ranking"] = {"5": five, "4": four, "acc3x": f3}
    if len(R5) == len(DS):
        tmin = {d: min(M, key=lambda m: A[(d, m)]["min"]) for d in DS}
        itens += [("(N8) alguma variante PLS lidera com margem >= 0,20 nos 5 E nos 4 sumbus", all(v[4] >= 0.2 for v in lid.values()), str({k: round(v[4], 2) for k, v in lid.items()})),
                  ("(N9) melhor PLS tem peringkat medio 5 sumbus < ResNet-8 (sem margem)", lid["5 sumbus"][1] < five["ResNet-8"], f"{lid['5 sumbus'][1]:.2f} contra {five['ResNet-8']:.2f}"),
                  ("(N7) PLS-Net v2002 e o de menor tempo de latih em >= 5 de 7 datasets", sum(1 for d in DS if tmin[d] == "PLS-Net v2002") >= 5, f"{sum(1 for d in DS if tmin[d] == 'PLS-Net v2002')} de 7")]
if len(comp) == len(DS):
    top3 = {pls: sum(1 for d in DS if sorted([m for m in M], key=lambda m: -A[(d, m)]["acc"]).index(pls) < 3) for pls in PLS}
    ecn1 = sum(1 for d in DS if max(M, key=lambda m: A[(d, m)]["acc"]) == "ECN")
    itens += [("(N3) ECN tem a maior acuracia media em >= 5 de 7 datasets", ecn1 >= 5, f"{ecn1} de 7"), ("(N4) PLS-Net v2028 entre os 3 de maior acuracia em >= 5 de 7", top3["PLS-Net v2028"] >= 5, f"{top3['PLS-Net v2028']} de 7")]
    c8 = cont.get(("PLS-Net v2028", "ResNet-8"), [0, 0, 0])
    cr = cont.get(("PLS-Net v2028", "RepNet"), [0, 0, 0])
    ct = cont.get(("PLS-Net v2028", "ResNet-tiny"), [0, 0, 0])
    ce = cont.get(("PLS-Net v2028", "ECN"), [0, 0, 0])
    itens += [("(N5a) v2028 'unggul' sobre ResNet-8 em >= 3 de 7", c8[0] >= 3, str(c8)), ("(N5b) v2028 'unggul' sobre RepNet em >= 2 de 7", cr[0] >= 2, str(cr)), ("(N5c) v2028 'unggul' sobre ResNet-tiny em >= 2 de 7", ct[0] >= 2, str(ct)),
              ("(N6a) v2028 'unggul' sobre ECN em >= 1 dataset (so onde n >= 2)", ce[0] >= 1, str(ce)), ("(N6b) v2028 'kalah' para o ECN em >= 3 (so onde n >= 2)", ce[1] >= 3, str(ce))]
print("\nPLACAR DAS PREVISOES (30.133; so itens com dados completos):")
for i, o, v in itens:
    print(f"  {'OK    ' if o else 'FALHOU'} {i}: {v}")
(PUB / "analysis_xx.json").write_text(json.dumps({**out, "itens": [{"item": i, "ok": bool(o), "valor": v} for i, o, v in itens]}, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
print("\ntersimpan results/public/analysis_xx.json")
