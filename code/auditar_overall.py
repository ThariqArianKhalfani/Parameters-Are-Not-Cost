# -*- coding: utf-8 -*-
"""AUDITORIA das tabelas overall e do dek (README 30.145): recalcula DIRETO dos run brutos (results/runs_*.jsonl, sem q.load nem analyze_20) e confere contra tabel_overall.json.
(A) para cada (dataset, modelo): todos os grupos (estagio, tag) de 50 epocas no RTX 5060, n, sementes, acuracia media; compara com o valor usado nas tabelas; (B) deriva de tempo entre estagios para o MESMO modelo e dataset (limite do erro por misturar sessoes);
(C) Welch com scipy independente de q.welch (contagens unggul/seri/kalah); (D) latencia: sessao usada (xz_pareto) contra a sessao completa de 16 de novembro (latency_full_5060.json); (E) tetos de parametros por dataset (afirmacao '<= 117.450').
Uso (em code/): python auditar_overall.py"""
from __future__ import annotations

import collections
import glob
import json
import math
import os
import re
import statistics as st
from pathlib import Path

from scipy import stats as sps

ROOT = Path(__file__).resolve().parent.parent
J = json.loads((ROOT / "results/public/tabel_overall.json").read_text(encoding="utf-8"))
rows = []
for f in sorted(glob.glob(str(ROOT / "results/runs_*.jsonl"))):
    for l in open(f, encoding="utf-8"):
        if l.strip():
            rows.append(json.loads(l))
rows = [r for r in rows if "5060" in r.get("gpu", "") and r.get("epochs") == 50]
RX = {"PLS-Net v2028": r"pls2028_E50", "PLS-Net v2002": r"pls2002_E50", "PLS-Net v2006": r"pls2006_E50", "PLS-Net v1": r"pls1_E50", "ResNet-tiny": r"resnettiny(_c117450)?_E50", "RepNet": r"repnet(_c117450)?_E50", "ResNet-8": r"resnet8(_c117450)?_E50",
      "MobileNetV3-small": r"mbv3small(_c117450)?_E50", "MobileNetV2": r"mbv2(_c117450)?_E50", "ShuffleNetV2": r"shufflenetv2(_c117450)?_E50", "GhostNet": r"ghostnet(_c117450)?_E50", "ECN b5 32/7/8": r"ecn(_b5_32_78_c117450)?_E50"}
DSK = [d["key"] for d in J["datasets"]]
G = collections.defaultdict(list)           # (dataset, modelo) -> {(estagio, tag): [runs]}
for r in rows:
    for m, rx in RX.items():
        if re.fullmatch(rx, r["tag"]):
            G[(r["dataset"], m, r["stage"], r["tag"])].append(r)
print("=== (A) conferencia de acuracia contra os run brutos ===")
mism = 0
n_pool = 0
multi = []
for d in DSK:
    for m in RX:
        grupos = {k[2:]: v for k, v in G.items() if k[0] == d and k[1] == m}
        usado = J["acc"][m][d]["media"]
        casa = [k for k, v in grupos.items() if abs(st.mean(x["test_acc"] for x in v) - usado) < 1e-6]
        comb = [x["test_acc"] for v in grupos.values() for x in v]
        # tambem aceita uniao de grupos (p.ex. XT seed 0 + XE2 sementes 1 e 2 para ECN) e deduplicacao por semente
        porsem = {}
        for v in grupos.values():
            for x in v:
                porsem.setdefault(x["seed"], x["test_acc"])
        uni = st.mean(porsem.values()) if porsem else float("nan")
        pool = None
        if m in ("PLS-Net v1", "ResNet-tiny"):          # regra documentada (README 30.100, rank_5sumbu_datasets.py): sementes 0 a 2 de XN2/XT (CIFAR-10) ou XW5 (demais) + as 7 sementes novas de XW6 = 10 sementes
            ini = [(k, v) for k, v in grupos.items() if (k[0] in ("XN2", "XT") and d == "cifar10") or (k[0] == "XW5" and d != "cifar10")]
            w6 = [(k, v) for k, v in grupos.items() if k[0] == "XW6"]
            xs = [x["test_acc"] for _, v in ini for x in v if x["seed"] in (0, 1, 2)] + [x["test_acc"] for _, v in w6 for x in v]
            pool = st.mean(xs) if len(xs) == 10 else None
        pool_ok = pool is not None and abs(pool - usado) < 1e-6
        n_pool += int(pool_ok)
        ok = bool(casa) or abs(uni - usado) < 1e-6 or pool_ok
        if not ok:
            mism += 1
            print(f"  DIVERGE {d:12s} {m:18s} usado {usado:.3f} | grupos: " + "; ".join(f"{k[0]}/{k[1]} n={len(v)} {st.mean(x['test_acc'] for x in v):.3f}" for k, v in grupos.items()))
        if len(grupos) > 1:
            multi.append((d, m, {k: (len(v), round(st.mean(x["test_acc"] for x in v), 2)) for k, v in grupos.items()}, round(usado, 2)))
        if J["acc"][m][d]["n"] != len(porsem) and not casa:
            print(f"  n DIFERENTE {d} {m}: usado {J['acc'][m][d]['n']} vs brutos {len(porsem)}")
print(f"celulas (dataset x modelo): {len(DSK) * len(RX)}; divergentes sem explicacao: {mism}; com mais de um grupo de 50 epocas: {len(multi)}; verificadas pela regra de 10 sementes (v1 e ResNet-tiny): {n_pool}")

print("\n=== (B) deriva de tempo entre estagios (mesmo modelo, mesmo dataset, 50 epocas) ===")
der = []
for d in DSK:
    for m in RX:
        grupos = {k[2:]: v for k, v in G.items() if k[0] == d and k[1] == m}
        ks = list(grupos)
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                a = st.mean(x["train_time_s"] for x in grupos[ks[i]])
                b = st.mean(x["train_time_s"] for x in grupos[ks[j]])
                if min(a, b) > 20:                    # ignora run de poucos segundos (derivacao dominada por sobrecarga)
                    der.append((m, d, ks[i][0], ks[j][0], b / a))
by = collections.defaultdict(list)
for m, d, s1, s2, r in der:
    by[(m, s1, s2)].append(r)
for k, v in sorted(by.items()):
    print(f"  {k[0]:18s} {k[1]:5s} -> {k[2]:5s} n={len(v):2d} razao de tempo media {st.mean(v):.3f} (min {min(v):.3f}, max {max(v):.3f})")
if der:
    lg = [abs(math.log(r)) for *_, r in der]
    print(f"  deriva absoluta mediana entre estagios: {100 * (math.exp(st.median(lg)) - 1):.1f} %; maxima: {100 * (math.exp(max(lg)) - 1):.1f} %")

print("\n=== (C) Welch independente (scipy): v2028 contra os 7 nao-ECN e contra ECN ===")
accs = {}
for d in DSK:
    for m in RX:
        porsem = {}
        for k, v in G.items():
            if k[0] == d and k[1] == m:
                for x in v:
                    porsem.setdefault(x["seed"], x["test_acc"])
        accs[(d, m)] = list(porsem.values())


def welch(a, b):
    ma, mb, va, vb, na, nb = st.mean(a), st.mean(b), st.variance(a), st.variance(b), len(a), len(b)
    se = math.sqrt(va / na + vb / nb)
    df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    t = sps.t.ppf(0.975, df)
    return ma - mb, ma - mb - t * se, ma - mb + t * se


V = "PLS-Net v2028"
cont = {}
for r in [m for m in RX if m != V and not m.startswith("PLS")]:
    c = [0, 0, 0, 0]
    for d in DSK:
        a, b = accs[(d, V)], accs[(d, r)]
        if len(a) < 2 or len(b) < 2:
            c[3] += 1
            continue
        _, lo, hi = welch(a, b)
        c[0 if lo > 0 else (1 if hi < 0 else 2)] += 1
    cont[r] = c
    ref = None
print("  (unggul, kalah, seri, n=1):", {k: tuple(v) for k, v in cont.items()})
print("  tabela do dek:", {k: (v["unggul"], v["kalah"], v["seri"], v["n1"]) for k, v in json.loads((ROOT / "results/public/deck10_data.json").read_text(encoding="utf-8"))["contagem"].items()})

print("\n=== (D) latencia: sessao usada nas tabelas (14/11) contra a sessao completa (16/11) ===")
usada = {m: (J["resumo"][m]["gpu_ms"], J["resumo"][m]["cpu_ms"]) for m in J["modelos"]}
full = json.loads((ROOT / "results/latency_full_5060.json").read_text(encoding="utf-8"))["entradas"]
MAPF = {"PLS-Net v1": "full_pls_1_n", "PLS-Net v2002": "full_pls_2002_n", "PLS-Net v2028": "full_pls_2028_n", "ResNet-8": "full_cifarresnet_8_n", "ResNet-tiny": "full_resnettiny_19_1x1x1", "RepNet": "full_repnet_20_n", "MobileNetV2": "full_mbv2_21_n",
        "MobileNetV3-small": "full_mbv3small_0.2_n", "ShuffleNetV2": "full_shufflenetv2_29_n", "GhostNet": "full_ghostnet_16_n", "ECN b5 32/7/8": "full_ecn_32_5x7x8"}
lat16 = {}
for m, tg in MAPF.items():
    e = next(v for v in full.values() if v["dataset"] == "cifar10" and v["tag"] == tg)
    lat16[m] = {"gpu": e["gpu"]["fp32|NCHW|eager"]["median_ms"], "cpu": e["cpu"]["threads1"]["median_ms"]}
og14 = sorted(lat16, key=lambda m: usada[m][0]); og16 = sorted(lat16, key=lambda m: lat16[m]["gpu"])
oc14 = sorted(lat16, key=lambda m: usada[m][1]); oc16 = sorted(lat16, key=lambda m: lat16[m]["cpu"])
print("  mesma ordem GPU:", og14 == og16, "| mesma ordem CPU:", oc14 == oc16, "| razao 16/11 sobre 14/11 GPU: %.2f-%.2f; CPU: %.2f-%.2f" % (min(lat16[m]["gpu"] / usada[m][0] for m in lat16), max(lat16[m]["gpu"] / usada[m][0] for m in lat16), min(lat16[m]["cpu"] / usada[m][1] for m in lat16), max(lat16[m]["cpu"] / usada[m][1] for m in lat16)))
print("  posto de v2002 em CPU (11 modelos comuns): 14/11 = %d; 16/11 = %d" % (oc14.index("PLS-Net v2002") + 1, oc16.index("PLS-Net v2002") + 1))

print("\n=== (D2) tempo de treino no MESMO estagio (XX1, XX3: 11 datasets novos) ===")
xx = []
for f in glob.glob(str(ROOT / "results/runs_XX[13]_w0.jsonl")):
    xx += [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
NEWD = ["retinamnist", "dermamnist", "organcmnist", "organsmnist", "octmnist", "pathmnist", "tissuemnist", "pets", "stl10", "imagenette", "tin32"]
tm = lambda d, tag: st.mean(r["train_time_s"] for r in xx if r["dataset"] == d and r["tag"] == tag) / 60  # noqa: E731
r2_8 = [tm(d, "pls2002_E50") / tm(d, "resnet8_E50") for d in NEWD]
r28_rep = [tm(d, "pls2028_E50") / tm(d, "repnet_E50") for d in NEWD]
r28_rt = [tm(d, "pls2028_E50") / tm(d, "resnettiny_E50") for d in NEWD]
geo = lambda xs: math.exp(st.mean(math.log(x) for x in xs))  # noqa: E731
print(f"  v2002/ResNet-8: geo {geo(r2_8):.3f}, mais rapido em {sum(1 for x in r2_8 if x < 1)} de 11; v2028/RepNet geo {geo(r28_rep):.3f}; v2028/ResNet-tiny geo {geo(r28_rt):.3f}")

print("\n=== (E) tetos de parametros por dataset (params_deploy dos run de 50 epocas) ===")
mx = collections.defaultdict(lambda: collections.defaultdict(int))
for r in rows:
    for m, rx in RX.items():
        if re.fullmatch(rx, r["tag"]) and r["dataset"] in DSK:
            mx[r["dataset"]][m] = max(mx[r["dataset"]][m], r["params_deploy"])
for d in DSK:
    mm = mx[d]
    top = max(mm, key=mm.get)
    print(f"  {d:12s} maximo {mm[top]:>8,d} ({top}); minimo {min(mm.values()):>8,d}; > 117.450: {[m for m, p in mm.items() if p > 117450]}")

caps = {d: max(mx[d].values()) for d in DSK}
aud = {"deriva_mediana_pct": (100 * (math.exp(st.median(lg)) - 1)) if der else None, "deriva_max_pct": (100 * (math.exp(max(lg)) - 1)) if der else None, "n_pares_deriva": len(der),
       "latencia_16nov": lat16, "mesma_ordem_gpu": og14 == og16, "mesma_ordem_cpu": oc14 == oc16, "posto_v2002_cpu_14nov": oc14.index("PLS-Net v2002") + 1, "posto_v2002_cpu_16nov": oc16.index("PLS-Net v2002") + 1,
       "mesma_sessao_v2002_resnet8_geo": geo(r2_8), "mesma_sessao_v2002_mais_rapido_de_11": sum(1 for x in r2_8 if x < 1), "mesma_sessao_v2028_repnet_geo": geo(r28_rep), "mesma_sessao_v2028_resnettiny_geo": geo(r28_rt),
       "tetos_parametros": caps, "divergentes_sem_explicacao": mism, "celulas_regra_10_sementes": n_pool,
       "welch_scipy_contagens": {k: v for k, v in cont.items()}}
(ROOT / "results/public/auditoria_overall.json").write_text(json.dumps(aud, indent=1, ensure_ascii=False), encoding="utf-8")
print("\ntersimpan results/public/auditoria_overall.json")
