# -*- coding: utf-8 -*-
"""REVISAO R2 (README 30.173, Emendas 2 e 3): analise de CONFIRMACAO. Os 20 datasets sao divididos, sem alterar os dados de analyze_20.py (importado; nada e re-decidido), em
  D9  = conjunto de DESENHO (CIFAR-10, CIFAR-100, Fashion-MNIST, MNIST, KMNIST, SVHN, EuroSAT, GTSRB, BloodMNIST: usados em todo o estudo, inclusive para escolher o desenho do PLS-Net e R0);
  C11 = conjunto de CONFIRMACAO (7 MedMNIST + Oxford-IIIT Pets, STL-10, Imagenette, Tiny-ImageNet: adicionados depois, fora de qualquer selecao de desenho).
Analise ULANG de dados ja vistos (Emenda 2): o valor esta na separacao relatada lado a lado, nao na cegueira. Unidade de analise = media por dataset (3 seeds; ECN com 1 seed em OCT, Path, Tissue e Tiny-ImageNet).
E1: v2028 - ECN (acuracia); E2: v2028 contra cada um dos 7 rivais nao-ECN, Holm sobre a familia de 8 testes de acuracia dentro do conjunto; E3: razao geometrica do tempo de treino de v2002, v2006 e v2028 contra ECN e
ResNet-8, e numero de datasets em que cada modelo e o mais rapido entre os 12. Wilcoxon bilateral; intervalo de 95 % por bootstrap com reamostragem de DATASETS (10.000; benih 20261209). 'Nao significativo' nao e 'equivalente'.
Tambem: sensibilidade de v2028 - ECN sem RetinaMNIST e Pets (20 datasets). Saida: results/public/analysis_confirm11.json. Uso (em code/): python analyze_confirm11.py"""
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

D, S = A.D, A.S
assert len(S) == 20
SETS = {"D9 (desenho)": list(A.OLD), "C11 (confirmacao)": list(A.NEWA + A.NEWB), "20 (todos)": list(S)}
assert len(SETS["D9 (desenho)"]) == 9 and len(SETS["C11 (confirmacao)"]) == 11
V2028, ECN, R8 = "PLS-Net v2028", "ECN b5 32/7/8", "ResNet-8"
RIV7 = ["ResNet-tiny", "RepNet", "ResNet-8", "MobileNetV3-small", "MobileNetV2", "ShuffleNetV2", "GhostNet"]
B, SEED = 10_000, 20261209


def boot_ci(x, f=np.mean):
    x = np.asarray(x, dtype=float)
    rs = np.random.RandomState(SEED)
    idx = rs.randint(0, len(x), size=(B, len(x)))
    m = f(x[idx], axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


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


def acc_diff(ds, a, b):
    d = [D[(x, a)]["acc"] - D[(x, b)]["acc"] for x in ds]
    lo, hi = boot_ci(d)
    return {"n": len(d), "media": st.mean(d), "ic95": [lo, hi], "p": wil(d), "a_frente": sum(1 for v in d if v > 0), "empate": sum(1 for v in d if v == 0), "atras": sum(1 for v in d if v < 0)}


def time_ratio(ds, a, b, eixo="min"):
    d = [math.log(D[(x, a)][eixo] / D[(x, b)][eixo]) for x in ds]
    lo, hi = boot_ci(d)
    return {"n": len(d), "razao_geom": math.exp(st.mean(d)), "ic95": [math.exp(lo), math.exp(hi)], "p": wil(d), "mais_rapido": sum(1 for v in d if v < 0)}


res = {}
for nome, ds in SETS.items():
    r = {"datasets": ds, "acc_media_por_modelo": {m: st.mean(D[(d, m)]["acc"] for d in ds) for m in A.M}}
    r["E1_v2028_menos_ECN"] = acc_diff(ds, V2028, ECN)
    e2 = {m: acc_diff(ds, V2028, m) for m in RIV7 + [ECN]}
    ph = holm([e2[m]["p"] for m in e2])
    for m, p in zip(e2, ph):
        e2[m]["p_holm"] = p
        e2[m]["holm_sig"] = p < 0.05
    r["E2_v2028_contra"] = e2
    r["E3_tempo"] = {f"{v} / {rv}": time_ratio(ds, v, rv) for v in ("PLS-Net v2002", "PLS-Net v2006", V2028) for rv in (ECN, R8)}
    rapido = {m: sum(1 for d in ds if min(A.M, key=lambda k: D[(d, k)]["min"]) == m) for m in A.M}
    r["E3_mais_rapido_por_modelo"] = rapido
    r["melhor_acc_por_modelo"] = {m: sum(1 for d in ds if max(A.M, key=lambda k: D[(d, k)]["acc"]) == m) for m in A.M}
    res[nome] = r
ds_sens = [d for d in S if d not in ("retinamnist", "pets")]
res["sensibilidade_sem_Retina_e_Pets"] = {"datasets": ds_sens, "v2028_menos_ECN": acc_diff(ds_sens, V2028, ECN)}
A_ = res["20 (todos)"]["E1_v2028_menos_ECN"]
print(f"verificacao com o manuscrito: v2028 - ECN em 20 datasets = {A_['media']:+.2f} (p {A_['p']:.2f}); sem Retina e Pets = {res['sensibilidade_sem_Retina_e_Pets']['v2028_menos_ECN']['media']:+.2f}")

for nome in SETS:
    r = res[nome]
    print(f"\n=== {nome} (n = {len(r['datasets'])}) ===")
    e = r["E1_v2028_menos_ECN"]
    print(f"E1 v2028 - ECN: {e['media']:+.2f} pontos, IC95 [{e['ic95'][0]:+.2f}, {e['ic95'][1]:+.2f}], Wilcoxon p {e['p']:.3f}; a frente {e['a_frente']}, empate {e['empate']}, atras {e['atras']}")
    print("E2 v2028 contra:")
    for m, v in r["E2_v2028_contra"].items():
        print(f"   {m:20s} {v['media']:+6.2f} IC95 [{v['ic95'][0]:+.2f}, {v['ic95'][1]:+.2f}] p {v['p']:.4f} Holm {v['p_holm']:.3f} {'*' if v['holm_sig'] else ' '} (a frente {v['a_frente']}/atras {v['atras']})")
    print("E3 tempo (razao geometrica, <1 = mais rapido):")
    for k, v in r["E3_tempo"].items():
        print(f"   {k:34s} {v['razao_geom']:.3f} IC95 [{v['ic95'][0]:.3f}, {v['ic95'][1]:.3f}] p {v['p']:.4f}")
    print("   mais rapido (n datasets):", {m: n for m, n in r["E3_mais_rapido_por_modelo"].items() if n})
    print("   maior acuracia media (n datasets):", {m: n for m, n in r["melhor_acc_por_modelo"].items() if n})
(A.C.RESULTS / "public").mkdir(parents=True, exist_ok=True)
(A.C.RESULTS / "public" / "analysis_confirm11.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
print("\ngravado results/public/analysis_confirm11.json")
