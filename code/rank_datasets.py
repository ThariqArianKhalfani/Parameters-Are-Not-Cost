# -*- coding: utf-8 -*-
"""Ranking descritivo em TODOS os 9 datasets (RTX 5060, R0, 50 epocas; CIFAR-10, CIFAR-100, Fashion-MNIST, MNIST, KMNIST, SVHN, EuroSAT, GTSRB, BloodMNIST), a pedido do usuario (15 de novembro de 2026).
Acuracia de teste media por (modelo, dataset) de todas as run de 50 epocas disponiveis (fontes por modelo abaixo; seeds repetidas entre estagios usam a fonte oficial de analyze_xw6.py / analyze_xe2.py).
Ranking por dataset (1 = melhor), posto medio nos 9 datasets, numero de 1o e de top-3. Depois, ranking geral de 5 sumbus: acuracia (posto medio nos 9 datasets) + tempo de treino, latencia GPU eager, latencia CPU e memoria
(do CIFAR-10, results/public/ranking_atual_5060.json; esses quatro dependem da arquitetura, nao do dataset). Descritivo: sem teste estatistico, sem alegacao de 'campeao'. v2030 fica fora (sem GTSRB). Uso: python rank_datasets.py"""
from __future__ import annotations

import json
import statistics as st

import analyze_q1 as q
import common as C

rows = [r for r in q.load() if "5060" in r.get("gpu", "")]
PUB = C.RESULTS / "public"
DS = ("cifar10", "cifar100", "fmnist", "mnist", "kmnist", "svhn", "eurosat", "gtsrb", "bloodmnist")
NM = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "fmnist": "F-MNIST", "mnist": "MNIST", "kmnist": "KMNIST", "svhn": "SVHN", "eurosat": "EuroSAT", "gtsrb": "GTSRB", "bloodmnist": "BloodMNIST"}


def get(specs, ds):
    """specs: lista de (estagio, tag, conjunto de seeds ou None, datasets ou None); um valor por seed (a primeira fonte vence)."""
    out = {}
    for stage, tag, seeds, only in specs:
        if only is not None and ds not in only:
            continue
        for r in rows:
            if r["stage"] == stage and r["tag"] == tag and r["dataset"] == ds and (seeds is None or r["seed"] in seeds):
                out.setdefault(r["seed"], r["test_acc"])
    return list(out.values())


C10 = ("cifar10",)
NOT10 = tuple(d for d in DS if d != "cifar10")
MODELOS = {
    "PLS-Net v2028": [("XW7", "pls2028_E50", None, None)],
    "PLS-Net v1": [("XN2", "pls1_E50", {0, 1, 2}, C10), ("XW5", "pls1_E50", {0, 1, 2}, NOT10), ("XW6", "pls1_E50", None, None)],
    "ResNet-tiny": [("XT", "resnettiny_c117450_E50", {0, 1, 2}, C10), ("XW5", "resnettiny_E50", {0, 1, 2}, NOT10), ("XW6", "resnettiny_E50", None, None)],
    "RepNet": [("XT", "repnet_c117450_E50", None, C10), ("XW1", "repnet_E50", None, NOT10)],
    "ResNet-8": [("XT", "resnet8_c117450_E50", None, C10), ("XW1", "resnet8_E50", None, NOT10)],
    "MobileNetV3-small": [("XT", "mbv3small_c117450_E50", None, C10), ("XW1", "mbv3small_E50", None, NOT10)],
    "MobileNetV2": [("XT", "mbv2_c117450_E50", None, C10), ("XW3", "mbv2_E50", None, NOT10)],
    "ShuffleNetV2": [("XT", "shufflenetv2_c117450_E50", None, C10), ("XW3", "shufflenetv2_E50", None, NOT10)],
    "GhostNet": [("XT", "ghostnet_c117450_E50", None, C10), ("XW3", "ghostnet_E50", None, NOT10)],
    "ECN b5 32/7/8": [("XT", "ecn_b5_32_78_c117450_E50", {0}, C10), ("XW1E", "ecn_E50", None, NOT10), ("XE2", "ecn_E50", None, None)],
}
acc, nn = {}, {}
for m, sp in MODELOS.items():
    acc[m], nn[m] = {}, {}
    for d in DS:
        v = get(sp, d)
        if v:
            acc[m][d], nn[m][d] = st.mean(v), len(v)
rk = {d: {} for d in DS}
for d in DS:
    ordem = sorted(MODELOS, key=lambda m: -acc[m][d])
    for i, m in enumerate(ordem):
        rk[d][m] = i + 1
res = {}
for m in MODELOS:
    p = [rk[d][m] for d in DS]
    res[m] = {"posto_medio": st.mean(p), "n1": sum(1 for x in p if x == 1), "top3": sum(1 for x in p if x <= 3), "acc_media": st.mean(acc[m][d] for d in DS)}
print("ACURACIA DE TESTE (%), 50 epocas, R0, RTX 5060 (n = numero de seeds entre parenteses se < 3)\n")
print(f"{'modelo':20s} " + " ".join(f"{NM[d]:>9s}" for d in DS) + "  | media  posto  #1 top3")
for m in sorted(MODELOS, key=lambda m: res[m]["posto_medio"]):
    cel = " ".join(f"{acc[m][d]:9.2f}" for d in DS)
    print(f"{m:20s} {cel}  | {res[m]['acc_media']:5.2f} {res[m]['posto_medio']:5.2f} {res[m]['n1']:3d} {res[m]['top3']:3d}")
print("\nPOSTOS POR DATASET (1 = melhor)")
print(f"{'modelo':20s} " + " ".join(f"{NM[d]:>9s}" for d in DS))
for m in sorted(MODELOS, key=lambda m: res[m]["posto_medio"]):
    print(f"{m:20s} " + " ".join(f"{rk[d][m]:9d}" for d in DS))
print("\nn de seeds (CIFAR-10 / demais): " + "; ".join(f"{m}: {nn[m]['cifar10']}/{min(nn[m][d] for d in DS if d != 'cifar10')}-{max(nn[m][d] for d in DS if d != 'cifar10')}" for m in MODELOS))
# ranking geral de 5 sumbus
R0 = json.loads((PUB / "ranking_atual_5060.json").read_text(encoding="utf-8"))["r0"]
MAPA = {"PLS-Net v2028": "PLS-Net v2028", "PLS-Net v1": "PLS-Net v1", "ResNet-tiny": "ResNet-tiny", "RepNet": "RepNet", "ResNet-8": "ResNet-8", "MobileNetV3-small": "MobileNetV3-small",
        "MobileNetV2": "MobileNetV2", "ShuffleNetV2": "ShuffleNetV2", "GhostNet": "GhostNet", "ECN b5 32/7/8": "ECN b5 32/7/8"}


def postos(vals):
    o = sorted(vals, key=lambda k: vals[k])
    return {k: i + 1 for i, k in enumerate(o)}


custo = {a: postos({m: R0[MAPA[m]][a] for m in MODELOS}) for a in ("min", "gpu", "cpu", "mem")}
geral = {}
for m in MODELOS:
    geral[m] = {"acc": res[m]["posto_medio"], **{a: custo[a][m] for a in custo}}
    geral[m]["r5"] = (geral[m]["acc"] + sum(custo[a][m] for a in custo)) / 5
print("\nRANKING GERAL (5 sumbus; acuracia = posto medio nos 9 datasets; tempo, latencia GPU, latencia CPU e memoria = postos do CIFAR-10 entre estes 10 modelos)")
for m in sorted(MODELOS, key=lambda m: geral[m]["r5"]):
    g = geral[m]
    print(f"  {m:20s} r5 {g['r5']:.2f} | acuracia(9 ds) {g['acc']:.2f} | tempo {g['min']} | GPU {g['gpu']} | CPU {g['cpu']} | memoria {g['mem']}")
# sensibilidade: peso 3x na acuracia
print("\nPeso 3x na acuracia:  " + " | ".join(f"{m} {(3 * geral[m]['acc'] + sum(custo[a][m] for a in custo)) / 7:.2f}" for m in sorted(MODELOS, key=lambda m: (3 * geral[m]['acc'] + sum(custo[a][m] for a in custo)))[:5]))
(PUB / "ranking_datasets_5060.json").write_text(json.dumps({"acc": acc, "n": nn, "postos": rk, "resumo": res, "geral": geral}, indent=1, ensure_ascii=False), encoding="utf-8")
print("\ntersimpan results/public/ranking_datasets_5060.json")
