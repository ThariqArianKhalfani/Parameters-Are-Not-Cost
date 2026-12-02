# -*- coding: utf-8 -*-
"""Ranking descritivo de 5 SUMBUS em CADA UM dos 9 datasets (RTX 5060, R0, 50 epocas), a pedido do usuario (15 de novembro de 2026). Sumbus: (1) acuracia de teste, (2) tempo de treino, (3) memoria de pico de treino
(ambos medidos POR DATASET nos proprios run), (4) latencia GPU eager batch 1 e (5) latencia CPU 1 utas (medidas SO no formato CIFAR-10, 3 canais 32x32, sessao results/latency_xz_5060.json: usadas como
proxy nos outros 8 datasets, onde so a primeira conv e a cabeca mudam). Rank por sumbu entre os 10 modelos (v2030 fica fora: sem GTSRB), media dos 5 postos por dataset e media dos 9 datasets.
Descritivo: sem teste estatistico, sem alegacao de 'campeao'. Uso: python rank_5sumbu_datasets.py"""
from __future__ import annotations

import json
import statistics as st

import analyze_q1 as q
import common as C

rows = [r for r in q.load() if "5060" in r.get("gpu", "")]
PUB = C.RESULTS / "public"
DS = ("cifar10", "cifar100", "fmnist", "mnist", "kmnist", "svhn", "eurosat", "gtsrb", "bloodmnist")
NM = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "fmnist": "F-MNIST", "mnist": "MNIST", "kmnist": "KMNIST", "svhn": "SVHN", "eurosat": "EuroSAT", "gtsrb": "GTSRB", "bloodmnist": "BloodMNIST"}
C10, NOT10 = ("cifar10",), tuple(d for d in DS if d != "cifar10")
# fontes de ACURACIA (as mesmas de rank_datasets.py) e fontes de TEMPO/MEMORIA (um unico estagio por modelo, para nao misturar estados da maquina)
ACC = {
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
CUSTO = {
    "PLS-Net v2028": [("XW7", "pls2028_E50")], "PLS-Net v1": [("XW6", "pls1_E50")], "ResNet-tiny": [("XW6", "resnettiny_E50")],
    "RepNet": [("XT", "repnet_c117450_E50", C10), ("XW1", "repnet_E50", NOT10)], "ResNet-8": [("XT", "resnet8_c117450_E50", C10), ("XW1", "resnet8_E50", NOT10)],
    "MobileNetV3-small": [("XT", "mbv3small_c117450_E50", C10), ("XW1", "mbv3small_E50", NOT10)], "MobileNetV2": [("XT", "mbv2_c117450_E50", C10), ("XW3", "mbv2_E50", NOT10)],
    "ShuffleNetV2": [("XT", "shufflenetv2_c117450_E50", C10), ("XW3", "shufflenetv2_E50", NOT10)], "GhostNet": [("XT", "ghostnet_c117450_E50", C10), ("XW3", "ghostnet_E50", NOT10)],
    "ECN b5 32/7/8": [("XE2", "ecn_E50")],
}


def pegar_acc(specs, ds):
    out = {}
    for stage, tag, seeds, only in specs:
        if only is not None and ds not in only:
            continue
        for r in rows:
            if r["stage"] == stage and r["tag"] == tag and r["dataset"] == ds and (seeds is None or r["seed"] in seeds):
                out.setdefault(r["seed"], r["test_acc"])
    return list(out.values())


if any(r["stage"] == "XG1" for r in rows):          # README 30.122: v2002 e v2006 nos 9 datasets
    for v, nome in ((2002, "PLS-Net v2002"), (2006, "PLS-Net v2006")):
        ACC[nome] = [("XG1", f"pls{v}_E50", None, None)]
        CUSTO[nome] = [("XG1", f"pls{v}_E50")]
L = json.loads((PUB / "analysis_xz_pareto_5060.json").read_text(encoding="utf-8"))
LAT = {"PLS-Net v2002": L["cand"]["2002"], "PLS-Net v2006": L["cand"]["2006"], "PLS-Net v2028": L["cand"]["2028"], "PLS-Net v1": L["cand"]["1"], "ResNet-tiny": L["rivais"]["ResNet-tiny"], "RepNet": L["rivais"]["RepNet"], "ResNet-8": L["rivais"]["ResNet-8"],
       "MobileNetV3-small": L["rivais"]["MobileNetV3-small"], "MobileNetV2": L["rivais"]["MobileNetV2"], "ShuffleNetV2": L["rivais"]["ShuffleNetV2"], "GhostNet": L["rivais"]["GhostNet"], "ECN b5 32/7/8": L["rivais"]["ECN"]}
M = list(ACC)
dados = {d: {m: {"acc": st.mean(pegar_acc(ACC[m], d))} for m in M} for d in DS}
for d in DS:
    for m in M:
        sp = [s for s in CUSTO[m] if len(s) == 2 or d in s[2]]
        t = [r["train_time_s"] / 60 for s in sp for r in rows if r["stage"] == s[0] and r["tag"] == s[1] and r["dataset"] == d]
        mm = [r["peak_mem_train_mib"] for s in sp for r in rows if r["stage"] == s[0] and r["tag"] == s[1] and r["dataset"] == d]
        dados[d][m].update({"min": st.mean(t), "mem": st.mean(mm), "gpu": LAT[m]["lat_gpu"], "cpu": LAT[m]["lat_cpu"]})
AX = (("acc", True), ("min", False), ("mem", False), ("gpu", False), ("cpu", False))


def postos(vals, mb):
    o = sorted(vals, key=lambda k: -vals[k] if mb else vals[k])
    return {k: i + 1 for i, k in enumerate(o)}


R5 = {}
for d in DS:
    pos = {a: postos({m: dados[d][m][a] for m in M}, mb) for a, mb in AX}
    R5[d] = {m: {"postos": {a: pos[a][m] for a, _ in AX}, "r5": sum(pos[a][m] for a, _ in AX) / 5} for m in M}
media = {m: st.mean(R5[d][m]["r5"] for d in DS) for m in M}
n1 = {m: sum(1 for d in DS if min(R5[d], key=lambda k: R5[d][k]["r5"]) == m) for m in M}
print("RANKING DE 5 SUMBUS (acuracia, tempo, memoria, latencia GPU, latencia CPU) EM CADA DATASET; 1 = melhor; 50 epocas, R0, RTX 5060\n")
print(f"{'modelo':20s} " + " ".join(f"{NM[d]:>9s}" for d in DS) + "  | media 9 ds | #1")
for m in sorted(M, key=lambda k: media[k]):
    print(f"{m:20s} " + " ".join(f"{R5[d][m]['r5']:9.2f}" for d in DS) + f"  | {media[m]:10.2f} | {n1[m]:2d}")
print("\nPOSTO FINAL por dataset (1 = melhor media de 5 sumbus):")
for d in DS:
    o = sorted(M, key=lambda k: R5[d][k]["r5"])
    print(f"  {NM[d]:10s}: " + " > ".join(f"{m} {R5[d][m]['r5']:.1f}" for m in o[:4]))
print("\nPostos por sumbu na media dos 9 datasets (acc/tempo/memoria/GPU/CPU):")
for m in sorted(M, key=lambda k: media[k]):
    print(f"  {m:20s} " + " / ".join(f"{st.mean(R5[d][m]['postos'][a] for d in DS):.1f}" for a, _ in AX))

# ---- regra de lideranca (README 30.122): PLS-Net so 'lidera' se alguma variante PLS tem o MENOR posto medio, com margem >= 0,20 sobre o melhor nao-PLS, nas versoes de 5 sumbus E de 4 sumbus (sem memoria)
def media_eixos(axes, w=None):
    out = {}
    for m in M:
        ws = {a: 1.0 for a in axes}
        ws.update(w or {})
        out[m] = st.mean(sum(R5[d][m]["postos"][a] * ws[a] for a in axes) / sum(ws.values()) for d in DS)
    return out


V5 = media_eixos(["acc", "min", "mem", "gpu", "cpu"])
V4 = media_eixos(["acc", "min", "gpu", "cpu"])
V5w = media_eixos(["acc", "min", "mem", "gpu", "cpu"], {"acc": 3.0})
pls = [m for m in M if m.startswith("PLS")]
nao = [m for m in M if not m.startswith("PLS")]
print("\nREGRA DE LIDERANCA (30.122): menor posto medio entre TODOS; margem >= 0,20 sobre o melhor nao-PLS")
res_l = {}
for nome, V in (("5 sumbus", V5), ("4 sumbus (sem memoria)", V4), ("5 sumbus, acuracia 3x", V5w)):
    bp = min(pls, key=lambda m: V[m])
    bn = min(nao, key=lambda m: V[m])
    marg = V[bn] - V[bp]
    res_l[nome] = {"melhor_PLS": bp, "v_PLS": V[bp], "melhor_nao_PLS": bn, "v_nao_PLS": V[bn], "margem": marg}
    print(f"  {nome:26s} melhor PLS {bp} {V[bp]:.2f} | melhor nao-PLS {bn} {V[bn]:.2f} | margem {marg:+.2f} -> {'LIDERA com margem' if marg >= 0.20 else ('lidera sem margem (empate)' if marg > 0 else 'NAO lidera')}")
print("  top 5 (5 sumbus): " + " | ".join(f"{m} {V5[m]:.2f}" for m in sorted(M, key=lambda k: V5[k])[:5]))
if "PLS-Net v2002" in M:
    itens = [("(G1) v2002 posto medio 5 sumbus < ResNet-8", V5["PLS-Net v2002"] < V5["ResNet-8"], f"{V5['PLS-Net v2002']:.2f} contra {V5['ResNet-8']:.2f}"),
             ("(G2a) PLS 'lidera com margem' nos 5 sumbus", res_l["5 sumbus"]["margem"] >= 0.20, f"{res_l['5 sumbus']['margem']:+.2f}"),
             ("(G2b) PLS 'lidera com margem' nos 5 E nos 4 sumbus", res_l["5 sumbus"]["margem"] >= 0.20 and res_l["4 sumbus (sem memoria)"]["margem"] >= 0.20, f"{res_l['5 sumbus']['margem']:+.2f}; {res_l['4 sumbus (sem memoria)']['margem']:+.2f}"),
             ("(G3) alguma variante PLS com o menor posto medio (5 sumbus; sem margem)", res_l["5 sumbus"]["margem"] > 0, f"{res_l['5 sumbus']['melhor_PLS']} {res_l['5 sumbus']['margem']:+.2f}"),
             ("(G4) acuracia de v2002 (posto medio) pior que a de v1 por >= 1 posto", st.mean(R5[d]["PLS-Net v2002"]["postos"]["acc"] for d in DS) - st.mean(R5[d]["PLS-Net v1"]["postos"]["acc"] for d in DS) >= 1.0,
              f"{st.mean(R5[d]['PLS-Net v2002']['postos']['acc'] for d in DS):.2f} contra {st.mean(R5[d]['PLS-Net v1']['postos']['acc'] for d in DS):.2f}"),
             ("(G5) v2006 dentro de 0,3 do posto medio de v1 (5 sumbus)", abs(V5["PLS-Net v2006"] - V5["PLS-Net v1"]) <= 0.3, f"{V5['PLS-Net v2006']:.2f} contra {V5['PLS-Net v1']:.2f}")]
    print("\nPLACAR DAS PREVISOES (30.122):")
    for i, o, v in itens:
        print(f"  {'OK    ' if o else 'FALHOU'} {i}: {v}")
(PUB / "ranking_5sumbu_datasets_5060.json").write_text(json.dumps({"dados": dados, "r5": R5, "media": media, "n1": n1}, indent=1, ensure_ascii=False), encoding="utf-8")
print("\ntersimpan results/public/ranking_5sumbu_datasets_5060.json")
