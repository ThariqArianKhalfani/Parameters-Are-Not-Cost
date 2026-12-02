# -*- coding: utf-8 -*-
"""Analise GABUNGAN de 20 dataset (README 30.134; definicoes C1, C2, C3 e previsoes gravadas ANTES dos dados de XX3/XX4; escrita antes desses dados e sem alterar as regras).
20 dataset = 9 de XW (CIFAR-10, CIFAR-100, Fashion-MNIST, MNIST, KMNIST, SVHN, EuroSAT, GTSRB, BloodMNIST: fontes de rank_5sumbu_datasets.py) + 7 MedMNIST (XX1, XX2) + 4 de imagens naturais (XX3, XX4: Pets, STL-10, Imagenette, Tiny-ImageNet 32x32).
12 modelos: PLS-Net v1, v2002, v2006, v2028; ResNet-tiny, RepNet, ResNet-8, MobileNetV3-small, MobileNetV2, ShuffleNetV2, GhostNet; ECN. Latencias GPU eager e CPU 1 thread: sessao CIFAR-10 (rank_5sumbu_datasets.LAT).
(C1) 'PLS-Net lidera': variante PLS com o MENOR posto medio nos 20 dataset com margem >= 0,20 sobre o melhor nao-PLS nas versoes de 5 sumbus E de 4 sumbus (sem memoria), peso de acuracia 1x. (C2) v2028 nao 'kalah' (limite superior Welch 95 % < 0) contra os 7 nao-PLS nao-ECN em >= 90 % dos pares
(dataset x rival; >= 126 de 140). (C3) dominancia Pareto de 7 sumbus (acuracia media nos 20 dataset; razao geometrica de tempo e memoria contra o ResNet-8 por dataset; latencia GPU, CPU, MACs, parametros; tolerancia 0,20 ponto e 2 %, aturan 30.95): numero de modelos dominados por variante.
Saida: results/public/analysis_20.json. Uso: python analyze_20.py"""
from __future__ import annotations

import contextlib
import io
import json
import math
import statistics as st

with contextlib.redirect_stdout(io.StringIO()):
    import rank_5sumbu_datasets as R

q, C, rows = R.q, R.C, R.rows
PUB = C.RESULTS / "public"
OLD = list(R.DS)                                                    # 9 dataset (inclui cifar10)
NEWA = ["retinamnist", "dermamnist", "organcmnist", "organsmnist", "octmnist", "pathmnist", "tissuemnist"]
NEWB = ["pets", "stl10", "imagenette", "tin32"]
ALL = OLD + NEWA + NEWB
NM = {**R.NM, "retinamnist": "RetinaMNIST", "dermamnist": "DermaMNIST", "organcmnist": "OrganCMNIST", "organsmnist": "OrganSMNIST", "octmnist": "OCTMNIST", "pathmnist": "PathMNIST", "tissuemnist": "TissueMNIST",
      "pets": "Pets", "stl10": "STL-10", "imagenette": "Imagenette", "tin32": "Tiny-ImageNet"}
M = list(R.M)
TAG = {"pls1": "PLS-Net v1", "pls2002": "PLS-Net v2002", "pls2006": "PLS-Net v2006", "pls2028": "PLS-Net v2028", "resnettiny": "ResNet-tiny", "repnet": "RepNet", "resnet8": "ResNet-8", "mbv3small": "MobileNetV3-small",
       "mbv2": "MobileNetV2", "shufflenetv2": "ShuffleNetV2", "ghostnet": "GhostNet", "ecn": "ECN b5 32/7/8"}
assert set(TAG.values()) == set(M), set(TAG.values()) ^ set(M)
D = {}
for d in OLD:                                                       # fontes de 30.120/30.132
    for m in M:
        D[(d, m)] = {"accs": R.pegar_acc(R.ACC[m], d), "min": R.dados[d][m]["min"], "mem": R.dados[d][m]["mem"]}
for r in rows:
    if r["stage"] in ("XX1", "XX2", "XX3", "XX4") and r["dataset"] in NEWA + NEWB:
        D.setdefault((r["dataset"], TAG[r["tag"].rsplit("_E", 1)[0]]), {"runs": {}})["runs"][r["seed"]] = r
for k, v in D.items():
    if "runs" in v:
        rs = [v["runs"][s] for s in sorted(v["runs"])]
        v.update({"accs": [r["test_acc"] for r in rs], "min": st.mean(r["train_time_s"] for r in rs) / 60, "mem": st.mean(r["peak_mem_train_mib"] for r in rs)})
completos = [d for d in ALL if all((d, m) in D and D[(d, m)]["accs"] for m in M)]
print(f"datasets com todos os 12 modelos: {len(completos)} de 20 -> {'ANALISE OFICIAL' if len(completos) == 20 else 'PARCIAL (so informativo; C1 a C3 sem putusan)'}")
print("  ausentes:", [NM[d] for d in ALL if d not in completos])
S = completos
if not S:
    raise SystemExit("sem dados")
LAT = R.LAT
macs = {m: (LAT[m]["macs"]) for m in M}
par = {m: LAT[m]["params"] for m in M}
for (d, m), v in D.items():
    v["acc"] = st.mean(v["accs"]) if v.get("accs") else None


def postos(vals, mb):
    o = sorted(vals, key=lambda k: -vals[k] if mb else vals[k])
    return {k: i + 1 for i, k in enumerate(o)}


R5 = {}
for d in S:
    pa = postos({m: D[(d, m)]["acc"] for m in M}, True)
    pt, pm = postos({m: D[(d, m)]["min"] for m in M}, False), postos({m: D[(d, m)]["mem"] for m in M}, False)
    pg, pc = postos({m: LAT[m]["lat_gpu"] for m in M}, False), postos({m: LAT[m]["lat_cpu"] for m in M}, False)
    R5[d] = {m: {"acc": pa[m], "min": pt[m], "mem": pm[m], "gpu": pg[m], "cpu": pc[m]} for m in M}


def media(axes, w=None):
    w = w or {}
    return {m: st.mean(sum(R5[d][m][a] * w.get(a, 1) for a in axes) / sum(w.get(a, 1) for a in axes) for d in S) for m in M}


five, four, f3 = media(["acc", "min", "mem", "gpu", "cpu"]), media(["acc", "min", "gpu", "cpu"]), media(["acc", "min", "mem", "gpu", "cpu"], {"acc": 3})
n1 = {m: sum(1 for d in S if min(M, key=lambda k: sum(R5[d][k][a] for a in ("acc", "min", "mem", "gpu", "cpu"))) == m) for m in M}
print(f"\nRANKING DE 5 SUMBUS ({len(S)} dataset)\n  {'modelo':20s} {'5 sumbus':>8s} {'4 sumbus':>8s} {'acc 3x':>7s} {'#1':>3s} | postos medios acc/tempo/mem/GPU/CPU")
for m in sorted(M, key=lambda k: five[k]):
    print(f"  {m:20s} {five[m]:8.2f} {four[m]:8.2f} {f3[m]:7.2f} {n1[m]:3d} | " + "/".join(f"{st.mean(R5[d][m][a] for d in S):.1f}" for a in ("acc", "min", "mem", "gpu", "cpu")))
pl = [m for m in M if m.startswith("PLS")]
nao = [m for m in M if not m.startswith("PLS")]
lid = {}
print("\n(C1) REGRA 'LIDERA' (margem >= 0,20 sobre o melhor nao-PLS, nas duas versoes)")
for nome, V in (("5 sumbus", five), ("4 sumbus (sem memoria)", four)):
    bp, bn = min(pl, key=lambda m: V[m]), min(nao, key=lambda m: V[m])
    lid[nome] = {"melhor_PLS": bp, "v_PLS": V[bp], "melhor_nao_PLS": bn, "v_nao_PLS": V[bn], "margem": V[bn] - V[bp]}
    print(f"  {nome:24s} melhor PLS {bp} {V[bp]:.2f} | melhor nao-PLS {bn} {V[bn]:.2f} | margem {V[bn] - V[bp]:+.2f} -> {'LIDERA com margem' if V[bn] - V[bp] >= 0.2 else 'NAO'}")
c1 = all(v["margem"] >= 0.2 for v in lid.values()) and lid["5 sumbus"]["melhor_PLS"] == lid["4 sumbus (sem memoria)"]["melhor_PLS"]
print(f"  => C1 {'TERPENUHI (variante unica: ' + lid['5 sumbus']['melhor_PLS'] + ')' if c1 else 'NAO terpenuhi'}")

riv7 = [m for m in M if not m.startswith("PLS") and m != "ECN b5 32/7/8"]
tot = nk = 0
det = {}
for d in S:
    for m in riv7:
        a, b = D[(d, "PLS-Net v2028")]["accs"], D[(d, m)]["accs"]
        if len(a) < 2 or len(b) < 2:
            continue
        hi = q.welch(a, b)[2]
        tot += 1
        nk += int(hi < 0)
        det.setdefault(m, [0, 0])[0] += 1
        det[m][1] += int(hi < 0)
frac = 1 - nk / tot if tot else float("nan")
print(f"\n(C2) v2028 NAO 'kalah' contra os 7 nao-PLS nao-ECN: {tot - nk} de {tot} pares ({100 * frac:.1f} %) -> {'TERPENUHI' if tot == 140 and (tot - nk) >= 126 else ('parcial' if tot < 140 else 'NAO terpenuhi')}")
print("   'kalah' por rival:", {m: v[1] for m, v in det.items()})
c2 = tot == 140 and (tot - nk) >= 126

# (C3) dominancia
agg = {}
for m in M:
    agg[m] = {"acc": st.mean(D[(d, m)]["acc"] for d in S), "min": math.exp(st.mean(math.log(D[(d, m)]["min"] / D[(d, "ResNet-8")]["min"]) for d in S)), "mem": math.exp(st.mean(math.log(D[(d, m)]["mem"] / D[(d, "ResNet-8")]["mem"]) for d in S)),
              "gpu": LAT[m]["lat_gpu"], "cpu": LAT[m]["lat_cpu"], "macs": macs[m], "params": par[m]}


def domina(x, r, ta=0.20, tc=0.02):
    mel = False
    for a in ("acc", "min", "mem", "gpu", "cpu", "macs", "params"):
        if a == "acc":
            if x[a] < r[a] - ta:
                return False
            mel = mel or x[a] >= r[a] + ta
        else:
            if x[a] > r[a] * (1 + tc):
                return False
            mel = mel or x[a] <= r[a] * (1 - tc)
    return mel


dom = {v: [m for m in M if m != v and domina(agg[v], agg[m])] for v in pl}
print("\n(C3) DOMINANCIA PARETO 7 SUMBUS (acuracia media; razao geometrica de tempo e memoria vs ResNet-8; latencias; MACs; parametros; tolerancia 0,20 / 2 %)")
for v in pl:
    print(f"  {v:15s} acc {agg[v]['acc']:.2f} tempo {agg[v]['min']:.2f}x mem {agg[v]['mem']:.2f}x GPU {agg[v]['gpu']:.2f} CPU {agg[v]['cpu']:.2f} MACs {agg[v]['macs'] / 1e6:.1f} par {agg[v]['params']:,} | domina {len(dom[v])}: {dom[v]}")
print(f"  ECN/ResNet-8 (referencia): acc {agg['ECN b5 32/7/8']['acc']:.2f} / {agg['ResNet-8']['acc']:.2f}")
mx = max(len(v) for v in dom.values())
accm = sorted(M, key=lambda m: -agg[m]["acc"])
print(f"\nacuracia media nos {len(S)} dataset: " + " > ".join(f"{m} {agg[m]['acc']:.2f}" for m in accm[:5]))
itens = []
if len(S) == 20:
    itens += [("(C1) PLS-Net lidera o ranking de 5 sumbus (margem >= 0,20 nas versoes de 5 E 4 sumbus; variante unica)", c1, str({k: round(v["margem"], 2) for k, v in lid.items()})),
              ("(C2) v2028 nao 'kalah' em >= 90 % dos pares contra os 7 nao-PLS nao-ECN", c2, f"{tot - nk} de {tot}"),
              ("(C3a) alguma variante PLS domina >= 5 dos 11 outros modelos", mx >= 5, f"max {mx}"), ("(C3b) alguma variante PLS domina todos os 11", mx >= 11, f"max {mx}"),
              ("(P1) ECN tem a maior acuracia media nos 20 dataset", accm[0] == "ECN b5 32/7/8", accm[0]), ("(P2) PLS-Net v2028 e o segundo em acuracia media", accm[1] == "PLS-Net v2028", accm[1])]
    print("\nPLACAR DAS PREVISOES (30.134; analise oficial):")
    for i, o, v in itens:
        print(f"  {'OK    ' if o else 'FALHOU'} {i}: {v}")
(PUB / "analysis_20.json").write_text(json.dumps({"n_dataset": len(S), "ranking": {"5": five, "4": four, "acc3x": f3}, "n1": n1, "lidera": lid, "c1": c1, "c2": {"nao_kalah": tot - nk, "pares": tot, "ok": c2}, "dominancia": dom, "agg": agg,
                                                 "itens": [{"item": i, "ok": bool(o), "valor": v} for i, o, v in itens]}, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
print("\ntersimpan results/public/analysis_20.json")
