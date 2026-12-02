# -*- coding: utf-8 -*-
"""Busca de parametros ADICIONAIS onde o PLS-Net ganha (README 30.145; PEDIDO do usuario depois de o PLS-Net nao ganhar em inferencia). ATENCAO: escolha POS-HOC, nao registrada antes dos dados; cada candidato e calculado dos run brutos/JSON e
reportado com o resultado, ganhe o PLS-Net ou nao (candidatos que nao funcionam tambem sao impressos). Candidatos: (1) frente de Pareto acuracia x tempo de treino (20 datasets); (2) memoria de pico de treino na MESMA sessao (XX1/XX3, 11 datasets);
(3) energia de treino (analysis_energy.json); (4) tempo ate acuracia-alvo (analysis_apt.json); (5) estabilidade entre sementes (DP medio); (6) acuracia nos datasets mais dificeis (definidos pela media de TODOS os modelos); (7) acuracia balanceada nos 7 MedMNIST;
(8) resposta a receita final (CIFAR-10). Saida: results/public/vitorias_extra.json. Uso (em code/): python analisis_vitoria_extra.py"""
from __future__ import annotations

import contextlib
import glob
import io
import json
import math
import statistics as st

with contextlib.redirect_stdout(io.StringIO()):
    import analyze_20 as A

D, M, S, R5 = A.D, A.M, A.S, A.R5
PUB = A.C.RESULTS / "public"
ROOT = A.C.RESULTS
T = json.loads((PUB / "tabel_overall.json").read_text(encoding="utf-8"))
RS = T["resumo"]
V, V2, V1, V6 = "PLS-Net v2028", "PLS-Net v2002", "PLS-Net v1", "PLS-Net v2006"
ECN = "ECN b5 32/7/8"
out = {}
nm = lambda m: "ECN" if m == ECN else m  # noqa: E731

# (1) frente de Pareto acuracia x tempo (total de minutos nos 20 datasets), com e sem tolerancia 0,20 ponto / 2 % (regra de dominancia de 30.95, aqui em 2 sumbus)
pts = {m: (RS[m]["acc_media"], RS[m]["tempo_total_min"]) for m in M}


def dom(x, r, ta=0.0, tc=0.0):
    """x domina r em (acuracia, tempo): nao pior alem da tolerancia nos dois eixos e melhor alem da tolerancia em pelo menos um (regra 30.95 em 2 sumbus)."""
    a1, t1 = pts[x]
    a2, t2 = pts[r]
    if a1 < a2 - ta or t1 > t2 * (1 + tc):
        return False
    return a1 > a2 + ta or t1 < t2 * (1 - tc)


frente0 = [m for m in M if not any(dom(o, m) for o in M if o != m)]
frente_t = [m for m in M if not any(dom(o, m, 0.20, 0.02) for o in M if o != m)]
pts_geo = {m: (RS[m]["acc_media"], RS[m]["tempo_geo_v2002"]) for m in M}
_pts_total = dict(pts)
pts.update(pts_geo)
frente_geo = [m for m in M if not any(dom(o, m, 0.20, 0.02) for o in M if o != m)]
pts.update(_pts_total)
print("    robustez: frente com tempo = razao geometrica (em vez do total) e tolerancia:", frente_geo)
dominados_por_pls = {m: [o for o in M if o.startswith("PLS") and dom(o, m, 0.20, 0.02)] for m in M if not m.startswith("PLS")}
print("(1) frente de Pareto acuracia x tempo total, sem tolerancia :", frente0)
print("    com tolerancia (0,20 ponto; 2 %)                         :", frente_t)
print("    quem domina cada rival nao-PLS (com tolerancia)            :")
for k, v in dominados_por_pls.items():
    print("       ", nm(k), "<-", v)
out["pareto"] = {"sem_tolerancia": frente0, "com_tolerancia": frente_t, "com_tolerancia_tempo_geometrico": frente_geo, "dominados_por": dominados_por_pls, "pontos": {m: list(p) for m, p in pts.items()}}

# (2) memoria de pico de treino na MESMA sessao (XX1 e XX3: os 11 modelos nao-ECN rodaram na mesma cadeia)
rows = []
for f in glob.glob(str(ROOT / "runs_XX[13]_w0.jsonl")):
    rows += [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
NEW = ["retinamnist", "dermamnist", "organcmnist", "organsmnist", "octmnist", "pathmnist", "tissuemnist", "pets", "stl10", "imagenette", "tin32"]
TAG = {"PLS-Net v1": "pls1_E50", "PLS-Net v2002": "pls2002_E50", "PLS-Net v2006": "pls2006_E50", "PLS-Net v2028": "pls2028_E50", "ResNet-tiny": "resnettiny_E50", "RepNet": "repnet_E50", "ResNet-8": "resnet8_E50",
       "MobileNetV3-small": "mbv3small_E50", "MobileNetV2": "mbv2_E50", "ShuffleNetV2": "shufflenetv2_E50", "GhostNet": "ghostnet_E50"}
mem = {m: {d: st.mean(r["peak_mem_train_mib"] for r in rows if r["dataset"] == d and r["tag"] == t) for d in NEW} for m, t in TAG.items()}
ms = list(TAG)
posto = {m: st.mean(sorted(ms, key=lambda k: mem[k][d]).index(m) + 1 for d in NEW) for m in ms}
geo = {m: math.exp(st.mean(math.log(mem[m][d] / mem["ResNet-8"][d]) for d in NEW)) for m in ms}
print("\n(2) memoria de pico de treino, 11 datasets novos, mesma sessao (11 modelos sem ECN): posto medio | razao geometrica contra ResNet-8")
for m in sorted(ms, key=lambda k: posto[k]):
    print(f"    {m:18s} posto {posto[m]:5.2f} | {geo[m]:5.2f}x | primeiro em {sum(1 for d in NEW if min(ms, key=lambda k: mem[k][d]) == m)} de 11")
primeiro = {m: sum(1 for d in NEW if min(ms, key=lambda k: mem[k][d]) == m) for m in ms}
out["memoria_mesma_sessao"] = {"posto": posto, "razao_resnet8": geo, "primeiro": primeiro, "n_datasets": len(NEW)}

# (3) energia
try:
    E = json.loads((PUB / "analysis_energy.json").read_text(encoding="utf-8"))
    print("\n(3) energia: chaves", list(E.keys())[:8])
    out["energia_chaves"] = list(E.keys())
except Exception as e:
    print("(3) energia indisponivel:", e)

# (4) tempo ate acuracia-alvo
try:
    P = json.loads((PUB / "analysis_apt.json").read_text(encoding="utf-8"))
    print("(4) apt: chaves", list(P.keys())[:8])
except Exception as e:
    print("(4) apt indisponivel:", e)

# (5) estabilidade entre sementes: DP medio (so celulas com n >= 3)
sdm = {m: st.mean(st.stdev(D[(d, m)]["accs"][:3]) for d in S if len(D[(d, m)]["accs"]) >= 3) for m in M}   # so as 3 primeiras sementes (ResNet-tiny e v1 tem 10 em 9 datasets: o DP amostral de n = 3 subestima ~9 % contra n = 10)
print("\n(5) DP medio da acuracia entre sementes (celulas com n >= 3), menor = mais estavel")
for m in sorted(M, key=lambda k: sdm[k]):
    print(f"    {nm(m):18s} {sdm[m]:.3f}")
out["dp_medio"] = sdm

# (6) datasets mais dificeis: definidos pela media de TODOS os modelos (nao pelo desempenho do PLS-Net)
dur = {d: st.mean(T["acc"][m][d]["media"] for m in M) for d in S}
dificeis = sorted(S, key=lambda d: dur[d])[:6]
acd = {m: st.mean(T["acc"][m][d]["media"] for d in dificeis) for m in M}
print("\n(6) 6 datasets mais dificeis (menor acuracia media entre os 12 modelos):", [A.NM[d] for d in dificeis])
for m in sorted(M, key=lambda k: -acd[k]):
    print(f"    {nm(m):18s} {acd[m]:.2f}")
out["dificeis"] = {"datasets": dificeis, "acc": acd}

# (7) acuracia balanceada nos 7 MedMNIST
X = json.loads((PUB / "analysis_xx.json").read_text(encoding="utf-8"))["acc"]
med7 = ["retinamnist", "dermamnist", "organcmnist", "organsmnist", "octmnist", "pathmnist", "tissuemnist"]
MODX = {"pls1": V1, "pls2002": V2, "pls2006": V6, "pls2028": V, "resnettiny": "ResNet-tiny", "repnet": "RepNet", "resnet8": "ResNet-8", "mbv3small": "MobileNetV3-small", "mbv2": "MobileNetV2", "shufflenetv2": "ShuffleNetV2", "ghostnet": "GhostNet", "ecn": ECN}
bal = {}
for k, v in X.items():
    d, mname = k.split("|")
    if d in med7 and "bal" in v:
        bal.setdefault(mname, {})[d] = v["bal"]
balm = {m: st.mean(bal[m][d] for d in med7) for m in bal if len(bal[m]) == 7}
print("\n(7) acuracia balanceada media nos 7 MedMNIST")
for m in sorted(balm, key=lambda k: -balm[k]):
    print(f"    {nm(m):18s} {balm[m]:.2f}")
out["balanceada"] = balm

# (8) resposta a receita final (CIFAR-10, 200 epocas): R0 contra receita
allr = []
for f in glob.glob(str(ROOT / "runs_*.jsonl")):
    allr += [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
c10 = [r for r in allr if "5060" in r.get("gpu", "") and r["dataset"] == "cifar10" and r.get("epochs") == 200]


def mm(stage_tag):
    xs = [r["test_acc"] for r in c10 if (r["stage"], r["tag"]) in stage_tag]
    return st.mean(xs) if xs else float("nan"), len(xs)


rec = {
    "PLS-Net v1": (mm({("XZ3", "pls1_E200")}), mm({("XK", "pls1_KD150_cutmix_50k")})),
    "PLS-Net v2028": (mm({("XZ2", "pls2028_E200")}), mm({("XY1", "pls2028_KD150_cutmix_50k")})),
    "ResNet-tiny": (mm({("XZ3", "resnettiny_c117450_E200")}), mm({("XK", "resnettiny_KD150_cutmix_50k")})),
    "ECN": (mm({("XT", "ecn_b5_32_78_c117450_E200"), ("XY4", "ecn_b5_32_78_c117450_E200")}), mm({("XV7", "ecn_b5_32_78_KD150_cutmix_50k")})),
}
print("\n(8) resposta a receita final, CIFAR-10 200 epocas (R0 -> receita; ganho)")
for m, ((a, na), (b, nb)) in rec.items():
    print(f"    {m:14s} {a:.2f} (n={na}) -> {b:.2f} (n={nb})  ganho {b - a:+.2f}")
out["receita"] = {m: {"r0": a, "receita": b, "ganho": b - a, "n0": na, "nr": nb} for m, ((a, na), (b, nb)) in rec.items()}
(PUB / "vitorias_extra.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
print("\ntersimpan results/public/vitorias_extra.json")
