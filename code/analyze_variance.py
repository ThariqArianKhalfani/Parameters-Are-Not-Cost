# -*- coding: utf-8 -*-
"""REVISAO R5, analise (README 30.173, Emenda 3; escrita SEM ver dados novos; previsoes V1 a V4 em 30.173). Entrada: tahap RV5 (CIFAR-10, 50 epocas, R0): 5 divisoes treino/validacao (split_seed 0 a 4; teste fixo) x 3 seeds x
5 modelos (PLS-Net v2028 e v2002, ResNet-tiny, RepNet, ECN). Modelo de efeitos aleatorios aninhado (seed dentro de divisao): sigma2_seed = QM dentro; sigma2_divisao = max(0, (QM entre - QM dentro) / 3); SD total de uma run = raiz da soma.
Contrastes pareados por divisao (media das 3 seeds por divisao; n = 5, t de Student com 4 gl): v2028 - ResNet-tiny, - RepNet, - ECN, - v2002; comparados com o intervalo 'so seed' (Welch com as 3 seeds da divisao 0), que e a
base dos intervalos do naskah. Tambem a razao de tempo de treino (media geometrica das 15 runs). Tempo so e comparavel entre runs do mesmo estado da maquina; RV5 corre seguido na mesma sessao.
Saida: results/public/analysis_variance.json. Uso (em code/): python analyze_variance.py"""
from __future__ import annotations

import json
import math
import statistics as st

import numpy as np
from scipy import stats as sps

import run_experiments as RE

PUB = RE.RESULTS / "public"
NOME = {"pls2028": "PLS-Net v2028", "pls2002": "PLS-Net v2002", "resnettiny": "ResNet-tiny", "repnet": "RepNet", "ecn": "ECN b5 32/7/8"}
runs = [r for r in RE.read_runs() if r.get("stage") == "RV5"]
Y, T = {}, {}
for r in runs:
    tag = r["tag"].split("_E50")[0]
    ss = int(r.get("split_seed", 0))
    Y.setdefault(tag, {}).setdefault(ss, {})[r["seed"]] = r["test_acc"]
    T.setdefault(tag, {}).setdefault(ss, {})[r["seed"]] = r["train_time_s"]
completos = {t: all(len(Y.get(t, {}).get(s, {})) == 3 for s in range(5)) for t in NOME}
print("completude por modelo:", completos)
res = {"completude": completos, "n_runs": len(runs), "oficial": all(completos.values())}


def nested(y):
    """y: dict split -> {seed: acc}. Retorna componentes de variancia."""
    a = np.array([[y[s][k] for k in sorted(y[s])] for s in sorted(y)])      # 5 x 3
    n_s, n_k = a.shape
    qm_dentro = float(np.mean(np.var(a, axis=1, ddof=1)))
    qm_entre = float(n_k * np.var(a.mean(axis=1), ddof=1))
    s2_seed = qm_dentro
    s2_div = max(0.0, (qm_entre - qm_dentro) / n_k)
    return {"media": float(a.mean()), "var_seed": s2_seed, "var_divisao": s2_div, "sd_seed": math.sqrt(s2_seed), "sd_total": math.sqrt(s2_seed + s2_div), "razao_sd_total_sobre_seed": math.sqrt(s2_seed + s2_div) / math.sqrt(s2_seed) if s2_seed > 0 else float("nan")}


comp = {NOME[t]: nested(Y[t]) for t in NOME if completos[t]}
res["componentes"] = comp
print("\ncomponentes de variancia (acuracia, pontos):")
for m, v in comp.items():
    print(f"   {m:16s} media {v['media']:.2f} | SD seed {v['sd_seed']:.3f} | SD divisao^ {math.sqrt(v['var_divisao']):.3f} | SD total {v['sd_total']:.3f} ({v['razao_sd_total_sobre_seed']:.2f}x o SD so-seed)")


def split_means(t):
    return np.array([np.mean([Y[t][s][k] for k in sorted(Y[t][s])]) for s in range(5)])


def welch0(a, b):
    a, b = list(a), list(b)
    se = math.sqrt(st.variance(a) / len(a) + st.variance(b) / len(b))
    df = (st.variance(a) / len(a) + st.variance(b) / len(b)) ** 2 / ((st.variance(a) / len(a)) ** 2 / (len(a) - 1) + (st.variance(b) / len(b)) ** 2 / (len(b) - 1))
    d = st.mean(a) - st.mean(b)
    h = sps.t.ppf(0.975, df) * se
    return d, d - h, d + h


contr = {}
if completos.get("pls2028"):
    for rt in ("resnettiny", "repnet", "ecn", "pls2002"):
        if not completos.get(rt):
            continue
        d = split_means("pls2028") - split_means(rt)
        h = sps.t.ppf(0.975, 4) * d.std(ddof=1) / math.sqrt(5)
        so_seed = welch0(Y["pls2028"][0].values(), Y[rt][0].values())
        contr[NOME[rt]] = {"media": float(d.mean()), "ic95_divisao_e_seed": [float(d.mean() - h), float(d.mean() + h)], "ic95_so_seed_divisao0": [so_seed[1], so_seed[2]],
                           "largura_ratio": float(2 * h / (so_seed[2] - so_seed[1])) if so_seed[2] > so_seed[1] else None, "cobre_zero_total": bool(d.mean() - h <= 0 <= d.mean() + h), "cobre_zero_so_seed": bool(so_seed[1] <= 0 <= so_seed[2])}
    res["contrastes_v2028"] = contr
    print("\ncontrastes v2028 - rival (pontos):")
    for m, v in contr.items():
        print(f"   {m:16s} {v['media']:+.2f} | IC95 divisao+seed [{v['ic95_divisao_e_seed'][0]:+.2f}, {v['ic95_divisao_e_seed'][1]:+.2f}] | so seed [{v['ic95_so_seed_divisao0'][0]:+.2f}, {v['ic95_so_seed_divisao0'][1]:+.2f}] | largura {v['largura_ratio']:.2f}x | cobre 0: {v['cobre_zero_total']}")
tempo = {}
for t in NOME:
    if completos[t]:
        tempo[NOME[t]] = float(np.exp(np.mean([math.log(T[t][s][k]) for s in T[t] for k in T[t][s]])) / 60)
res["tempo_min_media_geom"] = tempo
if "ResNet-tiny" in tempo:
    res["razao_tempo_sobre_resnettiny"] = {m: v / tempo["ResNet-tiny"] for m, v in tempo.items()}
    print("\nrazao de tempo de treino sobre ResNet-tiny:", {m: round(v, 3) for m, v in res["razao_tempo_sobre_resnettiny"].items()})
if res["oficial"]:
    v1 = all(v["var_divisao"] >= v["var_seed"] for v in comp.values())
    v2 = [v["razao_sd_total_sobre_seed"] for v in comp.values()]
    v3 = contr.get("ResNet-tiny", {}).get("cobre_zero_total")
    rt = res.get("razao_tempo_sobre_resnettiny", {})
    res["previsoes"] = {"V1_var_divisao>=var_seed_em_todos": bool(v1), "V2_SD_total_1,3_a_2x": {"razoes": v2, "ok": all(1.3 <= x <= 2.0 for x in v2)}, "V3_IC_v2028-ResNet-tiny_cobre_zero": bool(v3),
                        "V4_tempo_inalterado": {"razao_v2028": rt.get("PLS-Net v2028"), "razao_v2002": rt.get("PLS-Net v2002"), "ecn": rt.get("ECN b5 32/7/8")}}
    print("\nprevisoes:", json.dumps(res["previsoes"], ensure_ascii=False, default=str))
PUB.mkdir(parents=True, exist_ok=True)
(PUB / "analysis_variance.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
print("\ngravado results/public/analysis_variance.json")
