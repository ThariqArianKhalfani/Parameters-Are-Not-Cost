# -*- coding: utf-8 -*-
"""Ranking descritivo ATUAL (laptop RTX 5060, CIFAR-10, classe de ~117 mil parametros, R0, 200 epocas), a pedido do usuario (15 de novembro de 2026): PLS-Net (v1, v2002 'Cepat', v2028) contra os pesaing.
Acuracia de teste e tempo de treino: media dos run de 200 epocas (fonte por modelo abaixo). Latencia (GPU eager batch 1 fp32; CPU 1 utas), memoria de pico de treino, MACs e parametros: results/public/analysis_xz_pareto_5060.json
(uma sessao de latencia, mesma maquina). Ranking por sumbu e media de postos (5 sumbus = acuracia, tempo, latencia GPU, latencia CPU, memoria; 6 = + MACs); razao acuracia/tempo e acuracia/latencia.
Segundo grupo: modelos treinados COM A RECEITA final (KD + CutMix + 50.000 imagens; so acuracia e tempo). Descritivo: nao e um teste estatistico e nao e uma alegacao de 'campeao'. Uso: python rank_atual.py"""
from __future__ import annotations

import json
import statistics as st

import analyze_q1 as q
import common as C

rows = [r for r in q.load() if "5060" in r.get("gpu", "") and r["dataset"] == "cifar10"]
PUB = C.RESULTS / "public"
P = json.loads((PUB / "analysis_xz_pareto_5060.json").read_text(encoding="utf-8"))


def runs(stage, tag, seeds=None):
    return [r for r in rows if r["stage"] == stage and r["tag"] == tag and (seeds is None or r["seed"] in seeds)]


def accmin(rs):
    if not rs:
        return None
    return {"acc": st.mean(r["test_acc"] for r in rs), "sd": st.stdev([r["test_acc"] for r in rs]) if len(rs) > 1 else 0.0, "min": st.mean(r["train_time_s"] for r in rs) / 60, "n": len(rs)}


SRC = {  # nome -> (lista de run de 200 epocas, chave em 'cand' ou 'rivais' para latencia/memoria/MACs)
    "PLS-Net v2028": (runs("XZ2", "pls2028_E200"), ("cand", "2028")),
    "PLS-Net v1": (runs("XZ3", "pls1_E200"), ("cand", "1")),
    "PLS-Net v2002 (Cepat)": (runs("XY2", "pls2002_E200"), ("cand", "2002")),
    "ResNet-tiny": (runs("XZ3", "resnettiny_c117450_E200"), ("rivais", "ResNet-tiny")),
    "RepNet": (runs("XZ3", "repnet_c117450_E200"), ("rivais", "RepNet")),
    "ResNet-8": (runs("XY2", "resnet8_c117450_E200"), ("rivais", "ResNet-8")),
    "MobileNetV3-small": (runs("XT", "mbv3small_c117450_E200", {0}), ("rivais", "MobileNetV3-small")),
    "MobileNetV2": (runs("XT", "mbv2_c117450_E200", {0}), ("rivais", "MobileNetV2")),
    "ShuffleNetV2": (runs("XT", "shufflenetv2_c117450_E200", {0}), ("rivais", "ShuffleNetV2")),
    "GhostNet": (runs("XT", "ghostnet_c117450_E200", {0}), ("rivais", "GhostNet")),
    "ECN b5 32/7/8": (runs("XT", "ecn_b5_32_78_c117450_E200", {0}) + runs("XY4", "ecn_b5_32_78_c117450_E200"), ("rivais", "ECN")),
}
tab = {}
for nome, (rs, (grp, key)) in SRC.items():
    a = accmin(rs)
    x = P["cand"].get(key) if grp == "cand" else P["rivais"].get(key)
    if not a or not x:
        continue
    # tempo do ECN: so run do XT (seed 0) e do XY4 (mesma maquina, estado diferente); media simples dos disponiveis
    tab[nome] = {"acc": a["acc"], "sd": a["sd"], "n": a["n"], "min": a["min"], "gpu": x["lat_gpu"], "cpu": x["lat_cpu"], "mem": x["mem"], "macs": x["macs"] / 1e6, "params": x["params"]}


def ranks(vals, maior_melhor):
    ordem = sorted(vals, key=lambda k: -vals[k] if maior_melhor else vals[k])
    return {k: i + 1 for i, k in enumerate(ordem)}


AX = (("acc", True), ("min", False), ("gpu", False), ("cpu", False), ("mem", False), ("macs", False))
R = {a: ranks({k: v[a] for k, v in tab.items()}, mb) for a, mb in AX}
for k, v in tab.items():
    v["r5"] = sum(R[a][k] for a in ("acc", "min", "gpu", "cpu", "mem")) / 5
    v["r6"] = sum(R[a][k] for a, _ in AX) / 6
    v["acc_por_min"] = v["acc"] / v["min"]
    v["acc_por_ms_gpu"] = v["acc"] / v["gpu"]
print("RANKING DESCRITIVO (RTX 5060, CIFAR-10, R0, 200 epocas; postos: 1 = melhor)\n")
print(f"{'modelo':24s} {'n':>2s} {'acc %':>7s} {'min':>7s} {'GPU ms':>7s} {'CPU ms':>7s} {'mem MiB':>8s} {'MAC M':>6s} {'par.':>8s} | postos acc/min/gpu/cpu/mem/macs | r5   r6")
for k, v in sorted(tab.items(), key=lambda kv: kv[1]["r5"]):
    pos = "/".join(str(R[a][k]) for a, _ in AX)
    print(f"{k:24s} {v['n']:2d} {v['acc']:7.2f} {v['min']:7.1f} {v['gpu']:7.2f} {v['cpu']:7.2f} {v['mem']:8.0f} {v['macs']:6.1f} {v['params']:8,d} | {pos:>31s} | {v['r5']:.2f} {v['r6']:.2f}")
print("\nRazoes (maior = melhor): acuracia por minuto de treino e acuracia por ms de latencia GPU")
for k, v in sorted(tab.items(), key=lambda kv: -kv[1]["acc_por_min"]):
    print(f"  {k:24s} acc/min {v['acc_por_min']:7.2f} | acc/ms GPU {v['acc_por_ms_gpu']:7.1f}")
# grupo com receita final
rec = {"PLS-Net v2028 + receita (XY1)": runs("XY1", "pls2028_KD150_cutmix_50k"), "PLS-Net v1 + receita (XK)": runs("XK", "pls1_KD150_cutmix_50k", {0, 1, 2}),
       "ResNet-tiny + receita (XK)": runs("XK", "resnettiny_KD150_cutmix_50k", {0, 1, 2}), "ECN + receita (XV7; 1 seed)": runs("XV7", "ecn_b5_32_78_KD150_cutmix_50k")}
print("\nCOM A RECEITA FINAL (KD ResNet-18 150 ep + CutMix + 50.000 imagens, 200 epocas; so acuracia e tempo; tempos de estados de maquina diferentes)")
rt = {}
for k, rs in rec.items():
    a = accmin(rs)
    if a:
        rt[k] = a
        print(f"  {k:32s} n={a['n']} acc {a['acc']:.2f} (SD {a['sd']:.2f}) | {a['min']:.1f} min | acc/min {a['acc'] / a['min']:.2f}")
(PUB / "ranking_atual_5060.json").write_text(json.dumps({"r0": tab, "postos": R, "receita": rt}, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
print("\ntersimpan results/public/ranking_atual_5060.json")
