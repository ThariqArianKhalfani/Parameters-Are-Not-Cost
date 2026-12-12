# -*- coding: utf-8 -*-
"""REVISAO R4a, analise (Tiny-ImageNet 64x64): seed 0 de XS64A (README 30.165/30.166) + seeds 1 e 2 de RV4 + 2 bracos densos com stem de passo 2 (3 seeds).
Previsoes P1 a P5 como escritas em 30.165, avaliadas na media de 3 seeds; P6 de docs/11 secao 5. ATENCAO: este script foi escrito em 10 Des 2026 quando 16 de 18 run RV4 ja existiam
(os valores de log tinham sido vistos); a operacionalizacao de P6 ("nenhuma densa com stem de passo 2 tem, ao mesmo tempo, acuracia >= e tempo <= o do braco PLS-B pareado") e portanto posterior aos dados.
n = 3 seeds: sem testes de significancia; reportam-se media, desvio e as diferencas por seed. Saida: results/public/analysis_rv4.json. Uso (em code/): python analyze_rv4.py"""
from __future__ import annotations

import json
import statistics as st

import common as C
import run_experiments as RE

ARMS = [a[0] for a in RE.XS64_ARMS + RE.RV4_NEW]
runs = {}
for r in RE.read_runs():
    if r.get("stage") in ("XS64A", "RV4") and r.get("dataset") == "tin64":
        runs[(r["tag"].rsplit("_E50", 1)[0], r["seed"])] = r
miss = [(a, s) for a in ARMS for s in (0, 1, 2) if (a, s) not in runs]
assert not miss, f"incompleto: {miss}"

res = {"bracos": {}}
for a in ARMS:
    rs = [runs[(a, s)] for s in (0, 1, 2)]
    acc, t = [r["test_acc"] for r in rs], [r["train_time_s"] for r in rs]
    res["bracos"][a] = {"acc": acc, "acc_media": st.mean(acc), "acc_sd": st.stdev(acc), "val_media": st.mean(r["val_acc"] for r in rs), "tempo_s": t, "tempo_media_s": st.mean(t),
                        "mem_mib": st.mean(r["peak_mem_train_mib"] for r in rs), "params": rs[0]["params_train"]}
B = res["bracos"]


def dif(a, b):
    d = [x - y for x, y in zip(B[a]["acc"], B[b]["acc"])]
    return {"media": st.mean(d), "por_seed": d, "razao_tempo": B[a]["tempo_media_s"] / B[b]["tempo_media_s"]}


PARES = [("pls2028A", "resnettiny"), ("pls2002A", "resnet8"), ("pls2028B", "resnettiny"), ("pls2028B", "resnettiny_s2c"), ("pls2002B", "resnet8_s2c"),
         ("pls2028B", "pls2028A"), ("pls2002B", "pls2002A"), ("resnettiny_s2c", "resnettiny"), ("resnet8_s2c", "resnet8")]
res["pares"] = {f"{a} - {b}": dif(a, b) for a, b in PARES}
nao_alcanca = {f"{d} vs {p}": not (B[d]["acc_media"] >= B[p]["acc_media"] and B[d]["tempo_media_s"] <= B[p]["tempo_media_s"])
               for d in ("resnettiny_s2c", "resnet8_s2c") for p in ("pls2028B", "pls2002B")}
res["previsoes"] = {
    "P1_v2028B>=ResNet-tiny+1": {"valor": B["pls2028B"]["acc_media"] - B["resnettiny"]["acc_media"], "ok": B["pls2028B"]["acc_media"] >= B["resnettiny"]["acc_media"] + 1.0},
    "P2_tempo_A>=2x_B": {"valor": B["pls2028A"]["tempo_media_s"] / B["pls2028B"]["tempo_media_s"], "ok": B["pls2028A"]["tempo_media_s"] >= 2.0 * B["pls2028B"]["tempo_media_s"]},
    "P3_tempo_B<=ResNet-tiny": {"valor": B["pls2028B"]["tempo_media_s"] / B["resnettiny"]["tempo_media_s"], "ok": B["pls2028B"]["tempo_media_s"] <= B["resnettiny"]["tempo_media_s"]},
    "P4_v2028B>=49,05": {"valor": B["pls2028B"]["acc_media"], "ok": B["pls2028B"]["acc_media"] >= 49.05},
    "P5_v2028B>=v2028A-1": {"valor": B["pls2028B"]["acc_media"] - B["pls2028A"]["acc_media"], "ok": B["pls2028B"]["acc_media"] >= B["pls2028A"]["acc_media"] - 1.0},
    "P6_densas_s2c_nao_alcancam_PLS-B": {"pares": nao_alcanca, "ok": all(nao_alcanca.values())},
}
(C.RESULTS / "public" / "analysis_rv4.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")

print(f"{'braco':16s} {'acc':>6s} {'sd':>5s} {'val':>6s} {'tempo s':>8s} {'mem MiB':>8s} {'params':>8s}")
for a, v in sorted(B.items(), key=lambda kv: -kv[1]["acc_media"]):
    print(f"{a:16s} {v['acc_media']:6.2f} {v['acc_sd']:5.2f} {v['val_media']:6.2f} {v['tempo_media_s']:8.0f} {v['mem_mib']:8.0f} {v['params']:8d}")
print("\ndiferencas pareadas por seed (a - b): media [seeds] | razao de tempo a/b")
for k, v in res["pares"].items():
    print(f"   {k:34s} {v['media']:+6.2f} [{', '.join(f'{x:+.2f}' for x in v['por_seed'])}] | {v['razao_tempo']:.2f}x")
print("\nprevisoes:", json.dumps(res["previsoes"], ensure_ascii=False, indent=1))
