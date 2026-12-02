# -*- coding: utf-8 -*-
"""Analise do XW3 (README 30.46; descritiva, sem regra de decisao propria): MobileNetV2, ShuffleNetV2 e GhostNet (<= 117.450 par.; 50 epocas; 3 seeds) contra o PLS-Net v1 em oito datasets (CIFAR-10 esta em XT).
Acuracia: PLS-Net v1 de XW1 (n = 3). Tempo: duas bases para o PLS-Net v1: (a) XW1 (estado da maquina ANTES do reinicio de 03:34 de 12/11) e (b) XW5, mesmos seeds e 50 epocas, medido no MESMO estado da maquina do XW3 (depois do reinicio;
README 30.63); a razao em (b) e a recomendada. Para cada par: diferenca de acuracia (PLS - par) com intervalo de Welch 95 %, razao de tempo (par / PLS) com intervalo de Welch 95 % no log, e classificacao descritiva.
Saida: results/public/analysis_xw3.json. Uso: python analyze_xw3.py"""
from __future__ import annotations

import json
import math
import statistics as st

import analyze_q1 as q
import analyze_xw as xw
import common as C

DW = {"MobileNetV2": "mbv2_E50", "ShuffleNetV2": "shufflenetv2_E50", "GhostNet": "ghostnet_E50"}
DS = xw.DS_ORDER[1:]


def runs(rows, stage, ds, tag):
    return [r for r in rows if r["stage"] == stage and r["dataset"] == ds and r["tag"] == tag]


def main():
    rows = q.load()
    out = {"por_dataset": {}, "resumo": {}}
    for ds in DS:
        P = runs(rows, "XW1", ds, "pls1_E50")
        P5 = runs(rows, "XW5", ds, "pls1_E50")
        if len(P) < 3:
            continue
        pa = [r["test_acc"] for r in P]
        pt_a = [r["train_time_s"] / 60.0 for r in P]
        pt_b = [r["train_time_s"] / 60.0 for r in P5] if len(P5) >= 3 else None
        rec = {"pls_acc": st.mean(pa), "pls_min_xw1": st.mean(pt_a), "pls_min_xw5": st.mean(pt_b) if pt_b else None, "pares": {}}
        for nome, tag in DW.items():
            B = runs(rows, "XW3", ds, tag)
            if len(B) < 3:
                continue
            ba = [r["test_acc"] for r in B]
            bt = [r["train_time_s"] / 60.0 for r in B]
            d, lo, hi = q.welch(pa, ba)[:3]
            e = {"acc": st.mean(ba), "min": st.mean(bt), "d": d, "lo": lo, "hi": hi}
            for chave, base in (("xw1", pt_a), ("xw5", pt_b)):
                if base is None:
                    continue
                w = q.welch([math.log(x) for x in bt], [math.log(x) for x in base])
                e[f"razao_{chave}"] = math.exp(w[0])
                e[f"razao_{chave}_lo"] = math.exp(w[1])
                e[f"razao_{chave}_hi"] = math.exp(w[2])
            e["acuracia"] = "PLS-Net mais acurado" if lo > 0 else ("par mais acurado" if hi < 0 else "seri")
            rec["pares"][nome] = e
        out["por_dataset"][ds] = rec
    for nome in DW:
        itens = [v["pares"][nome] for v in out["por_dataset"].values() if nome in v["pares"]]
        if not itens:
            continue
        chave = "razao_xw5" if all("razao_xw5" in i for i in itens) else "razao_xw1"
        out["resumo"][nome] = {"n_dataset": len(itens), "base_tempo": chave, "pls_mais_acurado": sum(1 for i in itens if i["acuracia"] == "PLS-Net mais acurado"),
                               "seri": sum(1 for i in itens if i["acuracia"] == "seri"), "par_mais_acurado": sum(1 for i in itens if i["acuracia"] == "par mais acurado"),
                               "pls_mais_rapido": sum(1 for i in itens if i[chave] > 1.0), "razao_min": min(i[chave] for i in itens), "razao_max": max(i[chave] for i in itens)}
    for ds, rec in out["por_dataset"].items():
        print(f"{xw.DS_NAME[ds]:14s} PLS-Net v1 {rec['pls_acc']:.2f} ({rec['pls_min_xw1']:.2f} min XW1" + (f"; {rec['pls_min_xw5']:.2f} min XW5)" if rec["pls_min_xw5"] else ")"))
        for nome, e in rec["pares"].items():
            r1 = f"{e['razao_xw1']:.2f}x"
            r5 = f"{e['razao_xw5']:.2f}x" if "razao_xw5" in e else "  -  "
            print(f"    {nome:13s} {e['acc']:6.2f} d {e['d']:+5.2f} [{e['lo']:+5.2f}, {e['hi']:+5.2f}] {e['acuracia']:22s} tempo par/PLS: XW1 {r1} | XW5 {r5}")
    print("\nRESUMO:", json.dumps(out["resumo"], ensure_ascii=False))
    (C.RESULTS / "public" / "analysis_xw3.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("tersimpan results/public/analysis_xw3.json")


if __name__ == "__main__":
    main()
