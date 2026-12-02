# -*- coding: utf-8 -*-
"""Analise do XW5 (README 30.60; regras E1 a E2 e previsoes dirigidas ANTES dos dados): acuracia no MESMO tempo de treino, em nove datasets.
Para cada seed do rival, a acuracia e interpolada linearmente no log do tempo entre os seus ciclos de 25 e 50 epocas e avaliada no tempo medio do PLS-Net v1 (50 epocas para ResNet-tiny; 25 epocas para o ResNet denso alinhado);
diferenca = acuracia do PLS-Net no ciclo comparado menos a do rival, com intervalo de Welch 95 % sobre tres seeds (mesmo metodo da Tabela 14). Classe: 'a frente' se o limite inferior > 0; 'empate' se entre -0,5 e 0; 'atras' se < -0,5;
'nao avaliavel' se o tempo do PLS-Net sai do intervalo do rival. Saida: results/public/analysis_xw5.json. Uso: python analyze_xw5.py"""
from __future__ import annotations

import json
import math
import statistics as st

import analyze_q1 as q
import analyze_xw as xw
import common as C

DS = xw.DS_ORDER


def _runs(rows, ds, who, ep):
    g5 = lambda r: "5060" in r["gpu"]  # noqa: E731
    if ds == "cifar10":
        if who == "rt":
            return [r for r in rows if r["dataset"] == ds and g5(r) and r["stage"] == "XT" and r["tag"] == f"resnettiny_c117450_E{ep}"]
        if who == "al":
            return [r for r in rows if r["dataset"] == ds and g5(r) and r["stage"] == "XN5" and r["tag"] == f"alres1_E{ep}"]
        return [r for r in rows if r["dataset"] == ds and g5(r) and r["stage"] in ("XN2", "XN5") and r["tag"] == f"pls1_E{ep}"]
    # emenda 30.63: 25 e 50 epocas vem AMBAS de XW5 (mesmo estado da GPU depois do reinicio das 03:34)
    tag = {"rt": "resnettiny", "al": "alres1", "pls": "pls1"}[who] + f"_E{ep}"
    return [r for r in rows if r["stage"] == "XW5" and r["dataset"] == ds and r["tag"] == tag]


def _by_seed(runs):
    return {r["seed"]: (r["train_time_s"] / 60.0, r["test_acc"]) for r in runs}


def compare(rows, ds, rival, ep_p):
    """PLS-Net v1 no ciclo ep_p (25 ou 50 epocas) contra o rival (rt ou al) no mesmo tempo."""
    P = _runs(rows, ds, "pls", ep_p)
    r25, r50 = _by_seed(_runs(rows, ds, rival, 25)), _by_seed(_runs(rows, ds, rival, 50))
    if len(P) < 3 or len(r25) < 3 or len(r50) < 3:
        return {"classe": None, "motivo": "incompleto"}
    T = st.mean(r["train_time_s"] / 60.0 for r in P)
    acc_r, fora = [], False
    for s in sorted(set(r25) & set(r50)):
        (t25, a25), (t50, a50) = r25[s], r50[s]
        if not (t25 <= T <= t50):
            fora = True
            continue
        acc_r.append(a25 + (a50 - a25) * (math.log(T) - math.log(t25)) / (math.log(t50) - math.log(t25)))
    if fora or len(acc_r) < 3:
        return {"classe": "nao avaliavel", "T": T, "motivo": "tempo do PLS-Net fora do intervalo do rival"}
    accs_p = [r["test_acc"] for r in P]
    w = q.welch(accs_p, acc_r)
    d, lo, hi = w[0], w[1], w[2]
    cls = "a frente" if lo > 0 else ("empate" if lo >= -0.5 else "atras")
    return {"classe": cls, "d": d, "lo": lo, "hi": hi, "T": T, "acc_pls": st.mean(accs_p), "acc_rival": st.mean(acc_r)}


def main():
    rows = q.load()
    por = {}
    for ds in DS:
        por[ds] = {"E1": compare(rows, ds, "rt", 50), "E2": compare(rows, ds, "al", 25)}
    res = {"por_dataset": por}
    for k, nome in (("E1", "ResNet-tiny (no tempo de 50 epocas do PLS-Net)"), ("E2", "ResNet denso alinhado (no tempo de 25 epocas do PLS-Net)")):
        cls = [por[ds][k]["classe"] for ds in DS]
        completo = all(c is not None for c in cls)
        n_a = sum(1 for c in cls if c == "a frente")
        res[k] = {"n_a_frente": n_a, "completo": completo, "veredito": None if not completo else ("didukung" if n_a >= 7 else ("sebagian" if n_a >= 5 else "tidak didukung"))}
        print(f"=== {k}: PLS-Net v1 contra {nome} ===")
        for ds in DS:
            e = por[ds][k]
            print(f"  {xw.DS_NAME[ds]:14s} " + (f"{e['classe']:14s} delta {e['d']:+.2f} [{e['lo']:+.2f}, {e['hi']:+.2f}] (PLS {e['acc_pls']:.2f} contra {e['acc_rival']:.2f} em {e['T']:.2f} min)" if e.get("d") is not None else f"{e.get('classe') or 'pendente'} {e.get('motivo', '')}"))
        print(f"  {k}: a frente em {n_a} de 9; veredito: {res[k]['veredito'] or 'pendente'}")
    itens = []
    if res["E1"]["completo"] and res["E2"]["completo"]:
        itens.append({"item": "(X1) E1 didukung (>= 7 de 9)", "ok": res["E1"]["veredito"] == "didukung", "valor": f"{res['E1']['n_a_frente']} de 9 -> {res['E1']['veredito']}"})
        itens.append({"item": "(X2) E2 didukung (>= 7 de 9)", "ok": res["E2"]["veredito"] == "didukung", "valor": f"{res['E2']['n_a_frente']} de 9 -> {res['E2']['veredito']}"})
        nav = sum(1 for ds in DS for k in ("E1", "E2") if por[ds][k]["classe"] == "nao avaliavel")
        itens.append({"item": "(X3) o tempo do PLS-Net cai no intervalo do rival em todos os datasets e rivais", "ok": nav == 0, "valor": f"{nav} nao avaliaveis"})
        mn = por["mnist"]
        itens.append({"item": "(X4) MNIST: |delta| <= 0,2 nas duas comparacoes", "ok": all(abs(mn[k]["d"]) <= 0.2 for k in ("E1", "E2") if mn[k].get("d") is not None) and all(mn[k].get("d") is not None for k in ("E1", "E2")), "valor": "; ".join(f"{k} {mn[k]['d']:+.2f}" for k in ("E1", "E2") if mn[k].get("d") is not None)})
        c10, c100 = por["cifar10"]["E1"], por["cifar100"]["E1"]
        itens.append({"item": "(X5) a frente do ResNet-tiny no tempo igual em CIFAR-10 e CIFAR-100", "ok": c10["classe"] == "a frente" and c100["classe"] == "a frente", "valor": f"CIFAR-10 {c10['classe']}; CIFAR-100 {c100['classe']}"})
    res["itens"] = itens
    print("\nPLACAR DAS PREVISOES (30.60; so itens completos):")
    for i in itens:
        print(f"  {'OK    ' if i['ok'] else 'FALHOU'} {i['item']}: {i['valor']}")
    if not itens:
        print("  (nenhum item completo ainda)")
    (C.RESULTS / "public" / "analysis_xw5.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print("\ntersimpan results/public/analysis_xw5.json")


if __name__ == "__main__":
    main()
