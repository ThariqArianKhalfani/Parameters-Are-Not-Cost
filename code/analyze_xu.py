# -*- coding: utf-8 -*-
"""Analisis do XU (README 30.85; protocolo e previsoes U1 a U7 gravados ANTES dos dados): PLS-Net 'nano' no slot de 5 mil parametros, CIFAR-10, R0, RTX 5060.
XU1: triagem de 8 variantes (61 a 68), 50 epocas, 3 seeds, so validacao; XU2: variante selecionada, 200 epocas, seeds novas 3 a 5; XU3: ResNet-tiny e RepNet no slot S5, 200 epocas, seeds 0 a 2 (mesmo estado da maquina);
ECN S5: Q1a_S5 e Q1b_S5 (n = 3; estado da maquina ANTERIOR ao reinicio de 12/11 03:34). Diferenca de acuracia (nano - par) com intervalo de Welch 95 %; razao de tempo (par / nano) com intervalo de Welch 95 % no log.
Saida: results/public/analysis_xu.json. Uso: python analyze_xu.py"""
from __future__ import annotations

import json
import math
import statistics as st

import analyze_q1 as q
import common as C


def _rows(stage, tag=None):
    out = []
    f = C.RESULTS / f"runs_{stage}_w0.jsonl"
    if f.exists():
        out = [json.loads(line) for line in open(f, encoding="utf-8") if line.strip()]
    return [r for r in out if tag is None or r["tag"] == tag]


def _ecn():
    rows = [r for s in ("Q1a_S5", "Q1b_S5") for r in _rows(s, "ecn_b5_S5")]
    return rows


def _cmp(pa, ta, pb, tb):
    d, lo, hi = q.welch(pa, pb)[:3]
    w = q.welch([math.log(x) for x in tb], [math.log(x) for x in ta])
    return {"d": d, "lo": lo, "hi": hi, "razao_tempo": math.exp(w[0]), "rt_lo": math.exp(w[1]), "rt_hi": math.exp(w[2])}


def main():
    out = {}
    # ---- XU1: triagem, so validacao
    by = {}
    for r in _rows("XU1"):
        by.setdefault(int(r["size"]), []).append(r)
    tab = {}
    print("XU1 (50 epocas; so validacao):")
    for v, rs in sorted(by.items()):
        val = [r["val_acc"] for r in rs]
        tab[v] = {"n": len(rs), "params": rs[0]["params_deploy"], "val": st.mean(val), "val_sd": st.stdev(val) if len(val) > 1 else 0.0, "ept_s": st.mean(r["epoch_time_median_s"] for r in rs), "macs": rs[0]["macs"]}
        print(f"  v{v}: {tab[v]['params']:,} par. | validacao {tab[v]['val']:.2f} (SD {tab[v]['val_sd']:.2f}; n={len(rs)}) | {tab[v]['ept_s']:.2f} s/epoca | {tab[v]['macs'] / 1e6:.2f} M MACs")
    out["triagem"] = tab
    sel_f = C.RESULTS / "public" / "xu_selecao.json"
    sel = json.loads(sel_f.read_text(encoding="utf-8"))["sel"] if sel_f.exists() else None
    out["selecionada"] = sel
    print("  selecionada:", sel)
    if sel is None:
        (C.RESULTS / "public" / "analysis_xu.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        return
    # ---- XU2, XU3, ECN
    P = _rows("XU2", f"pls{sel}_E200")
    R = _rows("XU3", "resnettiny_S5")
    N = _rows("XU3", "repnet_S5")
    E = _ecn()
    grupos = {"PLS-Net nano": P, "ResNet-tiny": R, "RepNet": N, "ECN": E}
    res = {}
    print("\nConfirmacao (200 epocas; CIFAR-10; R0):")
    for nome, g in grupos.items():
        if not g:
            continue
        a = [r["test_acc"] for r in g]
        t = [r["train_time_s"] / 60 for r in g]
        res[nome] = {"n": len(g), "params": g[0]["params_deploy"], "acc": st.mean(a), "sd": st.stdev(a) if len(a) > 1 else 0.0, "min": st.mean(t), "macs": g[0].get("macs"), "accs": a, "mins": t}
        print(f"  {nome:13s} n={len(g)} {res[nome]['params']:,} par. | teste {st.mean(a):.2f} (SD {res[nome]['sd']:.2f}) | {st.mean(t):.1f} min | {(g[0].get('macs') or 0) / 1e6:.2f} M MACs")
    out["confirmacao"] = res
    pares = {}
    if "PLS-Net nano" in res:
        for nome in ("ResNet-tiny", "RepNet", "ECN"):
            if nome in res and res["PLS-Net nano"]["n"] >= 2 and res[nome]["n"] >= 2:
                c = _cmp(res["PLS-Net nano"]["accs"], res["PLS-Net nano"]["mins"], res[nome]["accs"], res[nome]["mins"])
                pares[nome] = c
                print(f"  nano contra {nome:12s}: dif {c['d']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}] | tempo par/nano {c['razao_tempo']:.2f}x [{c['rt_lo']:.2f}, {c['rt_hi']:.2f}]" + ("  (ECN: estado da maquina antigo)" if nome == "ECN" else ""))
    out["pares"] = pares
    # ---- placar das previsoes
    itens = []
    if "PLS-Net nano" in res and res["PLS-Net nano"]["n"] >= 3:
        a = res["PLS-Net nano"]["acc"]
        itens.append(("(U1) acuracia media >= 78,0", a >= 78.0, f"{a:.2f}"))
        itens.append(("(U2) acuracia media >= 80,0", a >= 80.0, f"{a:.2f}"))
        itens.append(("(U3) acuracia media >= 81,04 (dentro de 1 ponto do ECN S5)", a >= 81.04, f"{a:.2f}"))
        if "ResNet-tiny" in pares and "RepNet" in pares:
            itens.append(("(U4) mais acurado que ResNet-tiny E RepNet (limite inferior > 0 nos dois)", pares["ResNet-tiny"]["lo"] > 0 and pares["RepNet"]["lo"] > 0, f"ResNet-tiny {pares['ResNet-tiny']['d']:+.2f} [{pares['ResNet-tiny']['lo']:+.2f}]; RepNet {pares['RepNet']['d']:+.2f} [{pares['RepNet']['lo']:+.2f}]"))
            itens.append(("(U5) tempo de treino <= 1,0 x o do ResNet-tiny S5 (mesmo estado)", pares["ResNet-tiny"]["razao_tempo"] >= 1.0, f"par/nano {pares['ResNet-tiny']['razao_tempo']:.2f}"))
        if "ECN" in res:
            itens.append(("(U6) tempo de treino <= 0,2 x o do ECN S5 (estado da maquina antigo)", res["PLS-Net nano"]["min"] <= 0.2 * res["ECN"]["min"], f"{res['PLS-Net nano']['min']:.1f} contra {res['ECN']['min']:.1f} min"))
        itens.append(("(U7) variante selecionada com >= 6 iteracoes (62, 65, 67 ou 68)", sel in (62, 65, 67, 68), f"v{sel}"))
    out["itens"] = [{"item": i, "ok": bool(o), "valor": v} for i, o, v in itens]
    print("\nPLACAR DAS PREVISOES (30.85):")
    for i, o, v in itens:
        print(f"  {'OK    ' if o else 'FALHOU'} {i}: {v}")
    if not itens:
        print("  (confirmacao incompleta)")
    (C.RESULTS / "public" / "analysis_xu.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print("\ntersimpan results/public/analysis_xu.json")


if __name__ == "__main__":
    main()
