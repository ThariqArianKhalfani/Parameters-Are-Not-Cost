# -*- coding: utf-8 -*-
"""Analise XO (README 30.117; regras e previsoes O1 a O5 gravadas ANTES dos dados), RTX 5060, CIFAR-10: PLS-Net v2028 + receita final com 400 epocas (XO1, seeds 0 a 2) contra a MESMA receita com 200 epocas (XY1, mesmas seeds),
ECN R0 200 epocas (XT seed 0 + XY4 seeds 1 e 2), ECN + receita (XV7, 1 seed) e v1 + receita (XK). Classe: 'unggul' (limite inferior do IC95 Welch > 0), 'kalah' (limite superior < 0), senao 'seri'.
Saida: results/public/analysis_xo.json. Uso: python analyze_xo.py"""
from __future__ import annotations

import json
import math
import statistics as st

import analyze_q1 as q
import common as C

rows = [r for r in q.load() if "5060" in r.get("gpu", "") and r["dataset"] == "cifar10"]


def sel(stage, tag, seeds=None):
    return {r["seed"]: r for r in rows if r["stage"] == stage and r["tag"] == tag and (seeds is None or r["seed"] in seeds)}


def g(d):
    rs = [r for _, r in sorted(d.items())]
    if not rs:
        return None
    a = [r["test_acc"] for r in rs]
    return {"n": len(rs), "acc": st.mean(a), "sd": st.stdev(a) if len(a) > 1 else 0.0, "accs": a, "mins": [r["train_time_s"] / 60 for r in rs], "min": st.mean(r["train_time_s"] for r in rs) / 60}


def cmp(p, o):
    if not p or not o or p["n"] < 2 or o["n"] < 2:
        return None
    d, lo, hi = q.welch(p["accs"], o["accs"])[:3]
    return {"d": d, "lo": lo, "hi": hi, "classe": "unggul" if lo > 0 else ("kalah" if hi < 0 else "seri")}


def show(nome, p, o):
    if not o:
        print(f"  contra {nome:42s} (sem dados)")
        return None
    c = cmp(p, o)
    if not c:
        print(f"  contra {nome:42s} n={o['n']} | {o['acc']:.2f} | dif {p['acc'] - o['acc']:+.2f} (n insuficiente; indicativo)")
        return {"n": o["n"], "acc": o["acc"], "d": p["acc"] - o["acc"], "lo": None}
    print(f"  contra {nome:42s} n={o['n']} | {o['acc']:.2f} (SD {o['sd']:.2f}) | {o['min']:.1f} min | dif {c['d']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}] {c['classe']}")
    return {**{k: o[k] for k in ("n", "acc", "sd", "min")}, **c}


itens, out = [], {}
x4 = g(sel("XO1", "pls2028_KD150_cutmix_50k_E400"))
x2 = g(sel("XY1", "pls2028_KD150_cutmix_50k"))
ecn = g({**sel("XT", "ecn_b5_32_78_c117450_E200", {0}), **sel("XY4", "ecn_b5_32_78_c117450_E200", {1, 2})})
ecnr = g(sel("XV7", "ecn_b5_32_78_KD150_cutmix_50k"))
v1r = g(sel("XK", "pls1_KD150_cutmix_50k", {0, 1, 2}))
print("######## XO1: v2028 + receita final com 400 epocas (seeds 0 a 2) ########")
if x4:
    print(f"  400 epocas: n={x4['n']} | teste {x4['acc']:.2f} (SD {x4['sd']:.2f}) | {x4['min']:.1f} min")
    out["xo1"] = {k: x4[k] for k in ("n", "acc", "sd", "min")}
    out["pares"] = {}
    for lab, o in (("200 epocas, mesma receita (XY1)", x2), (f"ECN R0 (n={ecn['n'] if ecn else 0}; XT + XY4)", ecn), ("ECN + receita (XV7; 1 seed)", ecnr), ("v1 + receita (XK)", v1r)):
        r = show(lab, x4, o)
        if r:
            out["pares"][lab] = r
    if x4["n"] >= 3:
        c2 = out["pares"].get("200 epocas, mesma receita (XY1)")
        itens += [("(O1) media 400 epocas >= 92,6 (XY1 + 0,25)", x4["acc"] >= 92.6, f"{x4['acc']:.2f}"), ("(O2) media 400 epocas >= 92,9", x4["acc"] >= 92.9, f"{x4['acc']:.2f}")]
        if c2 and c2.get("lo") is not None:
            itens.append(("(O3) 400 epocas 'unggul' sobre 200 epocas (limite inferior > 0)", c2["classe"] == "unggul", f"{c2['d']:+.2f} [{c2['lo']:+.2f}, {c2['hi']:+.2f}]"))
        if ecnr:
            itens.append(("(O4) media 400 epocas >= 93,0 (dentro de 0,5 do ECN + receita; 1 seed)", x4["acc"] >= 93.0, f"{x4['acc']:.2f} contra {ecnr['acc']:.2f}"))
        ce = out["pares"].get(f"ECN R0 (n={ecn['n'] if ecn else 0}; XT + XY4)")
        if ecn and ecn["n"] >= 3 and ce and ce.get("lo") is not None:
            itens.append(("(O5) 400 epocas 'unggul' sobre ECN R0 (n = 3)", ce["classe"] == "unggul", f"{ce['d']:+.2f} [{ce['lo']:+.2f}, {ce['hi']:+.2f}]"))
else:
    print("  (XO1 sem dados)")
print("\nPLACAR DAS PREVISOES (30.117; so itens com dados):")
for i, o, v in itens:
    print(f"  {'OK    ' if o else 'FALHOU'} {i}: {v}")
(C.RESULTS / "public" / "analysis_xo.json").write_text(json.dumps({**out, "itens": [{"item": i, "ok": bool(o), "valor": v} for i, o, v in itens]}, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
print("\ntersimpan results/public/analysis_xo.json")
