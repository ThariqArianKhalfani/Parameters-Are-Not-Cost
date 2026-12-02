# -*- coding: utf-8 -*-
"""Analise XY (README 30.102; regras e previsoes Y1 a Y6 gravadas ANTES dos dados), RTX 5060, CIFAR-10.
'Rapido': PLS-Net v2002 contra ResNet-8, 200 epocas, R0, seeds 3 a 5, mesmo estado da maquina (XY2). Suportado so se tempo(v2002) < tempo(ResNet-8) (limite superior do intervalo da razao < 1) E v2002 'unggul' em acuracia.
'Forte': PLS-Net v2028 + receita final (XY1; seeds 0 a 2) contra v1 + receita (XK), ECN R0 (XT seed 0 + XY4 seeds 1, 2; n = 3 quando completo) e ECN + receita (XV7). Suportado so se v2028 + receita 'unggul' sobre o ECN R0 (n = 3).
Saida: results/public/analysis_xy.json. Uso: python analyze_xy.py"""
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
    return {"n": len(rs), "acc": st.mean(a), "sd": st.stdev(a) if len(a) > 1 else 0.0, "accs": a, "mins": [r["train_time_s"] / 60 for r in rs], "min": st.mean(r["train_time_s"] for r in rs) / 60, "params": rs[0]["params_deploy"]}


def cmp(p, o, tempo=True):
    if not p or not o or p["n"] < 2 or o["n"] < 2:
        return None
    d, lo, hi = q.welch(p["accs"], o["accs"])[:3]
    c = {"d": d, "lo": lo, "hi": hi, "classe": "unggul" if lo > 0 else ("kalah" if hi < 0 else "seri")}
    if tempo:
        w = q.welch([math.log(x) for x in p["mins"]], [math.log(x) for x in o["mins"]])
        c.update({"rho": math.exp(w[0]), "rho_lo": math.exp(w[1]), "rho_hi": math.exp(w[2])})
    return c


def show(nome, p, o, tempo=True):
    c = cmp(p, o, tempo)
    if not o:
        print(f"  contra {nome:38s} (sem dados)")
        return None
    if not c:
        print(f"  contra {nome:38s} n={o['n']} | {o['acc']:.2f} | dif {p['acc'] - o['acc']:+.2f} (n insuficiente; indicativo)")
        return {"n": o["n"], "acc": o["acc"], "d": p["acc"] - o["acc"], "lo": None}
    tx = f" | tempo A/B {c['rho']:.2f} [{c['rho_lo']:.2f}, {c['rho_hi']:.2f}] ({p['min']:.1f} contra {o['min']:.1f} min)" if tempo else ""
    print(f"  contra {nome:38s} n={o['n']} | {o['acc']:.2f} (SD {o['sd']:.2f}) | dif {c['d']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}] {c['classe']}{tx}")
    return {**{k: o[k] for k in ("n", "acc", "sd", "min")}, **c}


itens, out = [], {}
print("######## 'RAPIDO': PLS-Net v2002 contra ResNet-8 (200 epocas, seeds 3 a 5, mesmo estado) ########")
f2, r8 = g(sel("XY2", "pls2002_E200")), g(sel("XY2", "resnet8_c117450_E200"))
if f2 and r8:
    print(f"  v2002: n={f2['n']} {f2['params']:,} par. | teste {f2['acc']:.2f} (SD {f2['sd']:.2f}) | {f2['min']:.2f} min")
    c = show("ResNet-8", f2, r8)
    out["rapido"] = {"v2002": {k: f2[k] for k in ("n", "acc", "sd", "min", "params")}, "resnet8": c}
    if f2["n"] >= 3 and r8["n"] >= 3 and c and c.get("lo") is not None:
        a = c["rho_hi"] < 1.0
        b = c["classe"] == "unggul"
        itens += [("(Y1) tempo de v2002 < ResNet-8 (limite superior da razao < 1)", a, f"{c['rho']:.2f} [{c['rho_lo']:.2f}, {c['rho_hi']:.2f}]"), ("(Y2b) v2002 'unggul' sobre ResNet-8 em acuracia", b, f"{c['d']:+.2f} [{c['lo']:+.2f}]"), ("(Y2c) 'Rapido' suportado (a E b)", a and b, f"tempo {a}; acuracia {b}")]
else:
    print("  (XY2 incompleto)")
print("\n######## 'FORTE': PLS-Net v2028 + receita (CIFAR-10, 200 epocas) ########")
fs = g(sel("XY1", "pls2028_KD150_cutmix_50k"))
v1r = g(sel("XK", "pls1_KD150_cutmix_50k", {0, 1, 2}))
rtr = g(sel("XK", "resnettiny_KD150_cutmix_50k", {0, 1, 2}))
e0 = sel("XT", "ecn_b5_32_78_c117450_E200", {0})
e12 = sel("XY4", "ecn_b5_32_78_c117450_E200", {1, 2})
ecn = g({**e0, **e12})
ecnr = g(sel("XV7", "ecn_b5_32_78_KD150_cutmix_50k"))
if fs:
    print(f"  v2028 + receita: n={fs['n']} {fs['params']:,} par. | teste {fs['acc']:.2f} (SD {fs['sd']:.2f}) | {fs['min']:.1f} min")
    out["forte"] = {"v2028_receita": {k: fs[k] for k in ("n", "acc", "sd", "min", "params")}, "pares": {}}
    for lab, o, tp in (("v1 + receita (XK; estado antigo)", v1r, False), ("ResNet-tiny + receita (XK)", rtr, False), (f"ECN R0 (n={ecn['n'] if ecn else 0}; XT + XY4)", ecn, False), ("ECN + receita (XV7; 1 seed)", ecnr, False)):
        r = show(lab, fs, o, tp)
        if r:
            out["forte"]["pares"][lab] = r
    if fs["n"] >= 3:
        itens += [("(Y3a) v2028 + receita: media >= 91,84", fs["acc"] >= 91.84, f"{fs['acc']:.2f}"), ("(Y3b) media >= 92,00", fs["acc"] >= 92.0, f"{fs['acc']:.2f}"), ("(Y3c) media >= 92,50", fs["acc"] >= 92.5, f"{fs['acc']:.2f}")]
        if v1r:
            itens.append(("(Y5) v2028 + receita > v1 + receita (91,66)", fs["acc"] > v1r["acc"], f"{fs['acc']:.2f} contra {v1r['acc']:.2f}"))
        c = cmp(fs, ecn, False) if ecn and ecn["n"] >= 3 else None
        if c:
            itens.append(("(Y4) v2028 + receita 'unggul' sobre ECN R0 (n = 3)", c["classe"] == "unggul", f"{c['d']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}]"))
        if ecnr and ecn:
            itens.append(("(Y6) ECN + receita < ECN R0", ecnr["acc"] < ecn["acc"], f"{ecnr['acc']:.2f} contra {ecn['acc']:.2f}"))
else:
    print("  (XY1 incompleto)")
print("\nPLACAR DAS PREVISOES (30.102; so itens com dados):")
for i, o, v in itens:
    print(f"  {'OK    ' if o else 'FALHOU'} {i}: {v}")
(C.RESULTS / "public" / "analysis_xy.json").write_text(json.dumps({**out, "itens": [{"item": i, "ok": bool(o), "valor": v} for i, o, v in itens]}, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
print("\ntersimpan results/public/analysis_xy.json")
