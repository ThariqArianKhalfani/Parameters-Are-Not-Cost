# -*- coding: utf-8 -*-
"""Analise do XV (README 30.89; regras e previsoes V1 a V15 gravadas ANTES dos dados): PLS-Net nas classes de peso 10 mil (XV1/XV3), 15 mil (XV2/XV3) e 445 mil em CIFAR-100 (XV5/XV6), e ECN com a receita em 117 mil (XV7).
Comparacoes: PLS-Net (selecionada so por validacao; confirmada em seeds 3 a 5) contra ResNet-tiny e RepNet (XV4, mesmo estado da maquina) e contra o ECN dos dados antigos (Q1a/Q1b; estado da maquina antigo, so indicativo).
Para cada par: diferenca de acuracia (PLS - par) com intervalo de Welch 95 %; razao de tempo (par / PLS) com intervalo de Welch 95 % no log. Saida: results/public/analysis_xv.json. Uso: python analyze_xv.py"""
from __future__ import annotations

import json
import math
import statistics as st

import analyze_q1 as q
import common as C


def rows(stage, tag=None):
    f = C.RESULTS / f"runs_{stage}_w0.jsonl"
    out = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()] if f.exists() else []
    return [r for r in out if tag is None or r["tag"] == tag]


def grp(rs):
    a = [r["test_acc"] for r in rs]
    t = [r["train_time_s"] / 60 for r in rs]
    return {"n": len(rs), "params": rs[0]["params_deploy"], "acc": st.mean(a), "sd": st.stdev(a) if len(a) > 1 else 0.0, "min": st.mean(t), "macs": rs[0].get("macs"), "accs": a, "mins": t}


def cmp(p, o):
    d, lo, hi = q.welch(p["accs"], o["accs"])[:3]
    w = q.welch([math.log(x) for x in o["mins"]], [math.log(x) for x in p["mins"]])
    return {"d": d, "lo": lo, "hi": hi, "razao_tempo": math.exp(w[0]), "rt_lo": math.exp(w[1]), "rt_hi": math.exp(w[2]),
            "classe": "a frente" if lo > 0 else ("atras" if hi < 0 else "empate")}


def ecn_old(stage_names, tag):
    rs = [r for s in stage_names for r in rows(s, tag)]
    return grp(rs) if rs else None


out = {"classes": {}}
for slot, st_conf in (("S10", "XV3"), ("S15", "XV3")):
    sel = json.loads((C.RESULTS / "public" / f"xv_selecao_{slot}.json").read_text(encoding="utf-8"))
    v = sel["sel"]
    print(f"\n=== Classe {slot} (<= {sel['cap']:,} par.) ===")
    tab = sel["tabela"]
    top = sorted(tab.items(), key=lambda kv: -kv[1]["val"])[:5]
    print("  triagem (50 epocas, so validacao): melhores:", "; ".join(f"v{k}: {x['val']:.2f} ({x['params']:,} par.)" for k, x in top), f"| selecionada v{v}")
    P = grp(rows("XV3", f"pls{v}_{slot}_E200"))
    rec = {"selecionada": v, "triagem": tab, "pls": P, "pares": {}}
    print(f"  PLS-Net v{v}: n={P['n']} {P['params']:,} par. | teste {P['acc']:.2f} (SD {P['sd']:.2f}) | {P['min']:.2f} min")
    dens = {"ResNet-tiny": f"resnettiny_{slot}", "RepNet": f"repnet_{slot}"}
    if slot == "S10":
        dens.update({"ResNet-tiny (maior, 11.266)": "resnettiny_S10up", "RepNet (maior, 10.540)": "repnet_S10up"})
    for nome, tag in dens.items():
        G = grp(rows("XV4", tag))
        c = cmp(P, G)
        rec["pares"][nome] = {**{k: G[k] for k in ("n", "params", "acc", "sd", "min", "macs")}, **c}
        print(f"  contra {nome:28s} n={G['n']} {G['params']:>6,} par. | {G['acc']:.2f} (SD {G['sd']:.2f}) {G['min']:.2f} min | dif {c['d']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}] {c['classe']:9s} | tempo par/PLS {c['razao_tempo']:.2f}x")
    for nome, fam in (("ECN b5 (antigo)", f"ecn_b5_{slot}"), ("ECN b6 (antigo)", f"ecn_b6_{slot}")):
        E = ecn_old((f"Q1a_{slot}", f"Q1b_{slot}"), fam)
        if E and E["n"] >= 2:
            c = cmp(P, E)
            rec["pares"][nome] = {**{k: E[k] for k in ("n", "params", "acc", "sd", "min", "macs")}, **c}
            print(f"  contra {nome:28s} n={E['n']} {E['params']:>6,} par. | {E['acc']:.2f} (SD {E['sd']:.2f}) {E['min']:.1f} min | dif {c['d']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}] {c['classe']:9s} | tempo par/PLS {c['razao_tempo']:.1f}x (estado antigo)")
    out["classes"][slot] = rec

# ---- 445 mil
sel = json.loads((C.RESULTS / "public" / "xv_selecao_big.json").read_text(encoding="utf-8"))
v = sel["sel"]
print(f"\n=== Classe 445 mil (CIFAR-100; <= {sel['cap']:,} par.) ===")
top = sorted(sel["tabela"].items(), key=lambda kv: -kv[1]["val"])[:5]
print("  triagem (50 epocas, so validacao; R0): melhores:", "; ".join(f"v{k}: {x['val']:.2f} ({x['params']:,})" for k, x in top), f"| selecionada v{v}")
R0 = grp(rows("XV6", f"pls{v}_R0_E200"))
KD = grp(rows("XV6", f"pls{v}_KD150_cutmix_50k"))
rec = {"selecionada": v, "triagem": sel["tabela"], "r0": R0, "receita": KD, "refs": {}}
print(f"  PLS-Net v{v} R0:      n={R0['n']} {R0['params']:,} par. | {R0['acc']:.2f} (SD {R0['sd']:.2f}) | {R0['min']:.1f} min")
print(f"  PLS-Net v{v} receita: n={KD['n']} | {KD['acc']:.2f} (SD {KD['sd']:.2f}) | {KD['min']:.1f} min  (receita - R0: {KD['acc'] - R0['acc']:+.2f})")
rec["receita_menos_r0"] = KD["acc"] - R0["acc"]
for nome, st_, tag in (("ECN b6 64/3/4 com receita (K2)", "K2", "ecn_b6_64_34_KD150_cutmix_50k"),):
    E = grp(rows(st_, tag))
    c = cmp(KD, E)
    rec["refs"][nome] = {**{k: E[k] for k in ("n", "params", "acc", "sd", "min")}, **c}
    print(f"  contra {nome}: n={E['n']} {E['params']:,} par. {E['acc']:.2f} (SD {E['sd']:.2f}) {E['min']:.1f} min | dif {c['d']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}] {c['classe']} | tempo par/PLS {c['razao_tempo']:.2f}x (estado antigo)")
out["classes"]["big"] = rec
print("  (ResNet-tiny 582.014 par. com receita: 74,97 e ECN 444.900 com receita: 77,48, do naturalmente ja registrado em K1/K2)")

# ---- XV7
x7 = rows("XV7")
print("\n=== XV7 (ECN b5 32/7/8 com receita, CIFAR-10): ", f"{len(x7)} run" if x7 else "NAO executado")
out["xv7"] = grp(x7) if x7 else None
(C.RESULTS / "public" / "analysis_xv.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
print("\ntersimpan results/public/analysis_xv.json")
