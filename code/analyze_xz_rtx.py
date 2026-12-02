# -*- coding: utf-8 -*-
"""Analise do XZ no LAPTOP (RTX 5060, bf16; README 30.96; regras e previsoes R1 a R8 gravadas ANTES dos dados). Le os run XZ de results/runs_XZ*_w0.jsonl e as selecoes results/public/xz_selecao_*_5060.json.
117 mil: XZ1 (triagem, 25 epocas), XZ2 (confirmacao A/B, seeds 3 a 5, 200 epocas), XZ3 (v1, ResNet-tiny e RepNet, seeds 3 a 5, 200 epocas, MESMO estado da maquina); ECN b5 32/7/8 de XT (1 seed; indicativo).
5 mil: XZ5 (triagem), XZ6 (v65 e selecionada, seeds 3 a 5), densas do slot S5 de XU3 (seeds 0 a 2). Diferenca de acuracia (PLS - par) com Welch 95 %; razao de tempo (par / PLS) com Welch 95 % no log (so entre grupos treinados na mesma maquina e estado).
Saida: results/public/analysis_xz_5060.json. A dominancia multi-sumbu e calculada por analyze_xz_pareto.py 5060. Uso: python analyze_xz_rtx.py"""
from __future__ import annotations

import json
import math
import statistics as st

import analyze_q1 as q
import common as C

rows = [r for r in q.load() if "5060" in r.get("gpu", "")]


def sel(stage, tag):
    return [r for r in rows if r["stage"] == stage and r["tag"] == tag and r["dataset"] == "cifar10"]


def grp(rs):
    if not rs:
        return None
    a = [r["test_acc"] for r in rs]
    t = [r["train_time_s"] / 60 for r in rs]
    return {"n": len(rs), "params": rs[0]["params_deploy"], "acc": st.mean(a), "sd": st.stdev(a) if len(a) > 1 else 0.0, "min": st.mean(t), "accs": a, "mins": t}


def cmp(p, o):
    if not p or not o or p["n"] < 2 or o["n"] < 2:
        return None
    d, lo, hi = q.welch(p["accs"], o["accs"])[:3]
    w = q.welch([math.log(x) for x in o["mins"]], [math.log(x) for x in p["mins"]])
    return {"d": d, "lo": lo, "hi": hi, "razao_tempo": math.exp(w[0]), "rt_lo": math.exp(w[1]), "rt_hi": math.exp(w[2]), "classe": "a frente" if lo > 0 else ("atras" if hi < 0 else "empate")}


def show(nome, p, o, tempo_valido=True):
    if not o:
        print(f"  contra {nome:34s} (sem dados)")
        return None
    c = cmp(p, o)
    if not c:
        print(f"  contra {nome:34s} n={o['n']} {o['params']:>7,} par. | {o['acc']:.2f} | (n insuficiente: so indicativo; dif {p['acc'] - o['acc']:+.2f})")
        return {"n": o["n"], "acc": o["acc"], "d": p["acc"] - o["acc"], "lo": None}
    tx = f" | tempo par/PLS {c['razao_tempo']:.2f}x [{c['rt_lo']:.2f}, {c['rt_hi']:.2f}]" if tempo_valido else " | (tempo: estado de mesa diferente; nao comparado)"
    print(f"  contra {nome:34s} n={o['n']} {o['params']:>7,} par. | {o['acc']:.2f} (SD {o['sd']:.2f}) {o['min']:.1f} min | dif {c['d']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}] {c['classe']:9s}{tx}")
    return {**{k: o[k] for k in ("n", "params", "acc", "sd", "min")}, **c}


def lerjson(nome):
    f = C.RESULTS / "public" / nome
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def top(tab, ref_key, n=8):
    ref = tab.get(ref_key)
    for k, x in sorted(tab.items(), key=lambda kv: -kv[1]["val"])[:n]:
        print(f"    v{k}: validacao {x['val']:.2f} ({x['params']:,} par.)" + (f" | tempo/epoca {x['ept'] / ref['ept']:.2f}x de ref" if ref else ""))


itens, out = [], {}
print("######## 117 mil (CIFAR-10, RTX 5060) ########")
s117 = lerjson("xz_selecao_117_5060.json")
v1c = grp(sel("XZ3", "pls1_E200"))
rt = grp(sel("XZ3", "resnettiny_c117450_E200"))
rp = grp(sel("XZ3", "repnet_c117450_E200"))
ec = grp([r for r in rows if r["stage"] == "XT" and r["tag"] == "ecn_b5_32_78_c117450_E200"])
if s117 and s117["tabela"]:
    print(f"  triagem XZ1 (25 epocas; so validacao): {len(s117['tabela'])} desenhos com 3 seeds; selecao A = {s117['selA']}, B = {s117['selB']}")
    top(s117["tabela"], "1")
    out["117"] = {"selecao": s117, "confirmacao": {}}
    itens.append(("(R1) selecao A nao vazia (validacao >= v1 + 0,30)", s117["selA"] is not None, str(s117["selA"])))
    for nome, v in (("A", s117["selA"]), ("B", s117["selB"])):
        if v is None:
            continue
        G = grp(sel("XZ2", f"pls{v}_E200"))
        if not G:
            print(f"  selecao {nome} = v{v}: confirmacao (XZ2) ainda sem dados")
            continue
        print(f"  --- selecao {nome} = v{v}: n={G['n']} {G['params']:,} par. | teste {G['acc']:.2f} (SD {G['sd']:.2f}) | {G['min']:.2f} min")
        rec = {"variante": v, "n": G["n"], "acc": G["acc"], "sd": G["sd"], "min": G["min"], "params": G["params"], "pares": {}}
        for lab, o in (("v1 seeds 3-5 (XZ3)", v1c), ("ResNet-tiny (XZ3)", rt), ("RepNet (XZ3)", rp)):
            r = show(lab, G, o)
            if r:
                rec["pares"][lab] = r
        r = show("ECN b5 32/7/8 (XT, 1 seed, estado antigo)", G, ec, tempo_valido=False)
        if r:
            rec["pares"]["ECN"] = r
        out["117"]["confirmacao"][nome] = rec
        if nome == "A" and G["n"] >= 3:
            itens.append(("(R2) A: acuracia media 200 epocas >= 91,5", G["acc"] >= 91.5, f"{G['acc']:.2f}"))
            c1, cr, cp = rec["pares"].get("v1 seeds 3-5 (XZ3)"), rec["pares"].get("ResNet-tiny (XZ3)"), rec["pares"].get("RepNet (XZ3)")
            if c1 and c1.get("lo") is not None:
                itens.append(("(R3) A a frente de v1 (limite inferior > 0)", c1["lo"] > 0, f"{c1['d']:+.2f} [{c1['lo']:+.2f}]"))
            if cr and cp and cr.get("lo") is not None and cp.get("lo") is not None:
                itens.append(("(R4) A a frente de ResNet-tiny E RepNet", cr["lo"] > 0 and cp["lo"] > 0, f"{cr['d']:+.2f} [{cr['lo']:+.2f}]; {cp['d']:+.2f} [{cp['lo']:+.2f}]"))
            if ec:
                itens.append(("(R5a) A acima do ECN (91,84; 1 seed; indicativo)", G["acc"] > ec["acc"], f"{G['acc']:.2f} contra {ec['acc']:.2f}"))
                itens.append(("(R5b) A dentro de 0,5 ponto do ECN (>= 91,34)", G["acc"] >= ec["acc"] - 0.5, f"{G['acc']:.2f}"))
            if v1c:
                itens.append(("(R6a) tempo de A <= 1,5 x o de v1 (XZ3)", G["min"] <= 1.5 * v1c["min"], f"{G['min']:.2f} contra {v1c['min']:.2f} min"))
            if rt:
                itens.append(("(R6b) tempo de A <= o do ResNet-tiny (XZ3)", G["min"] <= rt["min"], f"{G['min']:.2f} contra {rt['min']:.2f} min"))
else:
    print("  (XZ1 ainda sem selecao: rode a selecao com run_experiments._xz_select('117'); ela e gravada ao iniciar XZ2)")

print("\n######## 5 mil (CIFAR-10, RTX 5060) ########")
s5 = lerjson("xz_selecao_5k_5060.json")
if s5 and s5["tabela"]:
    print(f"  triagem XZ5 (25 epocas; so validacao): {len(s5['tabela'])} desenhos com 3 seeds; selecao = {s5['sel']} (referencia v65)")
    top(s5["tabela"], "65")
    itens.append(("(R8a) existe candidato 5 mil com validacao >= v65 + 0,30", s5["sel"] is not None, str(s5["sel"])))
    out["5k"] = {"selecao": s5, "confirmacao": {}}
    drt, drp = grp(sel("XU3", "resnettiny_S5")), grp(sel("XU3", "repnet_S5"))
    best = s5["sel"] if s5["sel"] is not None else 65
    for v in sorted({65, best}):
        G = grp(sel("XZ6", f"pls{v}_E200"))
        if not G:
            continue
        print(f"  --- v{v}: n={G['n']} {G['params']:,} par. | teste {G['acc']:.2f} (SD {G['sd']:.2f}) | {G['min']:.2f} min")
        rec = {"variante": v, "n": G["n"], "acc": G["acc"], "sd": G["sd"], "min": G["min"], "pares": {}}
        for lab, o in (("ResNet-tiny S5 (XU3)", drt), ("RepNet S5 (XU3)", drp)):
            r = show(lab, G, o)
            if r:
                rec["pares"][lab] = r
        out["5k"]["confirmacao"][str(v)] = rec
        if v == best and G["n"] >= 3:
            a, b = rec["pares"].get("ResNet-tiny S5 (XU3)"), rec["pares"].get("RepNet S5 (XU3)")
            if a and b and a.get("lo") is not None and b.get("lo") is not None:
                itens.append(("(R8b) 5 mil: PLS (selecionada ou v65) a frente de ResNet-tiny E RepNet", a["lo"] > 0 and b["lo"] > 0, f"v{v}: {a['d']:+.2f} [{a['lo']:+.2f}]; {b['d']:+.2f} [{b['lo']:+.2f}]"))
else:
    print("  (XZ5 ainda sem selecao)")
print("\nPLACAR DAS PREVISOES (30.96, R1 a R8; R7 = dominancia, ver analyze_xz_pareto.py 5060):")
for i, o, v in itens:
    print(f"  {'OK    ' if o else 'FALHOU'} {i}: {v}")
out["itens"] = [{"item": i, "ok": bool(o), "valor": v} for i, o, v in itens]
(C.RESULTS / "public" / "analysis_xz_5060.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
print("\ntersimpan results/public/analysis_xz_5060.json")
