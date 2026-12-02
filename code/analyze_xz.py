# -*- coding: utf-8 -*-
"""Analise do XZ (README 30.93; regras e previsoes Z1 a Z12 gravadas ANTES dos dados), GTX 1650 (fp32). Le results/pc1650/runs_XZ*.jsonl (copiados do PC) e results/public/xz_selecao_*_1650.json.
Parte A: 117 mil (XZ1 triagem; XZ2 confirmacao seeds 3 a 5; XZ3 v1 seeds 3 a 5; controles GTX: ResNet-tiny, RepNet, ECN de G1/QB/XE n = 3). Parte B: 5 mil (XZ5, XZ6). Parte C: replicacao dos vencedores do XV (XZ7).
Para cada par: diferenca de acuracia (PLS - par) com intervalo de Welch 95 %; razao de tempo (par / PLS) com intervalo de Welch 95 % no log; classe: a frente (limite inferior > 0), atras (limite superior < 0), empate.
Saida: results/public/analysis_xz.json. Uso: python analyze_xz.py"""
from __future__ import annotations

import json
import math
import statistics as st

import analyze_q1 as q
import common as C

import glob

# controles antigos da GTX (G1, QB, XE, XF...) vem do carregador comum; os run XZ da GTX sao lidos DIRETO de pc1650/runs_XZ*.jsonl (o carregador comum indexa por run_id, que e igual nas duas maquinas)
rows = [r for r in q.load() if "1650" in r.get("gpu", "") and not r["stage"].startswith("XZ")]
for _f in sorted(glob.glob(str(C.RESULTS / "pc1650" / "runs_XZ*.jsonl"))):
    rows += [json.loads(_l) for _l in open(_f, encoding="utf-8") if _l.strip()]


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


def show(nome, p, o):
    c = cmp(p, o)
    if not o:
        print(f"  contra {nome:30s} (sem dados)")
        return None
    if not c:
        print(f"  contra {nome:30s} n={o['n']} {o['params']:>7,} par. | {o['acc']:.2f} | (n insuficiente)")
        return None
    print(f"  contra {nome:30s} n={o['n']} {o['params']:>7,} par. | {o['acc']:.2f} (SD {o['sd']:.2f}) {o['min']:.1f} min | dif {c['d']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}] {c['classe']:9s} | tempo par/PLS {c['razao_tempo']:.2f}x [{c['rt_lo']:.2f}, {c['rt_hi']:.2f}]")
    return {**{k: o[k] for k in ("n", "params", "acc", "sd", "min")}, **c}


def lerjson(nome):
    f = C.RESULTS / "public" / nome
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def top_tabela(tab, ref_key, n=8):
    ref = tab.get(ref_key)
    out = sorted(tab.items(), key=lambda kv: -kv[1]["val"])[:n]
    for k, x in out:
        extra = f" | tempo/epoca {x['ept'] / ref['ept']:.2f}x de ref" if ref else ""
        print(f"    v{k}: validacao {x['val']:.2f} ({x['params']:,} par.){extra}")


itens = []
out = {}
print("\n######## PARTE A: 117 mil (CIFAR-10, GTX 1650) ########")
s117 = lerjson("xz_selecao_117_1650.json")
v1c = grp(sel("XZ3", "pls1_E200"))
v1xf = grp([r for r in rows if r["stage"] == "XF" and r["tag"].startswith("pls1_") and r["epochs"] == 200 and r["dataset"] == "cifar10"])
rt = grp([r for r in rows if r["dataset"] == "cifar10" and r["epochs"] == 200 and r["model"] == "resnettiny" and r["size"] == 19 and r["stage"] not in ("QS", "Q2s")])
rp = grp([r for r in rows if r["dataset"] == "cifar10" and r["epochs"] == 200 and r["model"] == "repnet" and r["size"] == 20 and r["stage"] not in ("QS", "Q2s")])
ec = grp([r for r in rows if r["dataset"] == "cifar10" and r["epochs"] == 200 and r["model"] == "ecn" and r["size"] == 32 and list(r["blocks"]) == [5, 7, 8]])
if s117 and s117["tabela"]:
    print(f"  triagem XZ1 (25 epocas; so validacao): {len(s117['tabela'])} desenhos com 3 seeds; selecao A = {s117['selA']}, B = {s117['selB']}")
    top_tabela(s117["tabela"], "1")
    out["A"] = {"selecao": s117, "confirmacao": {}}
    itens.append(("(Z1) selecao A nao vazia (validacao >= v1 + 0,30)", s117["selA"] is not None, str(s117["selA"])))
    itens.append(("(Z7) selecao B nao vazia", s117["selB"] is not None, str(s117["selB"])))
    for nome, v in (("A", s117["selA"]), ("B", s117["selB"])):
        if v is None:
            continue
        G = grp(sel("XZ2", f"pls{v}_E200"))
        if not G:
            print(f"  selecao {nome} = v{v}: confirmacao (XZ2) ainda sem dados")
            continue
        print(f"  --- selecao {nome} = v{v}: n={G['n']} {G['params']:,} par. | teste {G['acc']:.2f} (SD {G['sd']:.2f}) | {G['min']:.1f} min")
        rec = {"variante": v, "n": G["n"], "acc": G["acc"], "sd": G["sd"], "min": G["min"], "params": G["params"], "pares": {}}
        for lab, o in (("v1 seeds 3-5 (XZ3, mesmo estado)", v1c), ("v1 seeds 0-2 (XF)", v1xf), ("ResNet-tiny (G1/QB)", rt), ("RepNet (G1/QB)", rp), ("ECN b5 32/7/8 (G1/XE)", ec)):
            r = show(lab, G, o)
            if r:
                rec["pares"][lab] = r
        out["A"]["confirmacao"][nome] = rec
        if nome == "A" and G["n"] >= 3:
            itens.append(("(Z2) A: acuracia media 200 epocas >= 91,5", G["acc"] >= 91.5, f"{G['acc']:.2f}"))
            c1 = rec["pares"].get("v1 seeds 3-5 (XZ3, mesmo estado)")
            if c1:
                itens.append(("(Z3) A a frente de v1 (seeds 3-5; limite inferior > 0)", c1["lo"] > 0, f"{c1['d']:+.2f} [{c1['lo']:+.2f}]"))
            cr, cp, ce = rec["pares"].get("ResNet-tiny (G1/QB)"), rec["pares"].get("RepNet (G1/QB)"), rec["pares"].get("ECN b5 32/7/8 (G1/XE)")
            if cr and cp:
                itens.append(("(Z4) A a frente de ResNet-tiny E RepNet", cr["lo"] > 0 and cp["lo"] > 0, f"ResNet-tiny {cr['d']:+.2f} [{cr['lo']:+.2f}]; RepNet {cp['d']:+.2f} [{cp['lo']:+.2f}]"))
            if ce:
                itens.append(("(Z5a) A a frente do ECN (limite inferior > 0)", ce["lo"] > 0, f"{ce['d']:+.2f} [{ce['lo']:+.2f}, {ce['hi']:+.2f}]"))
                itens.append(("(Z5b) A dentro de 0,5 ponto do ECN (media >= 91,51)", G["acc"] >= ec["acc"] - 0.5, f"{G['acc']:.2f} contra ECN {ec['acc']:.2f}"))
            if v1c:
                itens.append(("(Z6a) tempo de treino de A <= 1,5 x o de v1 (XZ3)", G["min"] <= 1.5 * v1c["min"], f"{G['min']:.1f} contra {v1c['min']:.1f} min"))
            if rt:
                itens.append(("(Z6b) tempo de treino de A <= o do ResNet-tiny GTX", G["min"] <= rt["min"], f"{G['min']:.1f} contra {rt['min']:.1f} min"))
else:
    print("  (XZ1 ainda sem selecao)")

print("\n######## PARTE B: 5 mil (CIFAR-10, GTX 1650) ########")
s5 = lerjson("xz_selecao_5k_1650.json")
if s5 and s5["tabela"]:
    print(f"  triagem XZ5 (25 epocas; so validacao): {len(s5['tabela'])} desenhos com 3 seeds; selecao = {s5['sel']} (referencia v65)")
    top_tabela(s5["tabela"], "65")
    itens.append(("(Z8) existe candidato 5 mil com validacao >= v65 + 0,30", s5["sel"] is not None, str(s5["sel"])))
    out["5k"] = {"selecao": s5, "confirmacao": {}}
    drt = grp(sel("XZ6", "resnettiny_S5_E200"))
    drp = grp(sel("XZ6", "repnet_S5_E200"))
    best_v = s5["sel"] if s5["sel"] is not None else 65
    for v in sorted({65, best_v}):
        G = grp(sel("XZ6", f"pls{v}_E200"))
        if not G:
            continue
        print(f"  --- v{v}: n={G['n']} {G['params']:,} par. | teste {G['acc']:.2f} (SD {G['sd']:.2f}) | {G['min']:.2f} min")
        rec = {"variante": v, "n": G["n"], "acc": G["acc"], "sd": G["sd"], "min": G["min"], "pares": {}}
        for lab, o in (("ResNet-tiny S5", drt), ("RepNet S5", drp)):
            r = show(lab, G, o)
            if r:
                rec["pares"][lab] = r
        out["5k"]["confirmacao"][str(v)] = rec
        if v == best_v and G["n"] >= 3:
            a, b = rec["pares"].get("ResNet-tiny S5"), rec["pares"].get("RepNet S5")
            if a and b:
                itens.append(("(Z9a) 5 mil: PLS (selecionada ou v65) a frente de ResNet-tiny E RepNet", a["lo"] > 0 and b["lo"] > 0, f"v{v}: {a['d']:+.2f} [{a['lo']:+.2f}]; {b['d']:+.2f} [{b['lo']:+.2f}]"))
            itens.append(("(Z9b) 5 mil: acuracia >= 78,0", G["acc"] >= 78.0, f"{G['acc']:.2f}"))
            itens.append(("(Z9c) 5 mil: acuracia >= 80,0", G["acc"] >= 80.0, f"{G['acc']:.2f}"))
else:
    print("  (XZ5 ainda sem selecao)")

print("\n######## PARTE C: replicacao dos vencedores do XV na GTX 1650 (XZ7) ########")
c7 = {}
for slot, pls_tag, dens in (("10 mil", "pls1015_S10_E200", (("ResNet-tiny 7.900", "resnettiny_S10_E200"), ("RepNet 7.390", "repnet_S10_E200"), ("ResNet-tiny 11.266", "resnettiny_S10up_E200"), ("RepNet 10.540", "repnet_S10up_E200"))),
                            ("15 mil", "pls1114_S15_E200", (("ResNet-tiny 15.228", "resnettiny_S15_E200"), ("RepNet 14.248", "repnet_S15_E200")))):
    P = grp(sel("XZ7", pls_tag))
    if not P:
        print(f"  {slot}: sem dados")
        continue
    print(f"  --- {slot}: {pls_tag}: n={P['n']} {P['params']:,} par. | teste {P['acc']:.2f} (SD {P['sd']:.2f}) | {P['min']:.1f} min")
    rec = {"n": P["n"], "acc": P["acc"], "sd": P["sd"], "min": P["min"], "pares": {}}
    for lab, tag in dens:
        r = show(lab, P, grp(sel("XZ7", tag)))
        if r:
            rec["pares"][lab] = r
    c7[slot] = rec
    if P["n"] >= 3 and len(rec["pares"]) == len(dens):
        std = [rec["pares"][d[0]] for d in dens[:2]]
        if slot == "10 mil":
            itens.append(("(Z10a) 10 mil: v1015 a frente de ResNet-tiny E RepNet padrao", all(x["lo"] > 0 for x in std), "; ".join(f"{x['d']:+.2f} [{x['lo']:+.2f}]" for x in std)))
            itens.append(("(Z10b) 10 mil: v1015 a frente tambem das duas padroes maiores", all(rec["pares"][d[0]]["lo"] > 0 for d in dens), "; ".join(f"{rec['pares'][d[0]]['d']:+.2f} [{rec['pares'][d[0]]['lo']:+.2f}]" for d in dens[2:])))
        else:
            itens.append(("(Z11) 15 mil: v1114 a frente de ResNet-tiny E RepNet", all(x["lo"] > 0 for x in std), "; ".join(f"{x['d']:+.2f} [{x['lo']:+.2f}]" for x in std)))
            itens.append(("(Z12) 15 mil: tempo ResNet-tiny / PLS >= 1,0 (PLS nao mais lento)", rec["pares"]["ResNet-tiny 15.228"]["razao_tempo"] >= 1.0, f"{rec['pares']['ResNet-tiny 15.228']['razao_tempo']:.2f}"))
out["xz7"] = c7
print("\nPLACAR DAS PREVISOES (30.93; so itens com dados):")
for i, o, v in itens:
    print(f"  {'OK    ' if o else 'FALHOU'} {i}: {v}")
out["itens"] = [{"item": i, "ok": bool(o), "valor": v} for i, o, v in itens]
(C.RESULTS / "public" / "analysis_xz.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
print("\ntersimpan results/public/analysis_xz.json")
