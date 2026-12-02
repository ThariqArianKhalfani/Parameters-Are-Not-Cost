# -*- coding: utf-8 -*-
"""Analise XA (README 30.124; regras e previsoes A1 a A11 gravadas ANTES dos dados).
PARTE A (GTX 1650, fp32; XA1, seeds 3 a 5, 200 epocas, R0): PLS-Net de profundidade variavel (v2501 anytime com 6 iteracoes; v2503 Lite anytime) contra o CONTROLE v2502 (mesmo desenho, 6 iteracoes fixas), v2028 (3 iteracoes fixas; XZ2),
ResNet-8 (XA1), ResNet-tiny e RepNet (G1/QB) e ECN. Acuracia de teste em cada profundidade k = 1..6 do MESMO modelo treinado (todas reportadas; nenhuma escolhida). Custo por profundidade: results/depth_profile_1650.json (mesma sessao).
PARTE B (laptop RTX 5060; XA2): receita final em ResNet-8, v2309 e v2308 (seeds 0 a 2). Classe: 'unggul' (limite inferior do IC95 Welch > 0), 'kalah' (limite superior < 0), senao 'seri'.
Saida: results/public/analysis_xa.json. Uso: python analyze_xa.py"""
from __future__ import annotations

import glob
import json
import math
import statistics as st

import analyze_q1 as q
import common as C

PUB = C.RESULTS / "public"
base = q.load()
g1650 = [r for r in base if "1650" in r.get("gpu", "") and not r["stage"].startswith(("XZ", "XA"))]
for f in sorted(glob.glob(str(C.RESULTS / "pc1650" / "runs_X[ZA]*.jsonl"))):
    g1650 += [json.loads(line) for line in open(f, encoding="utf-8") if line.strip()]
l5060 = [r for r in base if "5060" in r.get("gpu", "") and r["dataset"] == "cifar10"]


def sel(rows, stage, tag, seeds=None):
    return [r for r in rows if r["stage"] == stage and r["tag"] == tag and r["dataset"] == "cifar10" and (seeds is None or r["seed"] in seeds)]


def grp(rs, key=None):
    if not rs:
        return None
    a = [(key(r) if key else r["test_acc"]) for r in rs]
    return {"n": len(rs), "acc": st.mean(a), "sd": st.stdev(a) if len(a) > 1 else 0.0, "accs": a, "min": st.mean(r["train_time_s"] for r in rs) / 60, "mins": [r["train_time_s"] / 60 for r in rs]}


def cmp(p, o):
    if not p or not o or p["n"] < 2 or o["n"] < 2:
        return None
    d, lo, hi = q.welch(p["accs"], o["accs"])[:3]
    return {"d": d, "lo": lo, "hi": hi, "classe": "unggul" if lo > 0 else ("kalah" if hi < 0 else "seri")}


def linha(nome, p, o):
    c = cmp(p, o)
    if not o:
        print(f"    contra {nome:28s} (sem dados)")
    elif not c:
        print(f"    contra {nome:28s} n={o['n']} {o['acc']:.2f} | dif {p['acc'] - o['acc']:+.2f} (n insuficiente)")
    else:
        print(f"    contra {nome:28s} n={o['n']} {o['acc']:.2f} (SD {o['sd']:.2f}) | dif {c['d']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}] {c['classe']}")
    return c


itens, out = [], {}
print("######## PARTE A: profundidade variavel (XA1; GTX 1650; seeds 3 a 5; 200 epocas; teste) ########")
x = {v: sel(g1650, "XA1", f"pls{v}_E200") for v in (2501, 2503, 2502)}
r8 = grp(sel(g1650, "XA1", "resnet8_c117450_E200"))
v28 = grp(sel(g1650, "XZ2", "pls2028_E200"))
rt = grp([r for r in g1650 if r["dataset"] == "cifar10" and r["epochs"] == 200 and r["model"] == "resnettiny" and r["size"] == 19 and r["stage"] not in ("QS", "Q2s")])
rp = grp([r for r in g1650 if r["dataset"] == "cifar10" and r["epochs"] == 200 and r["model"] == "repnet" and r["size"] == 20 and r["stage"] not in ("QS", "Q2s")])
ec = grp([r for r in g1650 if r["dataset"] == "cifar10" and r["epochs"] == 200 and r["model"] == "ecn" and r["size"] == 32 and list(r["blocks"]) == [5, 7, 8]])
perf = json.loads((C.RESULTS / "depth_profile_1650.json").read_text(encoding="utf-8"))["perfil"] if (C.RESULTS / "depth_profile_1650.json").exists() else None
out["A"] = {}
curva = {}
for v, nome in ((2501, "v2501 (anytime 6; 111.366 par.)"), (2503, "v2503 (Lite anytime 6; 69.130 par.)")):
    rs = [r for r in x[v] if r.get("depth_acc")]
    if not rs:
        print(f"  {nome}: sem run")
        continue
    print(f"  {nome}: n={len(rs)} | tempo {st.mean(r['train_time_s'] for r in rs) / 60:.1f} min")
    curva[v] = {}
    for k in range(1, 7):
        G = grp(rs, key=lambda r, k=k: r["depth_acc"][str(k)]["test"])
        curva[v][k] = G
        extra = ""
        if perf and f"v{v} " in " ".join(perf):
            chave = next(c for c in perf if c.startswith(f"v{v} "))
            pk = perf[chave][str(k)]
            extra = f" | MACs {pk['macs'] / 1e6:.1f} M | GPU {pk['gpu_eager_ms']:.2f} ms | CPU {pk['cpu1_ms']:.2f} ms"
        print(f"    k={k}: teste {G['acc']:.2f} (SD {G['sd']:.2f}){extra}")
    out["A"][str(v)] = {str(k): {"acc": G["acc"], "sd": G["sd"], "n": G["n"]} for k, G in curva[v].items()}
ctrl = grp(x[2502])
a501 = grp([r for r in x[2501] if r.get("depth_acc")], key=lambda r: r["test_acc"]) if x[2501] else None
print("  controles:")
if ctrl:
    print(f"    v2502 (6 iteracoes fixas): n={ctrl['n']} {ctrl['acc']:.2f} (SD {ctrl['sd']:.2f}) | {ctrl['min']:.1f} min")
if v28:
    print(f"    v2028 (3 fixas; XZ2): {v28['acc']:.2f} | {v28['min']:.1f} min")
if r8:
    print(f"    ResNet-8 (XA1): n={r8['n']} {r8['acc']:.2f} (SD {r8['sd']:.2f}) | {r8['min']:.1f} min")
if 2501 in curva and len(curva[2501][6]["accs"]) >= 3 and ctrl and ctrl["n"] >= 3 and v28:
    c = curva[2501]
    print("\n  comparacoes (v2501):")
    c3 = linha("v2028 (3 fixas)  em k=3", c[3], v28)
    c6 = linha("v2502 (6 fixas)  em k=6", c[6], ctrl)
    c6v = linha("v2028            em k=6", c[6], v28)
    linha("ResNet-tiny GTX    em k=6", c[6], rt)
    linha("RepNet GTX         em k=6", c[6], rp)
    ce = linha("ECN GTX           em k=6", c[6], ec)
    tt = st.mean(r["train_time_s"] for r in x[2501]) / ctrl["min"] / 60 if ctrl else None
    itens += [("(A1) v2501 em k=3 >= v2028 - 0,30 (sem perda no ponto antigo)", c[3]["acc"] >= v28["acc"] - 0.30, f"{c[3]['acc']:.2f} contra {v28['acc']:.2f}"),
              ("(A2) v2501 em k=6 >= v2502 (6 fixas) - 0,30", c[6]["acc"] >= ctrl["acc"] - 0.30, f"{c[6]['acc']:.2f} contra {ctrl['acc']:.2f}"),
              ("(A3a) v2501 em k=6 'unggul' sobre v2028", bool(c6v and c6v["classe"] == "unggul"), f"{c6v['d']:+.2f} [{c6v['lo']:+.2f}]" if c6v else "-"),
              ("(A3b) v2501 em k=6 >= v2028 + 0,30", c[6]["acc"] >= v28["acc"] + 0.30, f"{c[6]['acc']:.2f}"),
              ("(A4) tempo de treino anytime <= 0,85 x o das 6 fixas (mesmo modo eager)", tt is not None and tt <= 0.85, f"{tt:.2f}" if tt else "-"),
              ("(A6) acuracia nao decrescente de k=1 a k=3 em v2501", c[1]["acc"] <= c[2]["acc"] <= c[3]["acc"], f"{c[1]['acc']:.2f}, {c[2]['acc']:.2f}, {c[3]['acc']:.2f}"),
              ("(A8) v2501 em k=6 dentro de 0,5 do ECN GTX", bool(ec) and c[6]["acc"] >= ec["acc"] - 0.5, f"{c[6]['acc']:.2f} contra {ec['acc']:.2f}" if ec else "-")]
    rtc, rpc = cmp(c[6], rt), cmp(c[6], rp)
    if rtc and rpc:
        itens.append(("(A7) v2501 em k=6 'unggul' sobre ResNet-tiny E RepNet", rtc["classe"] == "unggul" and rpc["classe"] == "unggul", f"{rtc['d']:+.2f} [{rtc['lo']:+.2f}]; {rpc['d']:+.2f} [{rpc['lo']:+.2f}]"))
if 2503 in curva and r8 and len(curva[2503][2]["accs"]) >= 3 and perf:
    ch = next(c for c in perf if c.startswith("v2503 "))
    m8 = perf["ResNet-8"]["fixo"]["macs"]
    ok = curva[2503][2]["acc"] >= r8["acc"] - 0.30 and perf[ch]["2"]["macs"] <= m8
    print(f"\n  Lite anytime em k=2: {curva[2503][2]['acc']:.2f} contra ResNet-8 {r8['acc']:.2f}; MACs {perf[ch]['2']['macs'] / 1e6:.1f} M contra {m8 / 1e6:.1f} M")
    itens.append(("(A5) v2503 em k=2: acuracia >= ResNet-8 - 0,30 E MACs <= ResNet-8", ok, f"{curva[2503][2]['acc']:.2f} contra {r8['acc']:.2f}"))

print("\n######## PARTE B: receita final em ResNet-8 e nos Lite (XA2; laptop; seeds 0 a 2; 200 epocas) ########")
b8 = grp(sel(l5060, "XA2", "resnet8_KD150_cutmix_50k"))
lite = {v: grp(sel(l5060, "XA2", f"pls{v}_KD150_cutmix_50k")) for v in (2309, 2308)}
r0 = {"resnet8": grp(sel(l5060, "XM3", "resnet8_c117450_E200")), 2309: grp(sel(l5060, "XM3", "pls2309_E200")), 2308: grp(sel(l5060, "XM3", "pls2308_E200"))}
out["B"] = {}
if b8:
    print(f"  ResNet-8 + receita: n={b8['n']} {b8['acc']:.2f} (SD {b8['sd']:.2f}) | {b8['min']:.1f} min" + (f" | R0 (XM3, 45k imagens): {r0['resnet8']['acc']:.2f}; ganho {b8['acc'] - r0['resnet8']['acc']:+.2f} (inclui +11 % de dados)" if r0["resnet8"] else ""))
    out["B"]["resnet8"] = {"acc": b8["acc"], "sd": b8["sd"], "n": b8["n"], "min": b8["min"]}
    ganhos = {}
    for v, G in lite.items():
        if not G:
            continue
        print(f"  v{v} + receita: n={G['n']} {G['acc']:.2f} (SD {G['sd']:.2f}) | {G['min']:.1f} min" + (f" | R0 (XM3): {r0[v]['acc']:.2f}; ganho {G['acc'] - r0[v]['acc']:+.2f}" if r0[v] else ""))
        c = linha("ResNet-8 + receita", G, b8)
        out["B"][str(v)] = {"acc": G["acc"], "sd": G["sd"], "n": G["n"], "min": G["min"], "vs_resnet8": c}
        ganhos[v] = (G["acc"] - r0[v]["acc"]) if r0[v] else None
    if all(G and G["n"] >= 3 for G in lite.values()) and b8["n"] >= 3:
        melhor = max(lite, key=lambda v: lite[v]["acc"])
        cm = cmp(lite[melhor], b8)
        itens += [("(A9) melhor Lite + receita 'unggul' sobre ResNet-8 + receita", bool(cm and cm["classe"] == "unggul"), f"v{melhor} {cm['d']:+.2f} [{cm['lo']:+.2f}]" if cm else "-")]
        if r0["resnet8"]:
            itens.append(("(A10) ganho da receita no ResNet-8 < +0,5 (vs R0 XM3)", b8["acc"] - r0["resnet8"]["acc"] < 0.5, f"{b8['acc'] - r0['resnet8']['acc']:+.2f}"))
        if all(r0[v] for v in lite):
            itens.append(("(A11) ganho da receita nos Lite >= +0,8 (vs R0 XM3)", all(g is not None and g >= 0.8 for g in ganhos.values()), str({v: round(g, 2) for v, g in ganhos.items()})))
else:
    print("  (XA2 sem dados)")
print("\nPLACAR DAS PREVISOES (30.124; so itens com dados):")
for i, o, v in itens:
    print(f"  {'OK    ' if o else 'FALHOU'} {i}: {v}")
(PUB / "analysis_xa.json").write_text(json.dumps({**out, "itens": [{"item": i, "ok": bool(o), "valor": v} for i, o, v in itens]}, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
print("\ntersimpan results/public/analysis_xa.json")
