# -*- coding: utf-8 -*-
"""Analise XH (README 30.104; regras de selecao/claim e previsoes H1 a H8 gravadas ANTES dos dados), RTX 5060, CIFAR-10.
XH1: triagem de configuracoes de treino na v2028 (seeds 3 a 5; selecao SO por validacao; referencia XZ2 'pls2028_E200'). XH2: confirmacao (seeds 6 a 8, uso unico do teste) das configuracoes selecionadas + R0E200.
XH3: triagem de 24 arquiteturas 'ir' (2201 a 2224) + v2028, 25 epocas, seeds 0 a 2. XH4: confirmacao da arquitetura selecionada + v2028 (seeds 6 a 8). XH5: combinacao (seeds 9 a 11).
Selecoes: results/public/xh_selecao_cfg.json e xh_selecao_arq.json (escritas por run_experiments._xh_select_* ao iniciar XH2/XH4/XH5; se faltarem, este script chama a mesma funcao para as recalcular a partir dos dados).
Classe: 'unggul' (limite inferior do IC95 Welch > 0), 'kalah' (limite superior < 0), senao 'seri'. Saida: results/public/analysis_xh.json. Uso: python analyze_xh.py"""
from __future__ import annotations

import json
import math
import statistics as st

import analyze_q1 as q
import common as C

rows = [r for r in q.load() if "5060" in r.get("gpu", "") and r["dataset"] == "cifar10"]
PUB = C.RESULTS / "public"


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
        w = q.welch([math.log(x) for x in o["mins"]], [math.log(x) for x in p["mins"]])
        c.update({"razao_tempo": math.exp(w[0]), "rt_lo": math.exp(w[1]), "rt_hi": math.exp(w[2])})
    return c


def show(nome, p, o, tempo=False):
    if not o:
        print(f"  contra {nome:44s} (sem dados)")
        return None
    c = cmp(p, o, tempo)
    if not c:
        print(f"  contra {nome:44s} n={o['n']} | {o['acc']:.2f} | dif {p['acc'] - o['acc']:+.2f} (n insuficiente; so indicativo)")
        return {"n": o["n"], "acc": o["acc"], "d": p["acc"] - o["acc"], "lo": None}
    tx = f" | tempo outro/este {c['razao_tempo']:.2f}x [{c['rt_lo']:.2f}, {c['rt_hi']:.2f}] ({p['min']:.1f} contra {o['min']:.1f} min)" if tempo else ""
    print(f"  contra {nome:44s} n={o['n']} | {o['acc']:.2f} (SD {o['sd']:.2f}) | dif {c['d']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}] {c['classe']}{tx}")
    return {**{k: o[k] for k in ("n", "acc", "sd", "min")}, **c}


def lerjson(nome):
    f = PUB / nome
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def selecoes():
    """Recalcula as selecoes a partir dos dados com as MESMAS funcoes de run_experiments (regra de 30.104); se a importacao falhar, le os json gravados."""
    sc = sa = None
    try:
        import run_experiments as R
        sc, sa = R._xh_select_cfg(), R._xh_select_arq()
    except Exception as e:  # noqa: BLE001
        print("  (nao foi possivel recalcular as selecoes:", repr(e)[:120], "; lendo os json)")
        sc, sa = lerjson("xh_selecao_cfg.json"), lerjson("xh_selecao_arq.json")
    return sc, sa


itens, out = [], {}
sc, sa = selecoes()
ecn = g({**sel("XT", "ecn_b5_32_78_c117450_E200", {0}), **sel("XY4", "ecn_b5_32_78_c117450_E200", {1, 2})})
ecnr = g(sel("XV7", "ecn_b5_32_78_KD150_cutmix_50k"))
rtn = g(sel("XZ3", "resnettiny_c117450_E200", {3, 4, 5}))
rep = g(sel("XZ3", "repnet_c117450_E200", {3, 4, 5}))
rtr = g(sel("XK", "resnettiny_KD150_cutmix_50k", {0, 1, 2}))
v2028_xy1 = g(sel("XY1", "pls2028_KD150_cutmix_50k"))

print("######## XH1: triagem de configuracoes de treino na v2028 (validacao; seeds 3 a 5; teste mostrado so como informacao) ########")
ref = sc["ref"] if sc else None
if ref:
    print(f"  referencia R0 200 epocas (XZ2): validacao {ref['val']:.2f} | {ref['ept']:.2f} s/epoca (n={ref['n']})")
out["xh1"] = {"ref": ref, "tabela": {}}
for nome in ("R0E400", "ls01", "ema", "cutmix", "kd", "kdcutmix"):
    rs = [r for r in rows if r["stage"] == "XH1" and r["tag"] == f"pls2028_{nome}"]
    if not rs:
        print(f"  {nome:9s} (sem run)")
        continue
    v = st.mean(r["val_acc"] for r in rs)
    t = st.mean(r["test_acc"] for r in rs)
    ept = st.mean(r["epoch_time_median_s"] for r in rs)
    mins = st.mean(r["train_time_s"] for r in rs) / 60
    ok = ref and len(rs) >= 3 and v >= ref["val"] + 0.30
    out["xh1"]["tabela"][nome] = {"n": len(rs), "val": v, "teste_info": t, "ept": ept, "min": mins, "elegivel": bool(ok)}
    print(f"  {nome:9s} n={len(rs)} | validacao {v:.2f} ({v - ref['val']:+.2f} contra ref) | teste (info) {t:.2f} | {ept:.2f} s/epoca | {mins:.1f} min | {'ELEGIVEL' if ok else '-'}")
if sc:
    print(f"  SELECAO (so validacao; ganho minimo 0,30): livre = {sc['livre']} | qualquer = {sc['qualquer']}")
    out["xh1"]["selecao"] = {"livre": sc["livre"], "qualquer": sc["qualquer"]}
    if len(sc["tabela"]) == 6:
        itens.append(("(H1) >= 1 configuracao elegivel no XH1", any(x["elegivel"] for x in out["xh1"]["tabela"].values()), str({k: round(v["val"] - ref["val"], 2) for k, v in out["xh1"]["tabela"].items()})))
        itens.append(("(H2a) selecao 'qualquer' em {kd, kdcutmix}", sc["qualquer"] in ("kd", "kdcutmix"), str(sc["qualquer"])))
        itens.append(("(H2b) selecao 'livre' = R0E400", sc["livre"] == "R0E400", str(sc["livre"])))

print("\n######## XH2: confirmacao das configuracoes selecionadas (seeds 6 a 8; teste) ########")
base2 = g(sel("XH2", "pls2028_R0E200"))
out["xh2"] = {}
if base2:
    print(f"  v2028 R0E200 (referencia, XH2): n={base2['n']} {base2['params']:,} par. | {base2['acc']:.2f} (SD {base2['sd']:.2f}) | {base2['min']:.2f} min")
    out["xh2"]["R0E200"] = {k: base2[k] for k in ("n", "acc", "sd", "min", "params")}
    nomes = sorted({x for x in ((sc or {}).get("livre"), (sc or {}).get("qualquer")) if x})
    for nome in nomes:
        G = g(sel("XH2", f"pls2028_{nome}"))
        if not G:
            print(f"  {nome}: sem run")
            continue
        print(f"  --- {nome}: n={G['n']} | teste {G['acc']:.2f} (SD {G['sd']:.2f}) | {G['min']:.2f} min")
        rec = {k: G[k] for k in ("n", "acc", "sd", "min")}
        rec["pares"] = {}
        for lab, o, tp in (("v2028 R0E200 (XH2, mesma maquina)", base2, True), ("ResNet-tiny R0 (XZ3, seeds 3-5)", rtn, False), ("RepNet R0 (XZ3, seeds 3-5)", rep, False), (f"ECN R0 (n={ecn['n'] if ecn else 0}; XT + XY4)", ecn, False),
                           ("ECN + resep (XV7; 1 seed; 50k imagens)", ecnr, False), ("ResNet-tiny + resep (XK; 50k imagens)", rtr, False)):
            r = show(lab, G, o, tp)
            if r:
                rec["pares"][lab] = r
        out["xh2"][nome] = rec
        if nome == (sc or {}).get("qualquer") and G["n"] >= 3 and base2["n"] >= 3:
            c0 = rec["pares"].get("v2028 R0E200 (XH2, mesma maquina)")
            itens.append(("(H3) selecao 'qualquer' unggul sobre R0E200 (teste)", bool(c0 and c0["classe"] == "unggul"), f"{c0['d']:+.2f} [{c0['lo']:+.2f}]" if c0 else "-"))
            itens += [("(H4a) media teste 'qualquer' >= 92,0", G["acc"] >= 92.0, f"{G['acc']:.2f}"), ("(H4b) >= 92,5", G["acc"] >= 92.5, f"{G['acc']:.2f}")]
            ce = next((v for k, v in rec["pares"].items() if k.startswith("ECN R0")), None)
            if ce and ce.get("lo") is not None and ecn["n"] >= 3:
                itens += [("(H5a) 'qualquer' unggul sobre ECN R0 (n = 3)", ce["classe"] == "unggul", f"{ce['d']:+.2f} [{ce['lo']:+.2f}, {ce['hi']:+.2f}]"), ("(H5b) 'qualquer' kalah para ECN R0", ce["classe"] == "kalah", ce["classe"])]
else:
    print("  (XH2 sem run: ou nao terminou ou nenhuma configuracao foi selecionada)")

print("\n######## XH3: triagem de arquitetura (validacao; 25 epocas; seeds 0 a 2) ########")
if sa and sa["tabela"]:
    tab = sa["tabela"]
    ref3 = tab.get("2028")
    for k, x in sorted(tab.items(), key=lambda kv: -kv[1]["val"])[:10]:
        rt = f" | tempo/epoca {x['ept'] / ref3['ept']:.2f}x de v2028" if ref3 else ""
        print(f"    v{k}: validacao {x['val']:.2f} ({x['val'] - ref3['val']:+.2f}; {x['params']:,} par.){rt}" if ref3 else f"    v{k}: validacao {x['val']:.2f}")
    print(f"  SELECAO (validacao >= v2028 + 0,30; tempo/epoca <= 1,5x): {sa['sel']} ({len(tab)} desenhos com 3 seeds)")
    out["xh3"] = {"selecao": sa["sel"], "n_desenhos": len(tab), "top": {k: tab[k] for k in sorted(tab, key=lambda k: -tab[k]["val"])[:10]}}
    if len(tab) == 25:
        itens.append(("(H6a) >= 1 arquitetura elegivel no XH3", sa["sel"] is not None, str(sa["sel"])))
else:
    print("  (XH3 sem selecao)")

print("\n######## XH4: confirmacao da arquitetura selecionada (seeds 6 a 8; teste) ########")
if sa and sa.get("sel"):
    v = sa["sel"]
    A, B = g(sel("XH4", f"pls{v}_R0E200")), g(sel("XH4", "pls2028_R0E200"))
    if A and B:
        print(f"  v{v}: n={A['n']} {A['params']:,} par. | {A['acc']:.2f} (SD {A['sd']:.2f}) | {A['min']:.2f} min")
        rec = {"variante": v, **{k: A[k] for k in ("n", "acc", "sd", "min", "params")}, "pares": {}}
        for lab, o, tp in (("v2028 R0E200 (XH4, mesma maquina)", B, True), ("ResNet-tiny R0 (XZ3)", rtn, False), ("RepNet R0 (XZ3)", rep, False), (f"ECN R0 (n={ecn['n'] if ecn else 0})", ecn, False)):
            r = show(lab, A, o, tp)
            if r:
                rec["pares"][lab] = r
        out["xh4"] = rec
        c0 = rec["pares"].get("v2028 R0E200 (XH4, mesma maquina)")
        if A["n"] >= 3 and B["n"] >= 3 and c0:
            itens.append(("(H6b) arquitetura selecionada unggul sobre v2028 (teste, XH4)", c0["classe"] == "unggul", f"{c0['d']:+.2f} [{c0['lo']:+.2f}]"))
    else:
        print("  (XH4 ainda sem dados)")
else:
    print("  (sem arquitetura selecionada ou XH3 incompleto)")

print("\n######## XH5: combinacao (seeds 9 a 11; teste) ########")
cfg5 = (sc or {}).get("qualquer") or (sc or {}).get("livre")
x5 = [r for r in rows if r["stage"] == "XH5"]
if x5 and sa and sa.get("sel") and cfg5:
    v = sa["sel"]
    arms = {"v2028 R0E200": g(sel("XH5", "pls2028_R0E200")), f"v2028 + {cfg5}": g(sel("XH5", f"pls2028_{cfg5}")), f"v{v} + {cfg5}": g(sel("XH5", f"pls{v}_{cfg5}"))}
    for k, G in arms.items():
        print(f"  {k:24s} " + (f"n={G['n']} | {G['acc']:.2f} (SD {G['sd']:.2f}) | {G['min']:.1f} min" if G else "(sem dados)"))
    out["xh5"] = {k: ({kk: G[kk] for kk in ("n", "acc", "sd", "min")} if G else None) for k, G in arms.items()}
    comb = arms[f"v{v} + {cfg5}"]
    if comb:
        for lab, o in (("v2028 R0E200", arms["v2028 R0E200"]), (f"v2028 + {cfg5}", arms[f"v2028 + {cfg5}"]), (f"ECN R0 (n={ecn['n'] if ecn else 0})", ecn), ("ECN + resep (XV7; 1 seed)", ecnr)):
            show(lab, comb, o, False)
if sc and sa and len(sc["tabela"]) == 6 and len(sa["tabela"]) == 25:
    itens.append(("(H7) XH5 executado (arquitetura E configuracao selecionadas)", bool(x5), f"{len(x5)} run"))
cands = []
for k, v in out.get("xh2", {}).items():
    if isinstance(v, dict) and "acc" in v and k != "R0E200":
        cands.append((f"cfg {k}", v["acc"]))
if "xh4" in out:
    cands.append((f"arq v{out['xh4']['variante']}", out["xh4"]["acc"]))
for k, v in out.get("xh5", {}).items():
    if v and ("+" in k):
        cands.append((k, v["acc"]))
if ecn and cands:
    melhor = max(cands, key=lambda c: c[1])
    itens.append(("(H8) alguma variante XH com media de teste >= media do ECN R0", melhor[1] >= ecn["acc"], f"melhor {melhor[0]} {melhor[1]:.2f} contra ECN {ecn['acc']:.2f}"))

print("\nPLACAR DAS PREVISOES (30.104; so itens com dados):")
for i, o, v in itens:
    print(f"  {'OK    ' if o else 'FALHOU'} {i}: {v}")
(PUB / "analysis_xh.json").write_text(json.dumps({**out, "itens": [{"item": i, "ok": bool(o), "valor": v} for i, o, v in itens]}, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
print("\ntersimpan results/public/analysis_xh.json")
