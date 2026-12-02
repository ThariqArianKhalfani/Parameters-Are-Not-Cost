# -*- coding: utf-8 -*-
"""Analise XL (README 30.109; regras de selecao, de dominancia e previsoes L1 a L8 gravadas ANTES dos dados), RTX 5060, CIFAR-10. Desenhos RAPIDOS (2401 a 2424: BN compartilhada dobravel + addcmul) dentro da caixa do ResNet-8; referencias 2316, 2304, 2309 de XM1.
PARTE A (25 epocas, estagio XL1, seeds 0 a 2, TODOS no mesmo estagio): sumbus val (validacao), ept (tempo por epoca), lat_gpu (eager, batch 1, fp32 NCHW), lat_cpu (1 thread), mem (pico de treino), macs; e, na variante de
7 sumbus, params. X domina R se nao e pior em nenhum sumbu (tolerancia 0,20 ponto de acuracia e 2 % nos custos) e e melhor em pelo menos um; variante estrita (tolerancia 0) tambem. O ECN vem do XZ8 (1 seed; outro estado de
maquina: so indicativo; sua margem de custo e grande). PARTE B (200 epocas, XL2, seeds 3 a 5, teste lido uma vez): promovidos contra o ResNet-8 (mesmo estagio), ResNet-tiny e RepNet (XZ3), ECN (XT + XY4).
Saida: results/public/analysis_xl.json. Uso: python analyze_xl.py"""
from __future__ import annotations

import json
import math
import statistics as st

import analyze_q1 as q
import common as C

rows = [r for r in q.load() if "5060" in r.get("gpu", "") and r["dataset"] == "cifar10"]
PUB = C.RESULTS / "public"
TOL_ACC, TOL_COST = 0.20, 0.02
AX6 = ("val", "ept", "lat_gpu", "lat_cpu", "mem", "macs")
AX7 = AX6 + ("params",)
RIVAIS = {"ResNet-tiny": ("resnettiny_c117450_E25", "resnettiny_c117450"), "RepNet": ("repnet_c117450_E25", "repnet_c117450"), "ResNet-8": ("resnet8_c117450_E25", "resnet8_c117450"),
          "MobileNetV3-small": ("mbv3small_c117450_E25", "mbv3small_c117450"), "MobileNetV2": ("mbv2_c117450_E25", "mbv2_c117450"), "ShuffleNetV2": ("shufflenetv2_c117450_E25", "shufflenetv2_c117450"),
          "GhostNet": ("ghostnet_c117450_E25", "ghostnet_c117450")}


def lerjson(f):
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


LAT = lerjson(C.RESULTS / "latency_xl_5060.json")


def lat(tag):
    e = LAT["entradas"].get(f"cifar10|{tag}") if LAT else None
    return (e["gpu"]["fp32|NCHW|eager"]["median_ms"], e["cpu"]["threads1"]["median_ms"]) if e else (None, None)


def agg(rs, lat_tag, min_seeds=3):
    if len({r["seed"] for r in rs}) < min_seeds:
        return None
    lg, lc = lat(lat_tag)
    return {"val": st.mean(r["val_acc"] for r in rs), "ept": st.mean(r["epoch_time_median_s"] for r in rs), "lat_gpu": lg, "lat_cpu": lc, "mem": st.mean(r["peak_mem_train_mib"] for r in rs),
            "macs": rs[0]["macs"], "params": rs[0]["params_deploy"], "n": len({r["seed"] for r in rs})}


def domina(x, r, axes, ta, tc):
    pior, melhor = [], []
    for a in axes:
        if x[a] is None or r[a] is None:
            return None, [], []
        if a == "val":
            if x[a] < r[a] - ta:
                pior.append(a)
            if x[a] >= r[a] + ta and (ta > 0 or x[a] > r[a]):
                melhor.append(a)
        else:
            if x[a] > r[a] * (1 + tc):
                pior.append(a)
            if x[a] <= r[a] * (1 - tc) and (tc > 0 or x[a] < r[a]):
                melhor.append(a)
    return (not pior and bool(melhor)), pior, melhor


def g(d):
    rs = [r for _, r in sorted(d.items())]
    if not rs:
        return None
    a = [r["test_acc"] for r in rs]
    return {"n": len(rs), "acc": st.mean(a), "sd": st.stdev(a) if len(a) > 1 else 0.0, "accs": a, "mins": [r["train_time_s"] / 60 for r in rs], "min": st.mean(r["train_time_s"] for r in rs) / 60, "params": rs[0]["params_deploy"]}


def sel(stage, tag, seeds=None):
    return {r["seed"]: r for r in rows if r["stage"] == stage and r["tag"] == tag and (seeds is None or r["seed"] in seeds)}


def cmp(p, o, tempo=False):
    if not p or not o or p["n"] < 2 or o["n"] < 2:
        return None
    d, lo, hi = q.welch(p["accs"], o["accs"])[:3]
    c = {"d": d, "lo": lo, "hi": hi, "classe": "unggul" if lo > 0 else ("kalah" if hi < 0 else "seri")}
    if tempo:
        w = q.welch([math.log(x) for x in o["mins"]], [math.log(x) for x in p["mins"]])
        c.update({"razao_tempo": math.exp(w[0]), "rt_lo": math.exp(w[1]), "rt_hi": math.exp(w[2])})
    return c


itens, out = [], {}
x1 = [r for r in rows if r["stage"] == "XL1"]
print(f"######## PARTE A: XL1 (25 epocas; {len(x1)} de 102 run; latencia: {'sim' if LAT else 'AINDA NAO MEDIDA'}) ########")
cand, riv = {}, {}
for v in (2316, 2304, 2309) + tuple(range(2401, 2425)):
    a = agg([r for r in x1 if r["tag"] == f"pls{v}_E25"], f"pls{v}")
    if a:
        cand[v] = a
for nome, (tag, lt) in RIVAIS.items():
    a = agg([r for r in x1 if r["tag"] == tag], lt)
    if a:
        riv[nome] = a
z8 = [r for r in rows if r["stage"] == "XZ8" and r["tag"] == "ecn_b5_32_78_c117450_E25"]
ecn25 = agg(z8, "ecn_b5_32_78", min_seeds=1)
if ecn25:
    riv["ECN (XZ8; indicativo)"] = ecn25
print(f"  desenhos com 3 seeds: {len([v for v in cand if v >= 2401])} de 24 | rivais com dados: {sorted(riv)}")
r8 = riv.get("ResNet-8")
if r8:
    top = sorted([(v, x) for v, x in cand.items() if v >= 2401], key=lambda kv: -kv[1]["val"])[:10]
    print(f"  ResNet-8: val {r8['val']:.2f} | {r8['ept']:.2f} s/ep | {r8['params']:,} par. | {r8['macs'] / 1e6:.1f} M MAC | mem {r8['mem']:.0f}")
    for v, x in top:
        print(f"    v{v}: val {x['val']:.2f} ({x['val'] - r8['val']:+.2f}) | {x['ept']:.2f} s/ep ({x['ept'] / r8['ept']:.2f}x) | {x['params']:,} par. | {x['macs'] / 1e6:.1f} M MAC | mem {x['mem']:.0f} | GPU {x['lat_gpu']} ms | CPU {x['lat_cpu']} ms")
sc = lerjson(PUB / "xl_selecao.json")
try:
    import run_experiments as R
    sc = R._xl_select()
except Exception as e:  # noqa: BLE001
    print("  (selecao: lendo json;", repr(e)[:80], ")")
if sc:
    print(f"  SELECAO (dominam o ResNet-8 nos 7 sumbus a 25 epocas): elegiveis {sc['elegiveis']} | promovidas {sc['promovidas']}")
    out["selecao"] = {"elegiveis": sc["elegiveis"], "promovidas": sc["promovidas"]}
    if sc["n_cand"] == 24 and r8:
        itens.append(("(L1) >= 1 desenho XL domina o ResNet-8 nos 7 sumbus (25 epocas)", bool(sc["elegiveis"]), str(sc["elegiveis"])))
        mn = min((x["lat_gpu"] for v, x in cand.items() if v >= 2401 and x["lat_gpu"] is not None), default=None)
        if mn is not None:
            itens.append(("(L2) latencia GPU minima entre os XL <= ResNet-8 + 2 %", mn <= r8["lat_gpu"] * 1.02, f"{mn:.2f} contra {r8['lat_gpu']:.2f} ms"))
            xm_min = 0.7713920176029205          # v2315 de XM1 (analysis_xm.json), valor gravado antes de XL
            itens.append(("(L5) latencia GPU minima XL < minima XM1 (0,77 ms)", mn < xm_min, f"{mn:.2f} contra {xm_min:.2f}"))
        best = max((x["val"] - r8["val"] for v, x in cand.items() if v >= 2401), default=0)
        itens.append(("(L8) melhor validacao XL >= ResNet-8 + 1,0", best >= 1.0, f"{best:+.2f}"))
dom_res = {}
if LAT and len(riv) >= 7 and r8:
    for v, x in cand.items():
        d6, d7, s6, s7 = [], [], [], []
        for nome, r in riv.items():
            if domina(x, r, AX6, TOL_ACC, TOL_COST)[0]:
                d6.append(nome)
            if domina(x, r, AX7, TOL_ACC, TOL_COST)[0]:
                d7.append(nome)
            if domina(x, r, AX6, 0, 0)[0]:
                s6.append(nome)
            if domina(x, r, AX7, 0, 0)[0]:
                s7.append(nome)
        dom_res[v] = {"d6": d6, "d7": d7, "estrito6": s6, "estrito7": s7}
    out["dominancia_25ep"] = {str(v): d for v, d in dom_res.items()}
    ordem = sorted([(v, d) for v, d in dom_res.items() if v >= 2401], key=lambda kv: (-len(kv[1]["d7"]), -cand[kv[0]]["val"]))
    print(f"\n  dominancia (25 epocas; tolerancia 0,20 ponto / 2 %): referencias XM1 (2316, 2304, 2309) dominam {[len(dom_res[r]['d7']) for r in (2316, 2304, 2309)]} dos {len(riv)} rivais (7 sumbus)")
    for v, d in ordem[:8]:
        print(f"    v{v}: 6 sumbus {len(d['d6'])}/{len(riv)} {d['d6']} | 7 sumbus {len(d['d7'])} | estrito7 {len(d['estrito7'])}")
    if ordem:
        v0 = ordem[0][0]
        print(f"  penghalang do melhor (v{v0}):")
        for nome, r in riv.items():
            ok, pior, mel = domina(cand[v0], r, AX7, TOL_ACC, TOL_COST)
            print(f"    {nome:24s} {'DOMINA' if ok else 'nao domina'} | pior em: {pior or '-'} | melhor em: {mel or '-'}")
        mx6 = max(len(d["d6"]) for v, d in dom_res.items() if v >= 2401)
        mx7 = max(len(d["d7"]) for v, d in dom_res.items() if v >= 2401)
        mx3 = max(len([n for n in d["d7"] if not n.startswith("ECN")]) for v, d in dom_res.items() if v >= 2401)
        itens += [("(L3) >= 1 desenho XL domina >= 3 dos 7 rivais nao-ECN (7 sumbus)", mx3 >= 3, f"max {mx3}"),
                  ("(L7a) algum desenho XL domina os 7 rivais nao-ECN", mx3 == 7, f"max {mx3}"),
                  ("(L7b) algum desenho XL domina o ECN (indicativo)", any(any(n.startswith("ECN") for n in d["d7"]) for v, d in dom_res.items() if v >= 2401), "ver tabela")]
else:
    print("  (dominancia: aguarda XL1 completo e a latencia XL)")

print("\n######## PARTE B: XL2 (200 epocas; seeds 3 a 5; teste) ########")
p8 = g(sel("XL2", "resnet8_c117450_E200"))
rtn, rep = g(sel("XZ3", "resnettiny_c117450_E200", {3, 4, 5})), g(sel("XZ3", "repnet_c117450_E200", {3, 4, 5}))
ecn = g({**sel("XT", "ecn_b5_32_78_c117450_E200", {0}), **sel("XY4", "ecn_b5_32_78_c117450_E200", {1, 2})})
out["xl2"] = {}
if p8:
    print(f"  ResNet-8 (XL2): n={p8['n']} {p8['params']:,} par. | {p8['acc']:.2f} (SD {p8['sd']:.2f}) | {p8['min']:.2f} min")
    for v in (sc["promovidas"] if sc else []):
        G = g(sel("XL2", f"pls{v}_E200"))
        if not G:
            continue
        print(f"  --- v{v}: n={G['n']} {G['params']:,} par. | teste {G['acc']:.2f} (SD {G['sd']:.2f}) | {G['min']:.2f} min")
        rec = {k: G[k] for k in ("n", "acc", "sd", "min", "params")}
        rec["pares"] = {}
        for lab, o, tp in (("ResNet-8 (XL2, mesmo estado)", p8, True), ("ResNet-tiny (XZ3)", rtn, False), ("RepNet (XZ3)", rep, False), (f"ECN R0 (n={ecn['n'] if ecn else 0})", ecn, False)):
            c = cmp(G, o, tp)
            if o and c:
                tx = f" | tempo ResNet-8/este {c['razao_tempo']:.2f}x [{c['rt_lo']:.2f}, {c['rt_hi']:.2f}]" if tp else ""
                print(f"    contra {lab:34s} n={o['n']} {o['acc']:.2f} | dif {c['d']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}] {c['classe']}{tx}")
                rec["pares"][lab] = {"acc": o["acc"], **c}
        # dominancia confirmada contra ResNet-8: acuracia unggul (IC) E todos os custos (tempo, latencias, memoria, MACs, parametros) dentro de 2 %
        x25 = cand.get(v)
        if x25 and r8 and LAT:
            custo_ok = all(x25[a] is not None and x25[a] <= r8[a] * (1 + TOL_COST) for a in ("lat_gpu", "lat_cpu", "mem", "macs", "params"))
            c8 = rec["pares"].get("ResNet-8 (XL2, mesmo estado)")
            tempo_ok = bool(c8 and c8["rt_lo"] >= 1.0 / (1 + TOL_COST))
            rec["domina_resnet8_confirmado"] = bool(c8 and c8["classe"] == "unggul" and custo_ok and tempo_ok)
            print(f"    dominancia confirmada sobre ResNet-8 (acuracia unggul, tempo, latencias, memoria, MACs, parametros): {rec['domina_resnet8_confirmado']}")
        out["xl2"][str(v)] = rec
    if out["xl2"]:
        best = max(out["xl2"].items(), key=lambda kv: kv[1]["acc"])
        c8 = best[1]["pares"].get("ResNet-8 (XL2, mesmo estado)")
        itens.append(("(L4a) melhor promovido 'unggul' sobre ResNet-8 (200 epocas)", bool(c8 and c8["classe"] == "unggul"), f"v{best[0]} {c8['d']:+.2f} [{c8['lo']:+.2f}]" if c8 else "-"))
        itens.append(("(L4) dominancia sobre ResNet-8 CONFIRMADA em 200 epocas para >= 1 promovido", any(r.get("domina_resnet8_confirmado") for r in out["xl2"].values()), str({k: r.get("domina_resnet8_confirmado") for k, r in out["xl2"].items()})))
        dr = False
        for k, r in out["xl2"].items():
            for lab in ("ResNet-tiny (XZ3)", "RepNet (XZ3)"):
                c = r["pares"].get(lab)
                x25 = cand.get(int(k))
                rv = riv.get("ResNet-tiny" if lab.startswith("ResNet-tiny") else "RepNet")
                if c and x25 and rv and LAT and c["d"] >= -TOL_ACC and all(x25[a] is not None and x25[a] <= rv[a] * (1 + TOL_COST) for a in ("lat_gpu", "lat_cpu", "mem", "macs", "params")):
                    dr = True
        itens.append(("(L6) algum promovido domina ResNet-tiny ou RepNet (acuracia 200 ep dentro de 0,20; custos <= + 2 %)", dr, str(dr)))
else:
    print("  (XL2 ainda sem dados ou sem promovidos)")

print("\nPLACAR DAS PREVISOES (30.109; so itens com dados):")
for i, o, v in itens:
    print(f"  {'OK    ' if o else 'FALHOU'} {i}: {v}")
(PUB / "analysis_xl.json").write_text(json.dumps({**out, "parte_a": {"cand": {str(v): a for v, a in cand.items()}, "rivais": riv}, "itens": [{"item": i, "ok": bool(o), "valor": v} for i, o, v in itens]}, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
print("\ntersimpan results/public/analysis_xl.json")
