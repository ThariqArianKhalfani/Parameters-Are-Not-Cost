# -*- coding: utf-8 -*-
"""Analise do estudo de MELHORIA do PLS-Net (README 30.55; regras K16 a K20 e previsoes I1 a I8 gravadas ANTES dos dados): XI1 (triagem; SO acuracia de VALIDACAO), XI2 (confirmacao com seeds 3 a 7)
e XI3 (benchmark de nove datasets). Resultados parciais sao seguros: o que falta e marcado. Saida: results/public/analysis_xi.json. Uso: python analyze_xi.py"""
from __future__ import annotations

import json
import statistics as st

import analyze_gap as g
import analyze_q1 as q
import analyze_xw as xw
import common as C

CAP = 117450
LIMIAR_VAL = 0.30          # pontos de validacao acima da v1 (media de 2 seeds)
MAX_TEMPO = 1.35           # razao do tempo por epoca (triagem) e do tempo de treino (K16) em relacao a v1
SEEDS_CONF = (3, 4, 5, 6, 7)
NOVAS = tuple(range(31, 43))
GRUPO_A = (31, 35, 38, 41, 42)       # previsao I2: cabeca, atencao ou fusao
MEC = {1: "v1 (referencia)", 31: "SE no bloco compartilhado", 32: "depthwise proprio por iteracao", 33: "SiLU", 34: "6 iteracoes em 8x8", 35: "fusao multi-escala (GAP do estagio 2 + 3)",
       36: "estagio 2 mais largo (16, 40, 56)", 37: "controle (16, 32, 56)", 38: "cabeca de expansao 56 -> 96", 39: "residual invertido c3 = 96 (e = 3)", 40: "residual invertido c3 = 112 (e = 2)",
       41: "36 + SE + depthwise por iteracao + fusao", 42: "36 + cabeca + SE + fusao"}


def triagem(rows):
    """XI1: tabela de VALIDACAO (a acuracia de teste das corridas da triagem nao e usada nem mostrada)."""
    by = {}
    for r in rows:
        if r["stage"] == "XI1" and r["tag"].endswith("_E25"):
            by.setdefault(int(r["size"]), []).append(r)
    tab = {}
    for v, rs in by.items():
        seeds = {r["seed"] for r in rs}
        tab[v] = {"n": len(rs), "completo": len(seeds) >= 2, "val": st.mean(r["val_acc"] for r in rs), "val_por_seed": {str(r["seed"]): r["val_acc"] for r in rs},
                  "ept": st.mean(r["epoch_time_median_s"] for r in rs), "params": rs[0]["params_deploy"]}
    base = tab.get(1)
    for v, x in tab.items():
        x["d_val"] = (x["val"] - base["val"]) if base else None
        x["razao_tempo"] = (x["ept"] / base["ept"]) if base else None
        x["elegivel"] = bool(v in NOVAS and x["completo"] and x["params"] <= CAP and base and base["completo"] and x["razao_tempo"] <= MAX_TEMPO)
    elig = {v: x for v, x in tab.items() if x["elegivel"]}
    sel = None
    if base and base["completo"] and elig:
        v, x = sorted(elig.items(), key=lambda kv: (-kv[1]["val"], kv[0]))[0]
        if x["d_val"] >= LIMIAR_VAL:
            sel = v
    completo = all(v in tab and tab[v]["completo"] for v in (1,) + NOVAS)
    return {"tabela": {str(v): x for v, x in sorted(tab.items())}, "sel": sel, "completo": completo}


def _res(a):
    return a and {"n": a["n"], "acc": a["acc"], "sd": a["sd"], "min": a["min"]}


def confirmacao(rows, s):
    out = {}
    for ep in (50, 200):
        A = g.ag(g.sel(rows, "XI2", f"pls{s}_E{ep}", seeds=SEEDS_CONF))
        B = g.ag(g.sel(rows, "XC", f"pls1_E{ep}", seeds=SEEDS_CONF))
        R = g.ag(g.sel(rows, "XC", f"resnettiny_E{ep}", seeds=SEEDS_CONF))
        e = {"S": _res(A), "v1": _res(B), "rt": _res(R)}
        if A and B and A["n"] >= 3 and B["n"] >= 3:
            dd, rr = g.diff_ci(A, B), g.ratio_ci(A, B)
            e["k16"] = {**dd, "rho": rr["rho"], "rho_lo": rr["lo"], "rho_hi": rr["hi"]}
        if A and R and A["n"] >= 3 and R["n"] >= 3:
            e["k17"] = xw.k1_class(A, R)
        out[ep] = e
    done = all(out[ep]["S"] and out[ep]["S"]["n"] == 5 and out[ep]["v1"] and out[ep]["v1"]["n"] == 5 for ep in (50, 200))
    ok_ep = [ep for ep in (50, 200) if "k16" in out[ep] and out[ep]["k16"]["lo"] > 0 and out[ep]["k16"]["rho"] <= MAX_TEMPO]
    k16 = None if not done else ("terkonfirmasi" if len(ok_ep) == 2 else ("sebagian" if len(ok_ep) == 1 else "tidak terkonfirmasi"))
    k17 = None
    if done and all("k17" in out[ep] and out[ep]["k17"] for ep in (50, 200)):
        k17 = "mendominasi jelas" if all(out[ep]["k17"]["classe"] == "D+" for ep in (50, 200)) else "tidak jelas"
    return {"por_epoca": out, "completo": done, "k16": k16, "k17": k17}


def benchmark(rows, s):
    por = {}
    for ds in xw.DS_ORDER:
        Sg = xw.agg(g.sel(rows, "XI3", f"pls{s}_E50", dataset=ds, seeds=(0, 1, 2)))
        RT = xw.agg(xw.select(rows, ds, "ResNet-tiny", 50))
        V1 = xw.agg(xw.select(rows, ds, "PLS-Net v1", 50))
        e = {"S": _res(Sg), "rt": _res(RT), "v1": _res(V1)}
        if Sg and RT:
            e["k1"] = xw.k1_class(Sg, RT)
        if Sg and V1 and Sg["n"] >= 2 and V1["n"] >= 2:
            dd, rr = g.diff_ci(Sg, V1), g.ratio_ci(Sg, V1)
            e["k19"] = {**dd, "rho": rr["rho"]}
        por[ds] = e
    completo = all(por[ds]["S"] and por[ds]["S"]["n"] == 3 and "k1" in por[ds] for ds in xw.DS_ORDER)
    n_dd = sum(1 for ds in xw.DS_ORDER if "k1" in por[ds] and por[ds]["k1"]["classe"] in ("D", "D+"))
    k18 = None if not completo else ("didukung" if n_dd >= 7 else ("sebagian" if n_dd >= 5 else "tidak didukung"))
    d_rt = [por[ds]["k1"]["d"] for ds in xw.DS_ORDER if "k1" in por[ds]]
    d_v1 = [por[ds]["k19"]["d"] for ds in xw.DS_ORDER if "k19" in por[ds]]
    k19 = None
    if completo and len(d_v1) == 9:
        k19 = "lebih baik dari v1" if (st.mean(d_v1) >= 0.30 and sum(1 for d in d_v1 if d >= 0) >= 6) else "tidak lebih baik dari v1"
    return {"por_dataset": por, "completo": completo, "n_D_ou_Dmais": n_dd, "k18": k18, "k19": k19, "media_d_rt": st.mean(d_rt) if d_rt else None, "media_d_v1": st.mean(d_v1) if d_v1 else None,
            "n_d_v1_nao_negativo": sum(1 for d in d_v1 if d >= 0)}


def k20(conf, bench):
    if not (conf and bench and conf["completo"] and bench["completo"]):
        return None
    ok16, ok18, ok_d = conf["k16"] == "terkonfirmasi", bench["k18"] == "didukung", bench["media_d_rt"] is not None and bench["media_d_rt"] >= 0.80
    return {"k16": ok16, "k18": ok18, "media_d_rt_ok": ok_d, "terpenuhi": bool(ok16 and ok18 and ok_d)}


def placar(tri, conf, bench, kk20):
    its = []

    def add(item, ok, val):
        its.append({"item": item, "ok": bool(ok), "valor": val})
    if tri["completo"]:
        add("(I1) ha variante que atende a regra de selecao", tri["sel"] is not None, f"selecionada: {tri['sel']}")
        if tri["sel"] is not None:
            add("(I2) variante selecionada no grupo cabeca, atencao ou fusao {31, 35, 38, 41, 42}", tri["sel"] in GRUPO_A, f"{tri['sel']}")
            d = tri["tabela"][str(tri["sel"])]["d_val"]
            add("(I3) ganho de validacao do selecionado entre +0,30 e +0,80", 0.30 <= d <= 0.80, f"{d:+.2f}")
        t39 = [tri["tabela"][str(v)]["d_val"] for v in (39, 40) if str(v) in tri["tabela"]]
        if len(t39) == 2:
            add("(I8) nenhuma variante residual invertida (39, 40) supera a v1 na validacao", all(x <= 0 for x in t39), "; ".join(f"{x:+.2f}" for x in t39))
    if conf and conf["completo"]:
        add("(I4) K16 terkonfirmasi", conf["k16"] == "terkonfirmasi", conf["k16"])
        if conf["k17"] is not None:
            add("(I5) K17: classe D+ nos dois comprimentos", conf["k17"] == "mendominasi jelas", conf["k17"])
    if bench and bench["completo"]:
        add("(I6) K18 didukung (>= 7 de 9)", bench["k18"] == "didukung", f"{bench['k18']} ({bench['n_D_ou_Dmais']} de 9)")
    if kk20:
        add("(I7) K20 terpenuhi", kk20["terpenuhi"], str(kk20))
    return its


def main():
    rows = q.load()
    tri = triagem(rows)
    s = tri["sel"]
    conf = confirmacao(rows, s) if s is not None else None
    bench = benchmark(rows, s) if s is not None else None
    kk = k20(conf, bench)
    its = placar(tri, conf, bench, kk)
    res = {"triagem": tri, "selecionada": s, "confirmacao": conf, "benchmark": bench, "k20": kk, "itens": its}
    print("=== XI1: triagem (VALIDACAO, 25 epocas, media de 2 seeds; o teste nao e usado) ===")
    if not tri["tabela"]:
        print("  ainda sem runs_XI1")
    for v, x in tri["tabela"].items():
        mk = " <- SELECIONADA" if int(v) == s else ""
        print(f"  v{int(v):2d} {MEC.get(int(v), ''):44s} par {x['params']:>7,d} | val {x['val']:6.2f} ({'+' if (x['d_val'] or 0) >= 0 else ''}{x['d_val']:.2f}) | tempo/epoca {x['razao_tempo']:.2f}x | {'elegivel' if x['elegivel'] else ('referencia' if int(v) == 1 else 'nao elegivel')}{mk}" if x["d_val"] is not None else f"  v{int(v)} (sem referencia v1)")
    print(f"  triagem completa: {tri['completo']}; selecao: {s if s is not None else ('nenhuma (ou incompleta)')}")
    if conf:
        print(f"\n=== XI2: confirmacao da v{s} (seeds 3 a 7) ===")
        for ep in (50, 200):
            e = conf["por_epoca"][ep]
            k = e.get("k16")
            print(f"  {ep} epocas: S n={e['S']['n'] if e['S'] else 0} acc {e['S']['acc']:.2f}" if e["S"] else f"  {ep} epocas: pendente", end="")
            if k:
                print(f" | K16 delta {k['d']:+.2f} [{k['lo']:+.2f}, {k['hi']:+.2f}] rho {k['rho']:.2f}", end="")
            if "k17" in e and e["k17"]:
                print(f" | K17 {e['k17']['classe']} ({e['k17']['d']:+.2f} [{e['k17']['lo']:+.2f}, {e['k17']['hi']:+.2f}])", end="")
            print()
        print(f"  K16: {conf['k16'] or 'pendente'} | K17: {conf['k17'] or 'pendente'}")
    if bench:
        print(f"\n=== XI3: benchmark da v{s} (50 epocas; seeds 0 a 2) ===")
        for ds in xw.DS_ORDER:
            e = bench["por_dataset"][ds]
            k1, k19 = e.get("k1"), e.get("k19")
            print(f"  {xw.DS_NAME[ds]:14s} " + ("pendente" if not e["S"] else f"S {e['S']['acc']:.2f}") + (f" | K1 {k1['classe']} {k1['d']:+.2f} [{k1['lo']:+.2f}, {k1['hi']:+.2f}] rho {k1['rho']:.2f}" if k1 else "") + (f" | S - v1 {k19['d']:+.2f} [{k19['lo']:+.2f}, {k19['hi']:+.2f}]" if k19 else ""))
        print(f"  K18: {bench['k18'] or 'pendente'} ({bench['n_D_ou_Dmais']} de 9 em D ou D+) | K19: {bench['k19'] or 'pendente'} | media delta contra ResNet-tiny {bench['media_d_rt']} | contra v1 {bench['media_d_v1']}")
    if kk:
        print(f"\n  K20 (jauh lebih signifikan): {'TERPENUHI' if kk['terpenuhi'] else 'nao terpenuhi'} {kk}")
    print("\nPLACAR DAS PREVISOES (30.55; so itens completos):")
    for i in its:
        print(f"  {'OK    ' if i['ok'] else 'FALHOU'} {i['item']}: {i['valor']}")
    if not its:
        print("  (nenhum item completo ainda)")
    (C.RESULTS / "public" / "analysis_xi.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print("\ntersimpan results/public/analysis_xi.json")


if __name__ == "__main__":
    main()
