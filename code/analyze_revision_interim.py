# -*- coding: utf-8 -*-
"""REVISAO R3, olhar INTERMEDIARIO descritivo. NAO faz parte do protocolo 30.173: escrito em 10 Des 2026, DEPOIS de os run RVE1 existirem e antes de R3b/RVE2.
So modelos nao-ECN (ja completos). Nao altera regra nem decide nada; a analise oficial continua sendo analyze_revision.py quando RVE2 terminar.
Holm aqui e sobre 7 rivais (a familia oficial tem 8, com ECN; incluir um teste so pode aumentar os p ajustados). Saida: results/public/analysis_revision_interim.json. Uso (em code/): python analyze_revision_interim.py"""
from __future__ import annotations

import contextlib
import io
import json
import statistics as st

with contextlib.redirect_stdout(io.StringIO()):
    import analyze_revision as R

D, S, ACC, RIV7, SETS = R.D, R.S, R.ACC, R.RIV7, R.SETS
NAO_ECN = RIV7 + R.VAR
R0 = {(d, m): D[(d, m)]["acc"] for d in S for m in NAO_ECN + ["ECN b5 32/7/8"]}
assert all((d, m) in ACC for d in S for m in NAO_ECN), "RVE1 incompleto"


def contra(tab, v, ds):
    rows = {}
    for r in RIV7:
        dif = [tab[(d, v)] - tab[(d, r)] for d in ds]
        lo, hi = R.boot_ci(dif)
        rows[r] = {"media": st.mean(dif), "ic95": [lo, hi], "p": R.wil(dif), "a_frente": sum(x > 0 for x in dif), "atras": sum(x < 0 for x in dif)}
    for r, ph in zip(rows, R.holm([rows[r]["p"] for r in rows])):
        rows[r]["p_holm7"] = ph
    return rows


res = {"nota": "intermediario, descritivo, fora do protocolo; Holm sobre 7"}
res["media20"] = {m: {"r0": st.mean(R0[(d, m)] for d in S), "ajustado": st.mean(ACC[(d, m)] for d in S)} for m in NAO_ECN}
res["media20"]["ECN b5 32/7/8"] = {"r0": st.mean(R0[(d, "ECN b5 32/7/8")] for d in S), "ajustado": None}
res["ganho_cifar10_e_outros19"] = {m: {"cifar10": ACC[("cifar10", m)] - R0[("cifar10", m)], "outros19": st.mean(ACC[(d, m)] - R0[(d, m)] for d in S if d != "cifar10")} for m in NAO_ECN}
res["contra"] = {v: {n: {"r0": contra(R0, v, ds), "ajustado": contra(ACC, v, ds)} for n, ds in SETS.items()} for v in R.VAR}
res["v2028_melhor_nao_ecn_em_n_datasets"] = {"r0": sum(max(NAO_ECN, key=lambda m: R0[(d, m)]) == "PLS-Net v2028" for d in S),
                                             "ajustado": sum(max(NAO_ECN, key=lambda m: ACC[(d, m)]) == "PLS-Net v2028" for d in S)}
g7 = st.mean(st.mean(ACC[(d, m)] - R0[(d, m)] for d in S) for m in RIV7)
best = max(NAO_ECN, key=lambda m: res["media20"][m]["ajustado"])
res["previsoes"] = {"T1_ganho_medio_7_baselines": g7, "T1_ok": g7 <= 0.5, "T3_melhor_nao_ecn": best, "T3_ok": best == "PLS-Net v2028"}
(R.PUB / "analysis_revision_interim.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")

print("media de 20 datasets (R0 -> ajustado):")
for m, v in sorted(res["media20"].items(), key=lambda kv: -(kv[1]["ajustado"] or kv[1]["r0"])):
    print(f"   {m:20s} {v['r0']:.2f} -> " + (f"{v['ajustado']:.2f}" if v["ajustado"] is not None else "(ECN belum disetel)"))
print("\nganho no CIFAR-10 (dataset do ajuste) x media dos outros 19:")
for m, v in res["ganho_cifar10_e_outros19"].items():
    print(f"   {m:20s} {v['cifar10']:+.2f}   {v['outros19']:+.2f}")
for v in R.VAR:
    for n in SETS:
        print(f"\n{v} - rival, {n}: R0 [media, p Holm7] | ajustado [media, IC95, p, p Holm7, frente/atras]")
        for r in RIV7:
            a, b = res["contra"][v][n]["r0"][r], res["contra"][v][n]["ajustado"][r]
            print(f"   {r:20s} {a['media']:+6.2f} {a['p_holm7']:.3f} | {b['media']:+6.2f} [{b['ic95'][0]:+.2f}, {b['ic95'][1]:+.2f}] p {b['p']:.4f} H {b['p_holm7']:.3f} {b['a_frente']}/{b['atras']}")
print("\nv2028 terbaik (non-ECN) di n dataset:", res["v2028_melhor_nao_ecn_em_n_datasets"])
print("previsoes:", res["previsoes"])
