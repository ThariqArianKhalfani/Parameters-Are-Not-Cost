# -*- coding: utf-8 -*-
"""REVISAO R3, analise (README 30.173, Emenda 3; escrita SEM ver dados novos; regras e previsoes T1 a T4 em 30.173 e docs/11_RANCANGAN_MAJOR_REVISION.md secao 4).
Entradas: (i) hiperparametros escolhidos por validacao (results/public/rv_selected_hp.json, rv_optuna.json); (ii) acuracia R0 (analyze_20.py, importado; nada e re-decidido); (iii) runs de avaliacao final RVE1 (nao-ECN e PLS-Net) e RVE2 (ECN):
20 datasets x seeds 0, 1, 2 x 50 epocas. Modelo cujo vencedor foi R0 (is_r0) mantem os valores de R0. Tempo de treino e memoria de pico NAO sao refeitos (arquitetura e epocas inalteradas): ficam os de R0.
Saidas: (a) ganho de cada modelo (ajustado - R0; media por dataset, IC95 bootstrap sobre datasets, Wilcoxon); (b) a familia de 72 testes de analisis_signifikan.py refeita com a acuracia ajustada, com Holm; (c) v2028 contra cada rival (D9, C11, 20);
(d) avaliacao de T1 a T4 e da linha da tabela condicional (Lampiran B) que se aplica ao resumo. Parcial (modelo incompleto) e marcado e nao entra em putusan. Saida: results/public/analysis_revision.json. Uso (em code/): python analyze_revision.py"""
from __future__ import annotations

import contextlib
import io
import json
import math
import statistics as st

import numpy as np
from scipy import stats as sps

with contextlib.redirect_stdout(io.StringIO()):
    import analyze_20 as A
import run_experiments as RE

D, S, M = A.D, A.S, A.M
PUB = A.C.RESULTS / "public"
NOME = {"resnettiny": "ResNet-tiny", "repnet": "RepNet", "resnet8": "ResNet-8", "mbv3small": "MobileNetV3-small", "mbv2": "MobileNetV2", "shufflenetv2": "ShuffleNetV2", "ghostnet": "GhostNet",
        "pls2002": "PLS-Net v2002", "pls2006": "PLS-Net v2006", "pls2028": "PLS-Net v2028", "ecn": "ECN b5 32/7/8"}
INV = {v: k for k, v in NOME.items()}
VAR = ["PLS-Net v2002", "PLS-Net v2006", "PLS-Net v2028"]
RIV = ["ResNet-tiny", "RepNet", "ResNet-8", "MobileNetV3-small", "MobileNetV2", "ShuffleNetV2", "GhostNet", "ECN b5 32/7/8"]
RIV7 = RIV[:7]
SETS = {"D9": list(A.OLD), "C11": list(A.NEWA + A.NEWB), "20": list(S)}
B, SEED = 10_000, 20261209
sel = json.loads((PUB / "rv_selected_hp.json").read_text(encoding="utf-8")) if (PUB / "rv_selected_hp.json").exists() else {}


def boot_ci(x):
    x = np.asarray(x, dtype=float)
    idx = np.random.RandomState(SEED).randint(0, len(x), size=(B, len(x)))
    m = x[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def wil(x):
    x = np.asarray(x, dtype=float)
    return float(sps.wilcoxon(x, alternative="two-sided").pvalue) if np.any(x != 0) else 1.0


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [0.0] * len(ps), 0.0
    for j, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - j) * ps[i]))
        out[i] = run
    return out


# acuracia ajustada por (dataset, modelo): media das seeds das runs RVE; R0 quando is_r0; None se incompleto
runs = [r for r in RE.read_runs() if r.get("stage") in ("RVE1", "RVE2")]
tuned = {}
for r in runs:
    tag = r["tag"].rsplit("_tuned_E50", 1)[0]
    tuned.setdefault((r["dataset"], NOME[tag]), {})[r["seed"]] = r["test_acc"]
status, ACC = {}, {}
for m in M:
    if m == "PLS-Net v1":
        continue
    tag = INV[m]
    if tag not in sel:
        status[m] = "sem selecao ainda"
        continue
    if sel[tag]["is_r0"]:
        status[m] = "R0 venceu (sem reavaliacao)"
        for d in S:
            ACC[(d, m)] = D[(d, m)]["acc"]
        continue
    cells = {d: tuned.get((d, m), {}) for d in S}
    ok = all(len(v) == 3 for v in cells.values())
    status[m] = "completo" if ok else f"INCOMPLETO ({sum(len(v) for v in cells.values())} de 60 run)"
    if ok:
        for d in S:
            ACC[(d, m)] = st.mean(cells[d].values())
oficial = bool(ACC) and all((d, m) in ACC for m in NOME.values() for d in S)
print("status por modelo:", json.dumps(status, ensure_ascii=False, indent=1))
print("ANALISE OFICIAL" if oficial else "PARCIAL: so informativo, sem putusan")
res = {"status": status, "oficial": oficial, "hp": sel}

# (a) ganho
ganho = {}
for m in NOME.values():
    if all((d, m) in ACC for d in S):
        g = [ACC[(d, m)] - D[(d, m)]["acc"] for d in S]
        lo, hi = boot_ci(g)
        ganho[m] = {"media": st.mean(g), "ic95": [lo, hi], "p": wil(g), "is_r0": bool(sel.get(INV[m], {}).get("is_r0"))}
res["ganho_ajuste"] = ganho
print("\n(a) ganho do ajuste (pontos; ajustado - R0, media de 20 datasets):")
for m, v in ganho.items():
    print(f"   {m:20s} {v['media']:+.2f} IC95 [{v['ic95'][0]:+.2f}, {v['ic95'][1]:+.2f}] p {v['p']:.3f} {'(R0 venceu)' if v['is_r0'] else ''}")

# (b) familia de 72 testes com acuracia ajustada (tempo e memoria de R0)
if oficial:
    tests = []
    for v in VAR:
        for r in RIV:
            for e in ("acc", "min", "mem"):
                if e == "acc":
                    dif = [ACC[(d, v)] - ACC[(d, r)] for d in S]
                    efek, melhor = st.mean(dif), st.mean(dif) > 0
                else:
                    dif = [math.log(D[(d, v)][e] / D[(d, r)][e]) for d in S]
                    efek, melhor = math.exp(st.mean(dif)), st.mean(dif) < 0
                tests.append({"var": v, "rival": r, "eixo": e, "efek": efek, "p": wil(dif), "pls_melhor": bool(melhor)})
    for t, ph in zip(tests, holm([t["p"] for t in tests])):
        t["p_holm"], t["sig"], t["holm"] = ph, t["p"] < 0.05, ph < 0.05
        t["resultado"] = ("menang" if t["pls_melhor"] else "kalah") if t["sig"] else "ns"
    res["testes72"] = tests
    res["placar"] = {"sig": sum(t["sig"] for t in tests), "menang": sum(t["resultado"] == "menang" for t in tests), "kalah": sum(t["resultado"] == "kalah" for t in tests),
                     "menang_holm": sum(t["resultado"] == "menang" and t["holm"] for t in tests), "kalah_holm": sum(t["resultado"] == "kalah" and t["holm"] for t in tests)}
    print("\n(b) 72 testes com acuracia ajustada:", res["placar"], "(R0: 54 sig; 36 vitorias e 2 derrotas apos Holm)")
    # (c) v2028 contra cada rival por conjunto
    res["v2028_contra"] = {}
    for nome, ds in SETS.items():
        rows = {}
        for r in RIV:
            dif = [ACC[(d, "PLS-Net v2028")] - ACC[(d, r)] for d in ds]
            lo, hi = boot_ci(dif)
            rows[r] = {"media": st.mean(dif), "ic95": [lo, hi], "p": wil(dif), "a_frente": sum(1 for x in dif if x > 0), "atras": sum(1 for x in dif if x < 0)}
        for r, ph in zip(rows, holm([rows[r]["p"] for r in rows])):
            rows[r]["p_holm"], rows[r]["holm_sig"] = ph, ph < 0.05
        res["v2028_contra"][nome] = rows
        print(f"\n(c) v2028 contra cada rival, {nome} (n = {len(ds)}), acuracia ajustada:")
        for r, v in rows.items():
            print(f"   {r:20s} {v['media']:+6.2f} IC95 [{v['ic95'][0]:+.2f}, {v['ic95'][1]:+.2f}] p {v['p']:.4f} Holm {v['p_holm']:.3f} {'*' if v['holm_sig'] else ' '}")
    # (d) T1 a T4
    g7 = [ganho[m]["media"] for m in RIV7 if m in ganho]
    t1 = st.mean(g7) <= 0.5
    h20 = res["v2028_contra"]["20"]
    t2 = not (h20["ResNet-tiny"]["holm_sig"] or h20["RepNet"]["holm_sig"])
    medias = {m: st.mean(ACC[(d, m)] for d in S) for m in NOME.values() if m != "ECN b5 32/7/8"}
    t3 = max(medias, key=medias.get) == "PLS-Net v2028"
    t4 = ganho["ECN b5 32/7/8"]["media"] <= 0.5 and h20["ECN b5 32/7/8"]["p"] >= 0.05
    res["previsoes"] = {"T1_ganho_medio_baselines<=0,5": {"valor": st.mean(g7), "ok": bool(t1)}, "T2_ResNet-tiny_RepNet_sem_Holm": {"ok": bool(t2)},
                        "T3_v2028_maior_media_nao_ECN": {"melhor": max(medias, key=medias.get), "ok": bool(t3)}, "T4_ECN_ganho<=0,5_e_v2028-ECN_ns": {"ganho_ecn": ganho["ECN b5 32/7/8"]["media"], "p": h20["ECN b5 32/7/8"]["p"], "ok": bool(t4)}}
    n_holm = sum(1 for r in RIV7 if h20[r]["holm_sig"])
    res["linha_tabela_condicional"] = ("v2028 lolos Holm lawan >= 5 baseline non-ECN yang disetel" if n_holm >= 5 else ("v2028 lolos Holm lawan 1 sampai 4" if n_holm >= 1 else "tidak ada yang lolos Holm"))
    res["n_holm_nao_ecn"] = n_holm
    print("\n(d) previsoes:", json.dumps(res["previsoes"], ensure_ascii=False))
    print(f"    linhas Holm contra os 7 nao-ECN: {n_holm} -> Lampiran B: {res['linha_tabela_condicional']}")
(PUB).mkdir(parents=True, exist_ok=True)
(PUB / "analysis_revision.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
print("\ngravado results/public/analysis_revision.json")
