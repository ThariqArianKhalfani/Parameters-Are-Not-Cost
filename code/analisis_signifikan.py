# -*- coding: utf-8 -*-
"""Analise 'so p < 0,05' (README 30.151; regras e previsoes Q1 a Q6 gravadas ANTES de calcular os p novos; POS HOC). Mesmos dados e regras de analyze_20.py (importado; nada e re-decidido).
Familia: PLS-Net v2002, v2006, v2028 x 8 rivais x 3 eixos com repeticao entre datasets (acuracia, tempo de treino, memoria de pico de treino) = 72 testes Wilcoxon bilateral (unidade = dataset, n = 20).
Eixos SEM repeticao (latencia GPU/CPU, MACs, parametros: um valor por modelo) nao sao testaveis: listados a parte. Tambem Welch 95 % por dataset na acuracia (unggul/kalah/seri).
Saida: results/public/analisis_signifikan.json. Uso (em code/): python analisis_signifikan.py"""
from __future__ import annotations

import contextlib
import io
import json
import math
import statistics as st

from scipy import stats as sps

with contextlib.redirect_stdout(io.StringIO()):
    import analyze_20 as A

D, M, S, LAT = A.D, A.M, A.S, A.LAT
PUB = A.C.RESULTS / "public"
assert len(S) == 20
VAR = ["PLS-Net v2002", "PLS-Net v2006", "PLS-Net v2028"]
RIV = ["ResNet-tiny", "RepNet", "ResNet-8", "MobileNetV3-small", "MobileNetV2", "ShuffleNetV2", "GhostNet", "ECN b5 32/7/8"]
EIXOS = ["acc", "min", "mem"]
tests = []
for v in VAR:
    for r in RIV:
        for e in EIXOS:
            if e == "acc":
                diffs = [D[(d, v)]["acc"] - D[(d, r)]["acc"] for d in S]
                efek = st.mean(diffs)
                pos = sum(1 for x in diffs if x > 0)          # PLS-Net melhor
            else:
                diffs = [math.log(D[(d, v)][e] / D[(d, r)][e]) for d in S]
                efek = math.exp(st.mean(diffs))               # razao geometrica PLS / rival (< 1 = PLS menor = melhor)
                pos = sum(1 for x in diffs if x < 0)          # PLS-Net melhor
            nz = sum(1 for x in diffs if x != 0)
            p = float(sps.wilcoxon(diffs, alternative="two-sided").pvalue) if nz else 1.0
            melhor = (efek > 0) if e == "acc" else (efek < 1)
            tests.append({"var": v, "rival": r, "eixo": e, "n": len(S), "efek": efek, "pos": pos, "p": p, "pls_melhor": bool(melhor)})
order = sorted(range(len(tests)), key=lambda i: tests[i]["p"])
run = 0.0
for j, i in enumerate(order):
    run = max(run, min(1.0, (len(tests) - j) * tests[i]["p"]))
    tests[i]["p_holm"] = run
for t in tests:
    t["sig"] = t["p"] < 0.05
    t["holm"] = t["p_holm"] < 0.05
    t["resultado"] = ("menang" if t["pls_melhor"] else "kalah") if t["sig"] else "ns"

# papan skor (hanya signifikan nominal)
def placar(sel):
    ts = [t for t in tests if sel(t)]
    return {"n": len(ts), "sig": sum(t["sig"] for t in ts), "menang": sum(t["resultado"] == "menang" for t in ts), "kalah": sum(t["resultado"] == "kalah" for t in ts),
            "ns": sum(t["resultado"] == "ns" for t in ts), "menang_holm": sum(t["resultado"] == "menang" and t["holm"] for t in ts), "kalah_holm": sum(t["resultado"] == "kalah" and t["holm"] for t in ts)}
P = {"total": placar(lambda t: True)}
for v in VAR:
    P[v] = {"total": placar(lambda t, v=v: t["var"] == v)}
    for e in EIXOS:
        P[v][e] = placar(lambda t, v=v, e=e: t["var"] == v and t["eixo"] == e)
for e in EIXOS:
    P[e] = placar(lambda t, e=e: t["eixo"] == e)
for r in RIV:
    P["vs " + r] = placar(lambda t, r=r: t["rival"] == r)

# Welch 95 % por dataset (acuracia)
def welch(a, b):
    if len(a) < 2 or len(b) < 2:
        return None
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    d = st.mean(a) - st.mean(b)
    se = math.sqrt(va + vb)
    if se == 0:
        return "unggul" if d > 0 else "kalah" if d < 0 else "seri"
    df = (va + vb) ** 2 / ((va ** 2) / (len(a) - 1) + (vb ** 2) / (len(b) - 1))
    tq = sps.t.ppf(0.975, df)
    return "unggul" if d - tq * se > 0 else "kalah" if d + tq * se < 0 else "seri"
W = {}
for v in VAR:
    for r in RIV:
        c = {"unggul": 0, "kalah": 0, "seri": 0, "n1": 0}
        for d in S:
            k = welch(D[(d, v)]["accs"], D[(d, r)]["accs"])
            c["n1" if k is None else k] += 1
        W[f"{v}|{r}"] = c
W_nonecn = {v: {k: sum(W[f"{v}|{r}"][k] for r in RIV if r != "ECN b5 32/7/8") for k in ("unggul", "kalah", "seri", "n1")} for v in VAR}

# putusan (aturan dikunci)
sig_all = [t for t in tests if t["sig"]]
V1_pool = {"pct_menang": 100 * sum(t["resultado"] == "menang" for t in sig_all) / max(len(sig_all), 1), "n_sig": len(sig_all)}
V1 = {v: {"pct_menang": 100 * P[v]["total"]["menang"] / max(P[v]["total"]["sig"], 1), "menang_holm": P[v]["total"]["menang_holm"], "n_sig": P[v]["total"]["sig"]} for v in VAR}
for v in VAR:
    V1[v]["ok"] = V1[v]["pct_menang"] >= 80 and V1[v]["menang_holm"] >= 1
V1_pool["ok"] = V1_pool["pct_menang"] >= 80 and all(V1[v]["menang_holm"] >= 1 for v in VAR)
V2 = {}
for v in VAR:
    cobre = all(next(t for t in tests if t["var"] == v and t["rival"] == r and t["eixo"] == e)["resultado"] == "menang" for r in RIV for e in ("acc", "min"))
    sem_kalah = P[v]["total"]["kalah"] == 0
    V2[v] = {"menang_semua_acc_tempo": cobre, "sem_kalah_sig": sem_kalah, "ok": cobre and sem_kalah}
kal = [t for t in tests if t["resultado"] == "kalah"]
mem_kal = [t for t in kal if t["eixo"] == "mem"]
Q = [("Q1", "di antara uji nominal signifikan, PLS-Net menang ≥ 80%", V1_pool["pct_menang"] >= 80, f"{V1_pool['pct_menang']:.1f}% dari {V1_pool['n_sig']} uji", 80),
     ("Q2", "ada ≥ 1 kekalahan nominal signifikan di luar akurasi v2002 vs ECN", any(not (t["var"] == "PLS-Net v2002" and t["rival"] == "ECN b5 32/7/8" and t["eixo"] == "acc") for t in kal), f"{len(kal)} kekalahan total", 65),
     ("Q3", "v2028 tanpa kekalahan nominal signifikan pada akurasi atas 8 pesaing", P["PLS-Net v2028"]["acc"]["kalah"] == 0, f"{P['PLS-Net v2028']['acc']['kalah']} kekalahan akurasi", 80),
     ("Q4", "tidak ada varian yang memenuhi V2 (pemenang tunggal)", not any(V2[v]["ok"] for v in VAR), "; ".join(f"{v}: {V2[v]['ok']}" for v in VAR), 85),
     ("Q5", "kemenangan yang bertahan Holm (72 uji) ≥ 10", P["total"]["menang_holm"] >= 10, f"{P['total']['menang_holm']} bertahan", 60),
     ("Q6", "≥ 1 kekalahan memori nominal signifikan", len(mem_kal) >= 1, f"{len(mem_kal)} kekalahan memori", 75)]

# sumbu tanpa ulangan (descriptive): peringkat PLS-Net di antara 12 model
ov = json.loads((PUB / "tabel_overall.json").read_text(encoding="utf-8"))["resumo"]
untested = {}
for k, lab, asc in (("gpu_ms", "Latensi GPU (ms)", True), ("cpu_ms", "Latensi CPU 1 utas (ms)", True), ("macs", "MAC", True), ("params", "Parameter", True)):
    rk = sorted(M, key=lambda m: ov[m][k])
    untested[k] = {"label": lab, "peringkat": {m: rk.index(m) + 1 for m in M}, "nilai": {m: ov[m][k] for m in M}, "terbaik": rk[0], "peringkat_pls": {v: rk.index(v) + 1 for v in VAR + ["PLS-Net v1"]}}
out = {"tests": tests, "placar": P, "welch": W, "welch_nao_ecn": W_nonecn, "V1_pool": V1_pool, "V1": V1, "V2": V2, "kalah": kal, "perkiraan": [{"id": a, "isi": b, "ok": bool(c), "nilai": d, "peluang": p} for a, b, c, d, p in Q],
       "sem_teste": untested, "ringkas_ov": {m: {k: ov[m][k] for k in ("acc_media", "tempo_geo_v2002", "gpu_ms", "cpu_ms", "macs", "params")} for m in M}}
(PUB / "analisis_signifikan.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding="utf-8")

sym = {"menang": "▲", "kalah": "▼", "ns": "·"}
print(f"72 uji: {P['total']['sig']} signifikan nominal (menang {P['total']['menang']}, kalah {P['total']['kalah']}); bertahan Holm: menang {P['total']['menang_holm']}, kalah {P['total']['kalah_holm']}; ns {P['total']['ns']}")
for v in VAR:
    print(f"\n{v}: " + "; ".join(f"{e}: menang {P[v][e]['menang']} kalah {P[v][e]['kalah']} ns {P[v][e]['ns']}" for e in EIXOS) + f" | total sig {P[v]['total']['sig']}, {V1[v]['pct_menang']:.0f}% menang, Holm menang {V1[v]['menang_holm']}")
    print("  " + f"{'rival':20s} " + " ".join(f"{e:>20s}" for e in EIXOS))
    for r in RIV:
        cells = []
        for e in EIXOS:
            t = next(t for t in tests if t["var"] == v and t["rival"] == r and t["eixo"] == e)
            cells.append(f"{sym[t['resultado']]} {t['efek']:+.2f}/{t['efek']:.2f}x p={t['p']:.4f}{'*' if t['holm'] else ' '}" if e == "acc" else f"{sym[t['resultado']]} {t['efek']:.3f}x p={t['p']:.4f}{'*' if t['holm'] else ' '}")
        print("  " + f"{r:20s} " + " ".join(f"{c:>20s}" for c in cells))
print("\nKEKALAHAN signifikan nominal:", [(t["var"], t["rival"], t["eixo"], round(t["efek"], 3), round(t["p"], 4), t["holm"]) for t in kal])
print("Welch per dataset (non-ECN):", W_nonecn, "| v2028 vs ECN:", W["PLS-Net v2028|ECN b5 32/7/8"])
print("V1 pool:", V1_pool, "| V1:", {v: (round(V1[v]["pct_menang"]), V1[v]["menang_holm"], V1[v]["ok"]) for v in VAR}, "| V2:", {v: V2[v] for v in VAR})
for p in out["perkiraan"]:
    print(f"  {p['id']} {'OK   ' if p['ok'] else 'GAGAL'} ({p['peluang']}%): {p['isi']} -> {p['nilai']}")
print("sem teste (peringkat dari 12; kecil = baik):", {k: {m: u['peringkat'][m] for m in VAR} | {"terbaik": u["terbaik"]} for k, u in untested.items()})
