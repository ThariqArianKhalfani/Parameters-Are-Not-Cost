# -*- coding: utf-8 -*-
"""Gera os blocos markdown (ingles) das tabelas do benchmark de 20 datasets do manuscrito v1.3 (README 30.156): (D20) os 20 datasets (contagens lidas dos arquivos de dados e das divisoes salvas); (PLS) as variantes PLS-Net
(pls_variantes_v13.json + MACs dos run); (ACCA, ACCB) acuracia de teste media +- DP dos 12 modelos em todos os datasets; (TIME) tempo de treino dos 12 modelos em todos os datasets. Mesmos dados e regras de analyze_20.py
(importado; nada e re-decidido e nenhum numero e digitado). Controles: totais de tempo e media de acuracia iguais a tabel_overall.json. Saida: docs/_tabelas_20_en.md. Uso (em code/): python make_tables_20_md.py"""
from __future__ import annotations

import contextlib
import io
import json
import math
import statistics as st
from pathlib import Path

import numpy as np

_w = Path.write_text
Path.write_text = lambda self, *a, **k: None                 # a importacao de analyze_20 nao deve regravar os JSON de resultados
with contextlib.redirect_stdout(io.StringIO()):
    import analyze_20 as A
Path.write_text = _w
import common as C  # noqa: E402
from run_experiments import XW_CAP, XW_NOFLIP  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PUB = ROOT / "results" / "public"
D, M, S, R = A.D, A.M, A.S, A.R
assert len(S) == 20 and len(M) == 12
ECN = "ECN b5 32/7/8"
NAME = {**A.NM, "fmnist": "Fashion-MNIST", "tin32": "Tiny-ImageNet", "pets": "Oxford-IIIT Pets"}
f = lambda v, d=2: f"{v:.{d}f}".replace("-", "−")  # noqa: E731

# ------------------------------------------------------------------ runs usados (para DP e numero de seeds)
runs = {}
for d in R.DS:
    for m in M:
        got = {}
        for stage, tag, seeds, only in R.ACC[m]:
            if only is not None and d not in only:
                continue
            for r in R.rows:
                if r["stage"] == stage and r["tag"] == tag and r["dataset"] == d and (seeds is None or r["seed"] in seeds):
                    got.setdefault(r["seed"], r)
        runs[(d, m)] = list(got.values())
for (d, m), v in D.items():
    if "runs" in v:
        runs[(d, m)] = [v["runs"][s] for s in sorted(v["runs"])]
for d in S:
    for m in M:
        assert abs(st.mean(r["test_acc"] for r in runs[(d, m)]) - D[(d, m)]["acc"]) < 1e-9, (d, m)
        assert {r["epochs"] for r in runs[(d, m)]} == {50}
N_RUNS = sum(len(runs[(d, m)]) for d in S for m in M)

# ------------------------------------------------------------------ Tabela D20
REF = {"cifar10": "[30]", "cifar100": "[30]", "fmnist": "[37]", "mnist": "[35]", "kmnist": "[36]", "svhn": "[38]", "eurosat": "[39]", "gtsrb": "[40]", "bloodmnist": "[41,42]", "pets": "[49]", "stl10": "[48]", "imagenette": "[50]", "tin32": "[31]"}
GROUP = {**{d: "original" for d in A.OLD}, **{d: "MedMNIST" for d in A.NEWA}, **{d: "natural" for d in A.NEWB}}
rows = ["| Dataset | Group | Classes | Input | Train | Val. | Test | Flip | Limit |", "|---|---|---|---|---|---|---|---|---|"]
counts = {}
for d in A.ALL:
    fn = C.DATA / f"{d}_png.npz"
    if fn.exists():
        z = np.load(fn)
        ntr, nte, shp = len(z["ytr"]), len(z["yte"]), z["xtr"].shape[1:]
    else:
        raw = C.DATA / "FashionMNIST" / "raw"
        ntr = len((raw / "train-labels-idx1-ubyte").read_bytes()) - 8
        nte = len((raw / "t10k-labels-idx1-ubyte").read_bytes()) - 8
        shp = (28, 28, 1)
    sp = np.load(C.RESULTS / f"split_{d}.npz")
    a, b = len(sp["train"]), len(sp["val"])
    assert a + b == ntr and b == C.N_VAL[d] and shp[2] == C.IN_CH[d] and shp[0] == C.SIZE[d], (d, a, b, ntr, shp)
    aug = {r["aug"] for m in M for r in runs[(d, m)]}
    flip = "no" if d in XW_NOFLIP else "yes"
    assert aug == ({"crop"} if flip == "no" else {"cropflip"}), (d, aug)
    cap = XW_CAP.get(d, 117450)
    pmax = max(r["params_deploy"] for m in M for r in runs[(d, m)])
    assert pmax <= cap, (d, pmax, cap)
    counts[d] = {"train": a, "val": b, "test": nte, "classes": C.NUM_CLASSES[d]}
    ref = REF.get(d, "[41]")
    rows.append(f"| {NAME[d]} {ref} | {GROUP[d]} | {C.NUM_CLASSES[d]} | {C.IN_CH[d]}×{C.SIZE[d]}² | {a:,} | {b:,} | {nte:,} | {flip} | {cap:,} |")
T_D20 = "\n".join(rows)

# ------------------------------------------------------------------ Tabela PLS
PV = json.loads((PUB / "pls_variantes_v13.json").read_text(encoding="utf-8"))
macs = {m: runs[("cifar10", m)][0]["macs"] / 1e6 for m in M}
rows = ["| Variant | Widths c₁ / c₂ / c₃ | Blocks in stage 1 (n₁) | Shared block (three iterations) | Parameters, 10 classes | Parameters, 200 classes | MACs (M) | Activation volume (M elements) |", "|---|---|---|---|---|---|---|---|"]
for v in ("1", "2002", "2006", "2028"):
    c, x = PV[v]["cfg"], PV[v]
    m = f"PLS-Net v{v}"
    assert x["params_c10"] == runs[("cifar10", m)][0]["params_deploy"] and x["params_c200"] == runs[("tin32", m)][0]["params_deploy"], v
    kind = "basic (two 3×3)" if c["kind"] == "basic" else f"inverted residual, expansion {c['ir_e']}"
    rows.append(f"| v{v} | {' / '.join(str(w) for w in c['c'])} | {c['n1']} | {kind} | {x['params_c10']:,} | {x['params_c200']:,} | {macs[m]:.1f} | {x['volume'] / 1e6:.2f} |")
T_PLS = "\n".join(rows)

# ------------------------------------------------------------------ Tabelas de acuracia
mean = {(d, m): D[(d, m)]["acc"] for d in S for m in M}
best = {d: max(M, key=lambda m: mean[(d, m)]) for d in S}


def acc_cell(d, m):
    rs = [r["test_acc"] for r in runs[(d, m)]]
    txt = f"{mean[(d, m)]:.2f} ± {st.stdev(rs):.2f}" if len(rs) > 1 else f"{mean[(d, m)]:.2f}*"
    return f"**{txt}**" if best[d] == m else txt


mm = {m: st.mean(mean[(d, m)] for d in S) for m in M}
mbest = max(M, key=lambda m: mm[m])


def acc_table(cols, labels):
    out = ["| Dataset | " + " | ".join(labels) + " |", "|" + "---|" * (len(cols) + 1)]
    for d in A.ALL:
        out.append(f"| {NAME[d]} | " + " | ".join(acc_cell(d, m) for m in cols) + " |")
    out.append("| Mean over the 20 datasets | " + " | ".join(f"**{mm[m]:.2f}**" if m == mbest else f"{mm[m]:.2f}" for m in cols) + " |")
    return "\n".join(out)


T_ACCA = acc_table(["PLS-Net v1", "PLS-Net v2002", "PLS-Net v2006", "PLS-Net v2028", "ResNet-tiny", "RepNet"], ["PLS-Net v1", "PLS-Net v2002", "PLS-Net v2006", "PLS-Net v2028", "ResNet-tiny", "RepNet"])
T_ACCB = acc_table(["ResNet-8", "MobileNetV3-small", "MobileNetV2", "ShuffleNetV2", "GhostNet", ECN], ["ResNet-8", "MobileNet V3-small", "MobileNet V2", "ShuffleNet V2", "GhostNet", "ECN"])

# ------------------------------------------------------------------ Tabela de tempo
tcols = ["PLS-Net v1", "PLS-Net v2002", "PLS-Net v2006", "PLS-Net v2028", "ResNet-tiny", "RepNet", "ResNet-8", "MobileNetV3-small", "MobileNetV2", "ShuffleNetV2", "GhostNet", ECN]
tlab = ["v1", "v2002", "v2006", "v2028", "RN-t", "Rep", "RN-8", "MBv3", "MBv2", "Shuf", "Ghost", "ECN"]
tm = {(d, m): D[(d, m)]["min"] for d in S for m in M}
fast = {d: min(M, key=lambda m: tm[(d, m)]) for d in S}
tf = lambda v: f"{v:.2f}" if v < 10 else f"{v:.1f}"  # noqa: E731
out = ["| Dataset | " + " | ".join(tlab) + " |", "|" + "---|" * 13]
for d in A.ALL:
    out.append(f"| {NAME[d]} | " + " | ".join(f"**{tf(tm[(d, m)])}**" if fast[d] == m else tf(tm[(d, m)]) for m in tcols) + " |")
tot = {m: sum(tm[(d, m)] for d in S) for m in M}
geo = {m: math.exp(st.mean(math.log(tm[(d, m)] / tm[(d, "PLS-Net v2002")]) for d in S)) for m in M}
tb, gb = min(M, key=lambda m: tot[m]), min(M, key=lambda m: geo[m])
out.append("| Total | " + " | ".join(f"**{tot[m]:.1f}**" if m == tb else f"{tot[m]:.1f}" for m in tcols) + " |")
out.append("| Ratio to v2002 | " + " | ".join(f"**{geo[m]:.2f}**" if m == gb else f"{geo[m]:.2f}" for m in tcols) + " |")
T_TIME = "\n".join(out)

# controle contra tabel_overall.json
ov = json.loads((PUB / "tabel_overall.json").read_text(encoding="utf-8"))["resumo"]
for m in M:
    assert abs(ov[m]["acc_media"] - mm[m]) < 1e-9 and abs(ov[m]["tempo_total_min"] - tot[m]) < 1e-9 and abs(ov[m]["tempo_geo_v2002"] - geo[m]) < 1e-9, m
n_best = {m: sum(1 for d in S if best[d] == m) for m in M}
n_fast = {m: sum(1 for d in S if fast[d] == m) for m in M}
dif = {d: mean[(d, "PLS-Net v2028")] - mean[(d, ECN)] for d in S}                       # sensibilidade (descritiva, post hoc): media sem os dois datasets com maior vantagem de v2028
top2 = sorted(S, key=lambda d: -dif[d])[:2]
sens = {"dif_media_20": st.mean(dif.values()), "dois_maiores": [NAME[d] for d in top2], "dif_dois": [dif[d] for d in top2], "dif_media_sem_dois": st.mean(dif[d] for d in S if d not in top2),
        "mediana_dif": st.median(dif.values()), "n_v2028_acima": sum(1 for x in dif.values() if x > 0)}
info = {"sens": sens, "n_runs": N_RUNS, "mean_acc": mm, "total_min": tot, "geo_v2002": geo, "n_best_acc": {k: v for k, v in n_best.items() if v}, "n_fastest": {k: v for k, v in n_fast.items() if v},
        "best_by_dataset": {NAME[d]: best[d] for d in A.ALL}}
(ROOT / "docs" / "_tabelas_20_en.md").write_text("\n<<<>>>\n".join([T_D20, T_PLS, T_ACCA, T_ACCB, T_TIME, json.dumps(info, ensure_ascii=False)]), encoding="utf-8")
for t in (T_D20, T_PLS, T_ACCA, T_ACCB, T_TIME):
    print(t, "\n")
print(json.dumps(info, ensure_ascii=False))
