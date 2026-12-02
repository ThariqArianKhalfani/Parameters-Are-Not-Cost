# -*- coding: utf-8 -*-
"""Analisis benchmark multi-dataset XW (README 30.46; aturan K1 sampai K4 dikunci SEBELUM data). Membaca runs_XW1, XW1E, XW2, XW3 (dataset baru dan CIFAR-100) dan, untuk CIFAR-10, runs XT dan XN
(resep, GPU dan jadwal sama). Hasil sebagian aman: dataset atau model yang belum lengkap ditandai dan tidak masuk putusan.
Keluaran: results/public/analysis_xw.json; mencetak tabel akurasi, waktu, putusan K1 per dataset, K2, K3 (Friedman dan Nemenyi), K4 dan skor perkiraan.
Pemakaian (python penandatangan dasar dengan PYTHONPATH ke venv): python analyze_xw.py"""
from __future__ import annotations

import json
import math
import statistics as st

import numpy as np
from scipy import stats

import analyze_q1 as q
import common as C

DS_ORDER = ("cifar10", "cifar100", "fmnist", "mnist", "kmnist", "svhn", "eurosat", "gtsrb", "bloodmnist")
DS_NAME = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "fmnist": "Fashion-MNIST", "mnist": "MNIST", "kmnist": "KMNIST", "svhn": "SVHN", "eurosat": "EuroSAT", "gtsrb": "GTSRB", "bloodmnist": "BloodMNIST"}
XW_DS = tuple(d for d in DS_ORDER if d != "cifar10")
IMBALANCED = ("svhn", "gtsrb", "bloodmnist")
CORE = ("ResNet-tiny", "RepNet", "PLS-Net v1", "PLS-Net v12", "ResNet-8", "MobileNetV3-small")
DWISE = ("MobileNetV2", "ShuffleNetV2", "GhostNet")
ALL = CORE + ("ECN",) + DWISE
XW_TAG = {"ResNet-tiny": "resnettiny", "RepNet": "repnet", "PLS-Net v1": "pls1", "PLS-Net v12": "pls12", "ResNet-8": "resnet8", "MobileNetV3-small": "mbv3small", "ECN": "ecn",
          "MobileNetV2": "mbv2", "ShuffleNetV2": "shufflenetv2", "GhostNet": "ghostnet"}
XT_TAG = {"ResNet-tiny": "resnettiny", "RepNet": "repnet", "ResNet-8": "resnet8", "MobileNetV3-small": "mbv3small", "MobileNetV2": "mbv2", "ShuffleNetV2": "shufflenetv2", "GhostNet": "ghostnet"}
Q_NEMENYI_005 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}
_LAB = {}


def xw_stage(label, ep):
    if ep == 50:
        return "XW1E" if label == "ECN" else ("XW3" if label in DWISE else "XW1")
    return "XW2"


def select(rows, ds, label, ep):
    """Run (RTX 5060, resep R0) do modelo `label`, dataset `ds`, jadwal `ep` epoch."""
    if ds == "cifar10":
        if label in XT_TAG:
            f = lambda r: r["stage"] == "XT" and r["tag"] == f"{XT_TAG[label]}_c117450_E{ep}"  # noqa: E731
        elif label == "ECN":
            f = lambda r: r["stage"] == "XT" and r["tag"] == f"ecn_b5_32_78_c117450_E{ep}"  # noqa: E731
        elif label == "PLS-Net v1":
            f = lambda r: (r["stage"] == "XN2" and r["tag"] == f"pls1_E{ep}") or (r["stage"] == "XN5" and r["tag"] == f"pls1_E{ep}")  # noqa: E731
        elif label == "PLS-Net v12":
            f = lambda r: r["stage"] == "XN4" and r["tag"] == f"pls12_E{ep}"  # noqa: E731
        else:
            return []
        return [r for r in rows if r["dataset"] == "cifar10" and "5060" in r["gpu"] and f(r)]
    stg = xw_stage(label, ep)
    tag = f"{XW_TAG[label]}_E{ep}"
    return [r for r in rows if r["stage"] == stg and r["tag"] == tag and r["dataset"] == ds]


def _safe(r):
    return r["run_id"].replace("|", "_").replace("/", "x")


def balanced(ds, runs):
    """Acuracia seimbang (media do recall por kelas, em %) de cada run, a partir das predicoes salvas; lista vazia se faltar arquivo."""
    if ds not in _LAB:
        _LAB[ds] = C.test_labels(ds)
    y = _LAB[ds]
    out = []
    for r in runs:
        f = C.RESULTS / "preds" / f"{_safe(r)}.npy"
        if not f.exists():
            return []
        p = np.load(f)
        if p.shape != y.shape:
            return []
        out.append(100.0 * float(np.mean([(p[y == c] == c).mean() for c in np.unique(y)])))
    return out


def agg(runs, ds=None, with_bal=False):
    if not runs:
        return None
    a = [r["test_acc"] for r in runs]
    t = [r["train_time_s"] / 60 for r in runs]
    out = {"n": len(runs), "acc": st.mean(a), "sd": st.stdev(a) if len(a) > 1 else None, "accs": a, "min": st.mean(t), "mins": t, "params": runs[0]["params_deploy"], "seeds": sorted(r["seed"] for r in runs)}
    if with_bal and ds is not None:
        b = balanced(ds, runs)
        out["bal"] = st.mean(b) if b else None
        out["bals"] = b
    return out


def k1_class(A, B):
    """Regra K1 (README 30.46): D+, D, T ou N; None se faltarem seeds."""
    if not A or not B or A["n"] < 3 or B["n"] < 3:
        return None
    w = q.welch(A["accs"], B["accs"])
    wt = q.welch([math.log(x) for x in A["mins"]], [math.log(x) for x in B["mins"]])
    rho, rlo, rhi = math.exp(wt[0]), math.exp(wt[1]), math.exp(wt[2])
    d, lo, hi = w[0], w[1], w[2]
    if rhi < 0.85:
        cls = "D+" if lo > 0 else ("D" if lo >= -0.5 else "T")
    else:
        cls = "N"
    return {"d": d, "lo": lo, "hi": hi, "rho": rho, "rho_lo": rlo, "rho_hi": rhi, "classe": cls}


def compute(rows):
    res = {"cells": {}, "k1": {}, "ep": {}}
    for ds in DS_ORDER:
        res["cells"][ds] = {}
        for lab in ALL:
            for ep in (50, 200):
                runs = select(rows, ds, lab, ep)
                if runs:
                    res["cells"][ds].setdefault(lab, {})[ep] = agg(runs, ds, with_bal=(ds != "cifar10" or True))
    # K1 por dataset (50 epocas): v1 e v12 contra ResNet-tiny
    for ds in DS_ORDER:
        c = res["cells"][ds]
        rt = c.get("ResNet-tiny", {}).get(50)
        res["k1"][ds] = {}
        for lab in ("PLS-Net v1", "PLS-Net v12"):
            res["k1"][ds][lab] = k1_class(c.get(lab, {}).get(50), rt)
    # K1 aos 200 epocas (v1 contra ResNet-tiny; descritivo)
    res["k1_200"] = {ds: k1_class(res["cells"][ds].get("PLS-Net v1", {}).get(200), res["cells"][ds].get("ResNet-tiny", {}).get(200)) for ds in DS_ORDER}
    # K2
    cl = [res["k1"][ds]["PLS-Net v1"]["classe"] if res["k1"][ds]["PLS-Net v1"] else None for ds in DS_ORDER]
    done = [x for x in cl if x is not None]
    n_ok = sum(1 for x in done if x in ("D", "D+"))
    res["k2"] = {"n_dataset": len(done), "n_D_ou_Dmais": n_ok, "completo": len(done) == len(DS_ORDER),
                 "veredito": None if len(done) < len(DS_ORDER) else ("didukung" if n_ok >= 7 else ("sebagian" if n_ok >= 5 else "tidak didukung"))}
    # K3: Friedman nos seis modelos nucleo, 50 epocas, datasets completos
    comp = [ds for ds in DS_ORDER if all(res["cells"][ds].get(m, {}).get(50) and res["cells"][ds][m][50]["n"] >= 3 for m in CORE)]
    res["k3"] = {"datasets": comp, "N": len(comp)}
    if len(comp) >= 3:
        M = np.array([[res["cells"][ds][m][50]["acc"] for m in CORE] for ds in comp])      # N x k
        ranks = np.array([stats.rankdata(-row, method="average") for row in M])
        mean_rank = ranks.mean(axis=0)
        fr = stats.friedmanchisquare(*[M[:, j] for j in range(M.shape[1])])
        k = len(CORE)
        cd = Q_NEMENYI_005[k] * math.sqrt(k * (k + 1) / (6.0 * len(comp)))
        res["k3"].update({"mean_rank": dict(zip(CORE, [float(x) for x in mean_rank])), "chi2": float(fr.statistic), "p": float(fr.pvalue), "CD": cd,
                          "pares_alem_CD": [(CORE[i], CORE[j], float(abs(mean_rank[i] - mean_rank[j]))) for i in range(k) for j in range(i + 1, k) if abs(mean_rank[i] - mean_rank[j]) > cd]})
    # K4: ECN contra ResNet-tiny (n=1 para ECN)
    res["k4"] = {}
    for ds in DS_ORDER:
        e = res["cells"][ds].get("ECN", {}).get(50)
        rt = res["cells"][ds].get("ResNet-tiny", {}).get(50)
        if e and rt:
            res["k4"][ds] = {"rho": e["min"] / rt["min"], "d": e["acc"] - rt["acc"], "n_ecn": e["n"]}
    return res


def fm(x, d=2):
    return "–" if x is None else f"{x:.{d}f}"


def pm(a, d=2):
    if not a:
        return "–"
    return f"{a['acc']:.{d}f}" + (f" ± {a['sd']:.{d}f}" if a["sd"] is not None else "") + ("" if a["n"] >= 3 else f" (n={a['n']})")


def score(res):
    """Placar das previsoes de README 30.46 (so itens com dados completos)."""
    out = []
    c = res["cells"]

    def have(ds, lab, ep=50, n=3):
        a = c[ds].get(lab, {}).get(ep)
        return a is not None and a["n"] >= n
    # (1) razao v1/RT entre 0,45 e 0,75 em todos os oito XW
    r = {ds: c[ds]["PLS-Net v1"][50]["min"] / c[ds]["ResNet-tiny"][50]["min"] for ds in XW_DS if have(ds, "PLS-Net v1") and have(ds, "ResNet-tiny")}
    if len(r) == len(XW_DS):
        n_in = sum(1 for v in r.values() if 0.45 <= v <= 0.75)
        out.append(("(1) razao de tempo v1/ResNet-tiny entre 0,45 e 0,75 em todos os 8 XW (>= 7 de 8 como piso)", f"{n_in} de 8 dentro; " + ", ".join(f"{DS_NAME[d]} {v:.2f}" for d, v in r.items()), n_in == 8, n_in >= 7))
    # (2) ECN/RT >= 8
    r2 = {ds: res["k4"][ds]["rho"] for ds in XW_DS if ds in res["k4"]}
    if len(r2) == len(XW_DS):
        out.append(("(2) razao de tempo ECN/ResNet-tiny >= 8 em todos os 8 XW", ", ".join(f"{DS_NAME[d]} {v:.1f}" for d, v in r2.items()), all(v >= 8 for v in r2.values()), None))
    # (3) ResNet-8 mais rapido em >= 7 de 8
    n3, tot3 = 0, 0
    for ds in XW_DS:
        if all(have(ds, m) for m in CORE):
            tot3 += 1
            n3 += min(CORE, key=lambda m: c[ds][m][50]["min"]) == "ResNet-8"
    if tot3 == len(XW_DS):
        out.append(("(3) ResNet-8 e o mais rapido por epoca em >= 7 de 8 datasets", f"{n3} de 8", n3 >= 7, None))
    # (4) MNIST: quatro modelos dentro de 0,2 e RT >= 99,4
    if all(have("mnist", m) for m in ("ResNet-tiny", "RepNet", "PLS-Net v1", "PLS-Net v12")):
        accs = [c["mnist"][m][50]["acc"] for m in ("ResNet-tiny", "RepNet", "PLS-Net v1", "PLS-Net v12")]
        out.append(("(4) MNIST: 4 modelos dentro de 0,2 pontos e ResNet-tiny >= 99,4 %", f"faixa {max(accs) - min(accs):.2f}; ResNet-tiny {c['mnist']['ResNet-tiny'][50]['acc']:.2f}", (max(accs) - min(accs) <= 0.2) and c["mnist"]["ResNet-tiny"][50]["acc"] >= 99.4, None))
    # (5) v1 D/D+ em >= 6 de 8 XW; K2; D+ em CIFAR-100
    k1x = [res["k1"][ds]["PLS-Net v1"] for ds in XW_DS]
    if all(k is not None for k in k1x):
        n5 = sum(1 for k in k1x if k["classe"] in ("D", "D+"))
        out.append(("(5a) v1 de classe D ou D+ em >= 6 de 8 datasets XW", f"{n5} de 8: " + ", ".join(f"{DS_NAME[d]} {res['k1'][d]['PLS-Net v1']['classe']}" for d in XW_DS), n5 >= 6, None))
        if res["k2"]["completo"]:
            out.append(("(5b) K2 'didukung' (>= 7 de 9)", f"{res['k2']['n_D_ou_Dmais']} de 9 -> {res['k2']['veredito']}", res["k2"]["veredito"] == "didukung", None))
        out.append(("(5c) v1 de classe D+ no CIFAR-100", res["k1"]["cifar100"]["PLS-Net v1"]["classe"], res["k1"]["cifar100"]["PLS-Net v1"]["classe"] == "D+", None))
    # (6) ECN > RT + 0,3 no CIFAR-100; >= 5 de 8; MNIST e KMNIST dentro de 0,3
    if len(res["k4"]) >= len(XW_DS) and all(ds in res["k4"] for ds in XW_DS):
        out.append(("(6a) ECN > ResNet-tiny + 0,3 no CIFAR-100", f"{res['k4']['cifar100']['d']:+.2f}", res["k4"]["cifar100"]["d"] > 0.3, None))
        n6 = sum(1 for ds in XW_DS if res["k4"][ds]["d"] > 0.3)
        out.append(("(6b) ECN > ResNet-tiny + 0,3 em >= 5 de 8 datasets", f"{n6} de 8", n6 >= 5, None))
        out.append(("(6c) ECN dentro de 0,3 do ResNet-tiny no MNIST e no KMNIST", f"MNIST {res['k4']['mnist']['d']:+.2f}; KMNIST {res['k4']['kmnist']['d']:+.2f}", abs(res["k4"]["mnist"]["d"]) <= 0.3 and abs(res["k4"]["kmnist"]["d"]) <= 0.3, None))
    # (7) Friedman
    k3 = res["k3"]
    if k3["N"] == len(DS_ORDER) and "p" in k3:
        mr = k3["mean_rank"]
        worst2 = sorted(CORE, key=lambda m: -mr[m])[:2]
        out.append(("(7a) Friedman rejeita igualdade (p < 0,05)", f"chi2 {k3['chi2']:.2f}, p {k3['p']:.4f}", k3["p"] < 0.05, None))
        out.append(("(7b) posto medio de v1 melhor que o de ResNet-tiny", f"v1 {mr['PLS-Net v1']:.2f} vs ResNet-tiny {mr['ResNet-tiny']:.2f}", mr["PLS-Net v1"] < mr["ResNet-tiny"], None))
        out.append(("(7c) os dois piores postos sao MobileNetV3-small e ResNet-8", f"piores: {worst2}", set(worst2) == {"MobileNetV3-small", "ResNet-8"}, None))
    # (8) acuracia seimbang < acuracia em SVHN e BloodMNIST para todo modelo
    pairs = []
    for ds in ("svhn", "bloodmnist"):
        for m in CORE:
            a = c[ds].get(m, {}).get(50)
            if a and a.get("bal") is not None:
                pairs.append(a["bal"] < a["acc"])
    if len(pairs) == 2 * len(CORE):
        out.append(("(8) acuracia seimbang < acuracia em SVHN e BloodMNIST para todo modelo", f"{sum(pairs)} de {len(pairs)}", all(pairs), None))
    return out


def fmt_k1(k):
    if k is None:
        return "dados incompletos"
    return "%s %+.2f [%+.2f, %+.2f] rho %.2f [%.2f, %.2f]" % (k["classe"], k["d"], k["lo"], k["hi"], k["rho"], k["rho_lo"], k["rho_hi"])


def main():
    rows = q.load()
    res = compute(rows)
    print("ACURACIA TESTE % (media ± SD; 3 seeds; ECN n=1) e MINUTOS DE TREINO, 50 EPOCAS (RTX 5060, R0)")
    head = f"{'dataset':14s} " + " | ".join(f"{m[:11]:>17s}" for m in ALL)
    print(head)
    for ds in DS_ORDER:
        cells = []
        for m in ALL:
            a = res["cells"][ds].get(m, {}).get(50)
            cells.append(f"{pm(a)[:12]:>12s} {fm(a['min'], 1) if a else '–':>4s}" if a else f"{'–':>17s}")
        print(f"{DS_NAME[ds]:14s} " + " | ".join(cells))
    print("\nACURACIA SEIMBANG % (50 epocas; so datasets desbalanceados e demais para referencia)")
    for ds in DS_ORDER:
        cells = [fm(res["cells"][ds].get(m, {}).get(50, {}).get("bal")) for m in CORE]
        print(f"  {DS_NAME[ds]:14s} " + " ".join(f"{x:>7s}" for x in cells))
    print("\nK1 (50 epocas): PLS-Net contra ResNet-tiny; classe, diferenca de acuracia [lo, hi], razao de tempo [rho_lo, rho_hi]")
    for ds in DS_ORDER:
        s = []
        for lab in ("PLS-Net v1", "PLS-Net v12"):
            k = res["k1"][ds][lab]
            s.append(f"{lab}: {fmt_k1(k)}")
        print(f"  {DS_NAME[ds]:14s} " + " | ".join(s))
    k2 = res["k2"]
    print(f"\nK2: v1 em D ou D+ em {k2['n_D_ou_Dmais']} de {k2['n_dataset']} datasets com dados; veredito: {k2['veredito'] or 'pendente (faltam datasets)'}")
    k3 = res["k3"]
    if "p" in k3:
        print(f"K3: Friedman sobre {k3['N']} datasets: chi2 {k3['chi2']:.2f}, p {k3['p']:.4f}; CD Nemenyi {k3['CD']:.2f}; posto medio: " + ", ".join(f"{m} {v:.2f}" for m, v in k3["mean_rank"].items()))
        print("    pares alem do CD:", k3["pares_alem_CD"] or "nenhum")
    else:
        print(f"K3: pendente ({k3['N']} datasets completos)")
    print("K4 (ECN, n=1): " + ("; ".join(f"{DS_NAME[d]} rho {v['rho']:.1f}x, dif {v['d']:+.2f}" for d, v in res["k4"].items()) or "sem dados"))
    print("\nK1 aos 200 epocas (v1 contra ResNet-tiny; descritivo): " + "; ".join(f"{DS_NAME[d]} {k['classe']} {k['d']:+.2f}" for d, k in res["k1_200"].items() if k) or "sem dados")
    print("\nPLACAR DAS PREVISOES (30.46; so itens completos):")
    sc = score(res)
    for txt, val, ok, floor in sc:
        print(f"  {'OK ' if ok else 'FALHOU'} {txt}: {val}" + (f" [piso: {'ok' if floor else 'falhou'}]" if floor is not None else ""))
    if not sc:
        print("  (nenhum item completo ainda)")

    def ser(a):
        return None if a is None else {k: v for k, v in a.items() if k not in ("accs", "mins", "bals")}
    out = {"cells": {ds: {m: {str(ep): ser(a) for ep, a in d.items()} for m, d in c.items()} for ds, c in res["cells"].items()}, "k1": res["k1"], "k1_200": res["k1_200"], "k2": res["k2"], "k3": res["k3"], "k4": res["k4"],
           "placar": [{"item": t, "valor": v, "ok": bool(o)} for t, v, o, _ in sc]}
    (C.RESULTS / "public" / "analysis_xw.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print("\ntersimpan results/public/analysis_xw.json")


if __name__ == "__main__":
    main()
