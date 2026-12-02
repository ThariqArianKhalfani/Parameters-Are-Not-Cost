# -*- coding: utf-8 -*-
"""Analisis program penguatan PLS-Net (README 30.48 dan 30.50; aturan K5 sampai K15 dikunci SEBELUM data): XQ (lebar kanal), XW4 (K5, K6), XP (K7, K8), XC (K9), XS (K10), XK (K11), XF (K12 sampai K15) dan skor
perkiraan. Hasil sebagian aman: yang belum lengkap ditandai. Keluaran: results/public/analysis_gap.json. Pemakaian: python analyze_gap.py"""
from __future__ import annotations

import json
import math
import statistics as st

import analyze_q1 as q
import analyze_xw as xw
import common as C

XS_SETTINGS = ((0.2, 5e-4), (0.8, 5e-4), (0.4, 2.5e-4), (0.4, 1e-3))
ECN_R0_117K = 92.01          # ECN b5 32/7/8, 117 rb parameter, R0, tiga seed (XE e G1, GTX 1650; README 30.32)


def sel(rows, stage, tag, dataset="cifar10", gpu="5060", seeds=None):
    out = [r for r in rows if r["stage"] == stage and r["tag"] == tag and r["dataset"] == dataset and gpu in r["gpu"]]
    if seeds is not None:
        out = [r for r in out if r["seed"] in seeds]
    return out


def ag(runs):
    return xw.agg(runs) if runs else None


def diff_ci(A, B):
    if not A or not B or A["n"] < 2 or B["n"] < 2:
        return None
    w = q.welch(A["accs"], B["accs"])
    return {"d": w[0], "lo": w[1], "hi": w[2], "p": w[4]}


def ratio_ci(A, B):
    if not A or not B or A["n"] < 2 or B["n"] < 2:
        return None
    w = q.welch([math.log(x) for x in A["mins"]], [math.log(x) for x in B["mins"]])
    return {"rho": math.exp(w[0]), "lo": math.exp(w[1]), "hi": math.exp(w[2])}


def f2(x, d=2):
    return "–" if x is None else f"{x:.{d}f}"


def line(label, ok, val, floor=None):
    return {"item": label, "ok": bool(ok), "valor": val}


# ------------------------------------------------------------------------------------------------ XQ
def analyze_xq():
    f = C.RESULTS / "mechanism_5060_align.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text(encoding="utf-8"))
    pts = [p for p in d["pontos"] if "ms_passo" in p]
    by = {}
    for p in pts:
        by.setdefault(p["familia"], {})[p["rotulo"]] = p
    tab = {fam: {r: {"ms": p["ms_passo"], "ms_por_Melem": p["ms_por_Melem"], "params": p["params"], "volume": p["volume"]} for r, p in v.items()} for fam, v in by.items()}
    res = {"familias": tab, "itens": []}
    rt = by.get("resnettiny", {})
    if len(rt) >= 15:
        def unal(w):
            return [rt[f"w{k}"]["ms_por_Melem"] for k in (w - 2, w - 1, w + 1, w + 2) if f"w{k}" in rt and k % 8 != 0]
        ratios = {}
        for w in (16, 24):
            if f"w{w}" in rt and unal(w):
                ratios[w] = rt[f"w{w}"]["ms_por_Melem"] / st.mean(unal(w))
        if len(ratios) == 2:
            res["itens"].append(line("(Q1) tempo por M elementos em w = 16 e 24 pelo menos 20 % menor que a media dos vizinhos desalinhados", all(v <= 0.80 for v in ratios.values()), {k: round(v, 2) for k, v in ratios.items()}))
        if "w16" in rt and "w19" in rt:
            r3 = rt["w19"]["ms_por_Melem"] / rt["w16"]["ms_por_Melem"]
            res["itens"].append(line("(Q3) tempo por volume de w = 19 mais de 1,5 vez o de w = 16", r3 > 1.5, round(r3, 2)))
    pl = by.get("pls1_c3", {})
    if len(pl) >= 10 and all(k in pl for k in ("c3_62", "c3_63", "c3_64", "c3_65", "c3_66")):
        o = st.mean(pl[k]["ms_passo"] for k in ("c3_62", "c3_63", "c3_65", "c3_66"))
        r2 = pl["c3_64"]["ms_passo"] / o
        res["itens"].append(line("(Q2) PLS-Net com c3 = 64 pelo menos 15 % mais rapido que c3 = 62, 63, 65 e 66", r2 <= 0.85, round(r2, 2)))
    return res


# ------------------------------------------------------------------------------------------------ XW4 (K5, K6) e comparacoes de CIFAR-10
def cifar10_ref(rows, tag_kind, ep=50):
    if tag_kind == "v1":
        return ag(sel(rows, "XN2", f"pls1_E{ep}") + sel(rows, "XN5", f"pls1_E{ep}"))
    if tag_kind == "v2":
        return ag(sel(rows, "XN5", f"pls2_E{ep}"))
    if tag_kind == "alres":
        return ag(sel(rows, "XN5", f"alres1_E{ep}"))
    if tag_kind == "rt":
        return ag(sel(rows, "XT", f"resnettiny_c117450_E{ep}"))
    raise KeyError(tag_kind)


def analyze_xw4(rows):
    out = {"por_dataset": {}}
    for ds in xw.DS_ORDER:
        if ds == "cifar10":
            v1, v2, al = cifar10_ref(rows, "v1"), cifar10_ref(rows, "v2"), cifar10_ref(rows, "alres")
        else:
            v1 = ag(sel(rows, "XW1", "pls1_E50", ds, "5060"))
            v2 = ag(sel(rows, "XW4", "pls2_E50", ds, "5060"))
            al = ag(sel(rows, "XW4", "alres1_E50", ds, "5060"))
        rec = {"v1": v1 and {"n": v1["n"], "acc": v1["acc"]}, "v2": v2 and {"n": v2["n"], "acc": v2["acc"]}, "alres": al and {"n": al["n"], "acc": al["acc"]}}
        d5, d6 = diff_ci(v1, al), diff_ci(v1, v2)
        if d5 and v1["n"] >= 3 and al["n"] >= 3:
            rec["k5"] = {**d5, "classe": "A+" if d5["lo"] > 0 else ("A=" if d5["lo"] >= -0.5 else "A-"), "rho": ratio_ci(v1, al)}
        if d6 and v1["n"] >= 3 and v2["n"] >= 3:
            rec["k6"] = {**d6, "classe": "R+" if d6["lo"] > 0 else "R0", "rho": ratio_ci(v1, v2)}
        out["por_dataset"][ds] = rec
    k5 = [r.get("k5") for r in out["por_dataset"].values()]
    k6 = [r.get("k6") for r in out["por_dataset"].values()]
    n5, n6 = sum(1 for k in k5 if k and k["classe"] == "A+"), sum(1 for k in k6 if k and k["classe"] == "R+")
    full5, full6 = all(k is not None for k in k5), all(k is not None for k in k6)
    out["k5"] = {"n_Amais": n5, "completo": full5, "veredito": None if not full5 else ("didukung" if n5 >= 6 else ("sebagian" if n5 >= 4 else "tidak didukung"))}
    out["k6"] = {"n_Rmais": n6, "completo": full6, "veredito": None if not full6 else ("didukung" if n6 >= 5 else ("sebagian" if n6 >= 3 else "tidak didukung"))}
    items = []
    if full5:
        items.append(line("(W1) K5 'didukung' (A+ em >= 6 de 9)", out["k5"]["veredito"] == "didukung", f"{n5} de 9 -> {out['k5']['veredito']}"))
    if full6:
        items.append(line("(W2) K6 'didukung' (R+ em >= 5 de 9)", out["k6"]["veredito"] == "didukung", f"{n6} de 9 -> {out['k6']['veredito']}"))
    rh = [out["por_dataset"][d].get("k5", {}).get("rho") for d in xw.XW_DS]
    if all(r is not None for r in rh):
        items.append(line("(W3) razao de tempo v1/ResNet selaras entre 0,9 e 1,4 nos 8 datasets XW", all(0.9 <= r["rho"] <= 1.4 for r in rh), ", ".join(f"{xw.DS_NAME[d]} {r['rho']:.2f}" for d, r in zip(xw.XW_DS, rh))))
    m = out["por_dataset"]["mnist"]
    if m["v1"] and m["alres"] and m["v1"]["n"] >= 3 and m["alres"]["n"] >= 3:
        items.append(line("(W4) MNIST: |v1 - ResNet selaras| <= 0,2 ponto", abs(m["v1"]["acc"] - m["alres"]["acc"]) <= 0.2, f"{m['v1']['acc'] - m['alres']['acc']:+.2f}"))
    out["itens"] = items
    return out


# ------------------------------------------------------------------------------------------------ XP (K7, K8)
def analyze_xp(rows):
    names = {21: "P0", 22: "P32", 23: "P16", 24: "P8"}
    cells = {ep: {n: ag(sel(rows, "XP", f"pls{v}_E{ep}")) for v, n in names.items()} for ep in (50, 200)}
    out = {"celulas": {ep: {n: a and {"n": a["n"], "acc": a["acc"], "min": a["min"], "params": a["params"]} for n, a in c.items()} for ep, c in cells.items()}}
    c = cells[200]
    ok = all(c[n] and c[n]["n"] >= 3 for n in names.values())
    out["completo200"] = ok
    items = []
    if ok:
        rho = {x: ratio_ci(c[x], c["P0"]) for x in ("P32", "P16", "P8")}
        dlt = {x: diff_ci(c[x], c["P0"]) for x in ("P32", "P16", "P8")}
        out["rho"], out["delta"] = rho, dlt
        k7 = rho["P32"]["lo"] >= 1.5 and rho["P8"]["hi"] <= 1.3 and rho["P32"]["rho"] > rho["P16"]["rho"] > rho["P8"]["rho"]
        k8 = dlt["P8"]["lo"] > 0 and dlt["P8"]["d"] >= max(dlt["P16"]["d"], dlt["P32"]["d"]) - 0.3
        out["k7"], out["k8"] = bool(k7), bool(k8)
        out["veredito"] = "didukung" if (k7 and k8) else ("sebagian" if k7 else "tidak didukung")
        items += [line("(P1a) limite inferior de rho_32 >= 1,5", rho["P32"]["lo"] >= 1.5, f"{rho['P32']['rho']:.2f} [{rho['P32']['lo']:.2f}, {rho['P32']['hi']:.2f}]"),
                  line("(P1b) limite superior de rho_8 <= 1,3", rho["P8"]["hi"] <= 1.3, f"{rho['P8']['rho']:.2f} [{rho['P8']['lo']:.2f}, {rho['P8']['hi']:.2f}]"),
                  line("(P1c) ordem rho_32 > rho_16 > rho_8", rho["P32"]["rho"] > rho["P16"]["rho"] > rho["P8"]["rho"], f"{rho['P32']['rho']:.2f} > {rho['P16']['rho']:.2f} > {rho['P8']['rho']:.2f}"),
                  line("(P2a) limite inferior de delta_8 > 0 aos 200 epocas", dlt["P8"]["lo"] > 0, f"{dlt['P8']['d']:+.2f} [{dlt['P8']['lo']:+.2f}, {dlt['P8']['hi']:+.2f}]"),
                  line("(P2b) delta_8 >= max(delta_16, delta_32) - 0,3", dlt["P8"]["d"] >= max(dlt["P16"]["d"], dlt["P32"]["d"]) - 0.3, f"d8 {dlt['P8']['d']:+.2f}; d16 {dlt['P16']['d']:+.2f}; d32 {dlt['P32']['d']:+.2f}"),
                  line("(P2c) veredito 'didukung'", out["veredito"] == "didukung", out["veredito"])]
    out["itens"] = items
    return out


# ------------------------------------------------------------------------------------------------ XC (K9)
def analyze_xc(rows):
    out = {}
    for ep in (50, 200):
        rt = ag(sel(rows, "XC", f"resnettiny_E{ep}", seeds=(3, 4, 5, 6, 7)))
        v1 = ag(sel(rows, "XC", f"pls1_E{ep}", seeds=(3, 4, 5, 6, 7)))
        out[ep] = {"rt": rt and {"n": rt["n"], "acc": rt["acc"]}, "v1": v1 and {"n": v1["n"], "acc": v1["acc"]}}
        if rt and v1 and rt["n"] >= 3 and v1["n"] >= 3:
            out[ep]["k1"] = xw.k1_class(v1, rt)
    done = all("k1" in out[ep] for ep in (50, 200)) and all(out[ep]["rt"]["n"] == 5 and out[ep]["v1"]["n"] == 5 for ep in (50, 200))
    cls = [out[ep]["k1"]["classe"] for ep in (50, 200) if "k1" in out[ep]]
    nok = sum(1 for c_ in cls if c_ in ("D", "D+"))
    res = {"por_epoca": out, "completo": done, "veredito": None if not done else ("terkonfirmasi" if nok == 2 else ("sebagian" if nok == 1 else "tidak terkonfirmasi"))}
    items = []
    if "k1" in out[50] and out[50]["rt"]["n"] == 5:
        items.append(line("(C1) classe D+ aos 50 epocas", out[50]["k1"]["classe"] == "D+", out[50]["k1"]["classe"]))
    if "k1" in out[200] and out[200]["rt"]["n"] == 5:
        items.append(line("(C2) classe D+ aos 200 epocas", out[200]["k1"]["classe"] == "D+", out[200]["k1"]["classe"]))
    if done:
        items.append(line("(C3) v1 confirmado (D ou D+ nos dois comprimentos)", res["veredito"] == "terkonfirmasi", res["veredito"]))
    res["itens"] = items
    return res


# ------------------------------------------------------------------------------------------------ XS (K10)
def analyze_xs(rows):
    out = {}
    for lr, wd in XS_SETTINGS:
        rt = ag(sel(rows, "XS", f"resnettiny_lr{lr}_wd{wd}"))
        v1 = ag(sel(rows, "XS", f"pls1_lr{lr}_wd{wd}"))
        out[f"{lr}|{wd}"] = {"rt": rt and {"n": rt["n"], "acc": rt["acc"]}, "v1": v1 and {"n": v1["n"], "acc": v1["acc"]}, "k1": xw.k1_class(v1, rt) if (rt and v1 and rt["n"] >= 3 and v1["n"] >= 3) else None}
    base = {"rt": ag(sel(rows, "XT", "resnettiny_c117450_E50")), "v1": ag(sel(rows, "XN2", "pls1_E50"))}
    out["base"] = {"k1": xw.k1_class(base["v1"], base["rt"]) if base["rt"] and base["v1"] else None}
    done = all(out[k]["k1"] is not None for k in out if k != "base")
    nok = sum(1 for k in out if k != "base" and out[k]["k1"] and out[k]["k1"]["classe"] in ("D", "D+"))
    res = {"por_ajuste": out, "completo": done, "veredito": None if not done else ("tangguh" if nok == 4 else ("sebagian" if nok == 3 else "tidak tangguh"))}
    items = []
    if done:
        items.append(line("(S1) v1 robusto (D ou D+ nos 4 ajustes)", res["veredito"] == "tangguh", f"{nok} de 4 -> {res['veredito']}"))
        k02, k25 = out["0.2|0.0005"]["k1"], out["0.4|0.00025"]["k1"]
        items.append(line("(S2) v1 D+ com lr 0,2 e com wd 2,5e-4", k02["classe"] == "D+" and k25["classe"] == "D+", f"lr0,2 {k02['classe']}; wd2,5e-4 {k25['classe']}"))
    import glob
    nfail = 0
    for f in glob.glob(str(C.RESULTS / "failures_XS*.jsonl")):
        nfail += sum(1 for l in open(f, encoding="utf-8") if "tidak hingga" in l or "diverged" in l)
    n_done = sum(len(sel(rows, "XS", f"{m}_lr{lr}_wd{wd}")) for lr, wd in XS_SETTINGS for m in ("resnettiny", "pls1"))
    res["n_divergencias"], res["n_runs"] = nfail, n_done
    if n_done == 24 or nfail > 0:
        items.append(line("(S3) nenhuma corrida divergiu", nfail == 0, f"{nfail} divergencias em {n_done} corridas concluidas"))
    res["itens"] = items
    return res


# ------------------------------------------------------------------------------------------------ XK (K11)
def analyze_xk(rows):
    v1k = ag(sel(rows, "XK", "pls1_KD150_cutmix_50k"))
    rtk = ag(sel(rows, "XK", "resnettiny_KD150_cutmix_50k"))
    v1r = ag(sel(rows, "XN5", "pls1_E200"))
    rtr = ag(sel(rows, "XT", "resnettiny_c117450_E200"))
    out = {"v1_receita": v1k and {"n": v1k["n"], "acc": v1k["acc"], "sd": v1k["sd"], "min": v1k["min"]}, "rt_receita": rtk and {"n": rtk["n"], "acc": rtk["acc"], "min": rtk["min"]},
           "v1_r0": v1r and {"n": v1r["n"], "acc": v1r["acc"]}, "rt_r0": rtr and {"n": rtr["n"], "acc": rtr["acc"]}}
    items = []
    if v1k and v1k["n"] >= 3 and v1r and v1r["n"] >= 3:
        da = diff_ci(v1k, v1r)
        out["k11a"] = {**da, "ajuda": bool(da["d"] >= 0.5 and da["lo"] > 0)}
        # K11(b): contra a media de ECN R0 117 rb (n = 3; constante); selang de v1_receita em torno de sua media (t de uma amostra)
        a = v1k["accs"]
        se = st.stdev(a) / math.sqrt(len(a))
        from scipy import stats as sps
        t = sps.t.ppf(0.975, len(a) - 1)
        d = st.mean(a) - ECN_R0_117K
        lo = d - t * se
        out["k11b"] = {"d": d, "lo": lo, "hi": d + t * se, "comparavel": bool(d >= -1.0 and lo >= -1.5)}
        items += [line("(K1) a receita ajuda v1 (>= +0,5 e limite inferior > 0)", out["k11a"]["ajuda"], f"{da['d']:+.2f} [{da['lo']:+.2f}, {da['hi']:+.2f}]"),
                  line("(K2) v1 com receita comparavel ao ECN R0 (>= -1,0; limite inferior >= -1,5)", out["k11b"]["comparavel"], f"{d:+.2f} [{lo:+.2f}, {d + t * se:+.2f}] em relacao a {ECN_R0_117K}"),
                  line("(K3) acuracia media de v1 com receita >= 92,0", v1k["acc"] >= 92.0, f"{v1k['acc']:.2f}")]
    out["itens"] = items
    return out


# ------------------------------------------------------------------------------------------------ XF (K12 a K15), GTX 1650
def analyze_xf(rows):
    def r1650(stage, tag):
        return sel(rows, stage, tag, "cifar10", "1650")
    keys = set(q.C10_1650.get("ResNet-tiny", ()))
    rt_runs = [r for r in rows if r["dataset"] == "cifar10" and "1650" in r["gpu"] and (r["stage"], r["tag"]) in keys]
    rt = ag(rt_runs)
    v1, v2, al = ag(r1650("XF", "pls1_c117450")), ag(r1650("XF", "pls2_c117450")), ag(r1650("XF", "alres1_c117450"))
    out = {"rt": rt and {"n": rt["n"], "acc": rt["acc"], "min": rt["min"]}, "v1": v1 and {"n": v1["n"], "acc": v1["acc"], "min": v1["min"]}, "v2": v2 and {"n": v2["n"], "acc": v2["acc"], "min": v2["min"]}, "alres": al and {"n": al["n"], "acc": al["acc"], "min": al["min"]}}
    items = []
    if v1 and rt and v1["n"] >= 3 and rt["n"] >= 3:
        rho = ratio_ci(v1, rt)
        out["k12"] = {**rho, "veredito": "bertahan" if rho["hi"] < 0.85 else ("hilang" if rho["lo"] >= 0.85 else "sebagian")}
        out["k15"] = diff_ci(v1, rt)
        items.append(line("(F1) K12 'hilang' (limite inferior de rho >= 0,85)", out["k12"]["veredito"] == "hilang", f"rho {rho['rho']:.2f} [{rho['lo']:.2f}, {rho['hi']:.2f}] -> {out['k12']['veredito']}"))
        items.append(line("(F5) tempo de v1 entre 0,9 e 1,3 vez o de ResNet-tiny", 0.9 <= rho["rho"] <= 1.3, f"{rho['rho']:.2f}"))
        items.append(line("(F4) acuracia media de v1 >= 90,5 %", v1["acc"] >= 90.5, f"{v1['acc']:.2f}"))
    if v1 and v2 and v1["n"] >= 3 and v2["n"] >= 3:
        d = diff_ci(v1, v2)
        out["k13"] = {**d, "classe": "R+" if d["lo"] > 0 else "R0"}
        items.append(line("(F2) K13 classe R+ (v1 melhor que v2)", out["k13"]["classe"] == "R+", f"{d['d']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]"))
    if v1 and al and v1["n"] >= 3 and al["n"] >= 3:
        d = diff_ci(v1, al)
        out["k14"] = {**d, "classe": "A+" if d["lo"] > 0 else ("A=" if d["lo"] >= -0.5 else "A-")}
        items.append(line("(F3) K14 classe A+ (v1 melhor que o ResNet selaras)", out["k14"]["classe"] == "A+", f"{d['d']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]"))
    out["itens"] = items
    return out


def main():
    rows = q.load()
    res = {"xq": analyze_xq(), "xw4": analyze_xw4(rows), "xp": analyze_xp(rows), "xc": analyze_xc(rows), "xs": analyze_xs(rows), "xk": analyze_xk(rows), "xf": analyze_xf(rows)}
    print("=== XQ: varredura de alinhamento de largura ===")
    xq = res["xq"]
    if xq is None:
        print("  ainda sem results/mechanism_5060_align.json")
    else:
        for fam, d in xq["familias"].items():
            print(f"  {fam}: {len(d)} pontos")
            for lab, p in d.items():
                print(f"     {lab:8s} par {p['params']:>8,d} volume {p['volume'] / 1e6:5.3f} M | passo {p['ms']:6.2f} ms | {p['ms_por_Melem']:6.2f} ms por M elementos")
    print("\n=== XW4: controles em todos os datasets (50 epocas) ===")
    for ds in xw.DS_ORDER:
        r = res["xw4"]["por_dataset"][ds]
        k5, k6 = r.get("k5"), r.get("k6")
        print(f"  {xw.DS_NAME[ds]:14s} K5 (v1 - selaras): " + ("incompleto" if not k5 else f"{k5['classe']} {k5['d']:+.2f} [{k5['lo']:+.2f}, {k5['hi']:+.2f}] rho {k5['rho']['rho']:.2f}") + " | K6 (v1 - v2): " + ("incompleto" if not k6 else f"{k6['classe']} {k6['d']:+.2f} [{k6['lo']:+.2f}, {k6['hi']:+.2f}]"))
    print(f"  K5: {res['xw4']['k5']['n_Amais']} A+; veredito {res['xw4']['k5']['veredito'] or 'pendente'} | K6: {res['xw4']['k6']['n_Rmais']} R+; veredito {res['xw4']['k6']['veredito'] or 'pendente'}")
    print("\n=== XP: posicao da repeticao (CIFAR-10) ===")
    for ep in (50, 200):
        print(f"  {ep} epocas: " + "; ".join(f"{n} {('%.2f / %.2f min (n=%d)' % (a['acc'], a['min'], a['n'])) if a else '–'}" for n, a in res["xp"]["celulas"][ep].items()))
    if res["xp"].get("completo200"):
        print(f"  K7 {'sim' if res['xp']['k7'] else 'nao'}; K8 {'sim' if res['xp']['k8'] else 'nao'}; veredito: {res['xp']['veredito']}")
    print("\n=== XC: replicacao confirmatoria (seeds 3 a 7) ===")
    for ep in (50, 200):
        k = res["xc"]["por_epoca"][ep].get("k1")
        print(f"  {ep} epocas: " + ("pendente" if not k else f"classe {k['classe']}; delta {k['d']:+.2f} [{k['lo']:+.2f}, {k['hi']:+.2f}]; rho {k['rho']:.2f} [{k['rho_lo']:.2f}, {k['rho_hi']:.2f}]"))
    print(f"  veredito K9: {res['xc']['veredito'] or 'pendente'}")
    print("\n=== XS: sensibilidade a lr e wd (50 epocas) ===")
    for k, v in res["xs"]["por_ajuste"].items():
        kk = v["k1"]
        print(f"  {k:16s} " + ("pendente" if not kk else f"classe {kk['classe']}; delta {kk['d']:+.2f} [{kk['lo']:+.2f}, {kk['hi']:+.2f}]; rho {kk['rho']:.2f}"))
    print(f"  veredito K10: {res['xs']['veredito'] or 'pendente'} ({res['xs']['n_runs']} de 24 corridas; {res['xs']['n_divergencias']} divergencias)")
    print("\n=== XK: receita final (CIFAR-10, 200 epocas) ===")
    xk = res["xk"]
    print("  " + (f"v1 com receita {xk['v1_receita']['acc']:.2f} (n={xk['v1_receita']['n']}); R0 {xk['v1_r0']['acc']:.2f}" if xk["v1_receita"] else "pendente"))
    print("\n=== XF: GTX 1650 ===")
    xf = res["xf"]
    for k in ("rt", "v1", "v2", "alres"):
        v = xf.get(k)
        print(f"  {k:6s} " + ("pendente" if not v else f"{v['acc']:.2f} em {v['min']:.1f} min (n={v['n']})"))
    allitems = []
    for nome in ("xq", "xw4", "xp", "xc", "xs", "xk", "xf"):
        its = (res[nome] or {}).get("itens", []) if res[nome] else []
        allitems += [(nome.upper(), i) for i in its]
    print("\nPLACAR DAS PREVISOES (30.48 e 30.50; so itens com dados completos):")
    for nome, i in allitems:
        print(f"  {nome:5s} {'OK ' if i['ok'] else 'FALHOU'} {i['item']}: {i['valor']}")
    if not allitems:
        print("  (nenhum item completo ainda)")
    (C.RESULTS / "public" / "analysis_gap.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print("\ntersimpan results/public/analysis_gap.json")


if __name__ == "__main__":
    main()
