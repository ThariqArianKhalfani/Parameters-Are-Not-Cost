# -*- coding: utf-8 -*-
"""Akurasi per waktu latih (POST HOC, deskriptif, tingkat bukti D; README 30.39): PLS-Net (XN2: v1 dan v4; XN4: v12; XN5: v1 pada 200 epoch) lawan tujuh keluarga XT dan ECN (satu seed), semuanya CIFAR-10,
RTX 5060, resep R0, jadwal 25/50/100/200 epoch (v1 dan v4 sampai 100 epoch sebelum XN5). Ukuran: (1) tabel akurasi dan menit per jadwal; (2) waktu-ke-akurasi 85/88/89/90 % dengan metode Eq. 3 yang sama dengan XT
(interpolasi linear akurasi terhadap log waktu, per seed); (3) selisih akurasi pada WAKTU SAMA terhadap keluarga XT terbaik pada waktu itu (interpolasi per seed, selang Welch 95 %); (4) himpunan non-dominasi
(Pareto) atas titik-titik rata-rata. KONTROL XN5 (aturan dikunci di README 30.39): K1 (pengulangan v1 lawan v2 pada waktu sama), K2 (v1 dan v12 lawan 'alres' selaras pada waktu sama), K3 (rasio waktu alres1/ResNet-tiny).
Tidak ada pemilihan varian baru di sini. Menulis results/public/analysis_apt.json dan mencetak ringkasan. Aman dijalankan kapan pun; dipakai oleh fill_manuscript.py dan make_paper_figs.py."""
from __future__ import annotations

import json
import math
import statistics as st

import analyze_q1 as q

SCHED = (25, 50, 100, 200)
TARGETS = q.XT_TARGETS
XT_ORDER = ("ResNet-tiny", "RepNet", "ResNet-8", "MobileNetV3-small", "MobileNetV2", "ShuffleNetV2", "GhostNet", "ECN b5 32/7/8")
PLS_ORDER = ("PLS-Net v1", "PLS-Net v4", "PLS-Net v12")
CTRL_ORDER = ("PLS-Net v2", "Aligned ResNet")
LABEL = {"ECN b5 32/7/8": "ECN (one seed)", "PLS-Net v2": "PLS-Net v2 (no repetition)", "Aligned ResNet": "Aligned ResNet (16, 32, 80)"}
MINUS = "−"


def collect(rows):
    """famili -> seed -> [(detik, akurasi uji, epoch)]; parameter inferensi per famili (CIFAR-10, RTX 5060)."""
    fam, par = {}, {}
    for r in rows:
        if r["dataset"] != "cifar10":
            continue
        name = None
        if r["stage"] == "XT" and "5060" in r["gpu"]:
            f = r["tag"].split("_c117450_E")[0]
            name = q.XT_LABEL.get(f, f)
        elif r["stage"] in ("XN2", "XN4", "XN5"):
            base = r["tag"].split("_E")[0]
            if base.startswith("pls"):
                v = int(base[3:])
                if (r["stage"] == "XN2" and v in (1, 4)) or (r["stage"] == "XN4" and v == 12) or (r["stage"] == "XN5" and v in (1, 2)):
                    name = f"PLS-Net v{v}"
            elif base.startswith("alres") and r["stage"] == "XN5":
                name = "Aligned ResNet"
        if name is None:
            continue
        fam.setdefault(name, {}).setdefault(r["seed"], []).append((r["train_time_s"], r["test_acc"], r["epochs"]))
        par[name] = r["params_deploy"]
    return fam, par


def interp_at(points, t):
    """akurasi pada waktu t (detik) dengan interpolasi linear terhadap log waktu antara titik-titik seed itu sendiri; None di luar rentang."""
    pts = sorted(points)
    if t < pts[0][0] or t > pts[-1][0]:
        return None
    for (t0, a0), (t1, a1) in zip(pts, pts[1:]):
        if t0 <= t <= t1:
            return a0 + (a1 - a0) * (math.log(t) - math.log(t0)) / (math.log(t1) - math.log(t0))
    return None


def sched_points(fam_data, name):
    """per jadwal: n, rata-rata dan SD akurasi, rata-rata waktu (menit), akurasi per seed."""
    out = {}
    for ep in SCHED:
        a, t = [], []
        for sd, pts in fam_data[name].items():
            for tt, aa, e in pts:
                if e == ep:
                    a.append(aa)
                    t.append(tt / 60)
        if a:
            out[ep] = {"n": len(a), "acc": st.mean(a), "sd": st.stdev(a) if len(a) > 1 else None, "min": st.mean(t), "accs": a}
    return out


def tta(fam_data, name):
    res = {}
    seeds = sorted(fam_data[name])
    for T in TARGETS:
        got = [q._tta_one([(t, a) for t, a, _ in fam_data[name][sd]], T) for sd in seeds]
        ok = [g[0] / 60 for g in got if g[0] is not None]
        res[int(T)] = {"n": len(seeds), "n_ok": len(ok), "mean": st.mean(ok) if ok else None, "sd": st.stdev(ok) if len(ok) > 1 else None, "upper": any(g[1] for g in got), "vals": ok}
    return res


def interp_family(fam_data, f, tP):
    """lista de acuracias por seed da familia f interpoladas no tempo tP (s); None se alguma seed nao cobre ou n < 3."""
    if f not in fam_data or len(fam_data[f]) < 3:
        return None
    vals = []
    for sd in sorted(fam_data[f]):
        v = interp_at([(t, a) for t, a, _ in fam_data[f][sd]], tP)
        if v is None:
            return None
        vals.append(v)
    return vals


def delta_tm(fam_data, sp, a_name, ep, b_name):
    """Delta no mesmo tempo: acuracia de A no jadwal ep menos acuracia de B interpolada no tempo medio de A (Welch 95 %, 3 seeds); None se faltar dado."""
    p = sp.get(a_name, {}).get(ep)
    if not p or p["n"] < 3:
        return None
    b = interp_family(fam_data, b_name, p["min"] * 60)
    if b is None:
        return None
    w = q.welch(p["accs"], b)
    return {"modelo": a_name, "epoch": ep, "min": p["min"], "acc": p["acc"], "contra": b_name, "acc_contra": st.mean(b), "d": w[0], "lo": w[1], "hi": w[2], "p": w[4]}


def compute(rows):
    fam, par = collect(rows)
    names = [n for n in XT_ORDER + PLS_ORDER + CTRL_ORDER if n in fam]
    sp = {n: sched_points(fam, n) for n in names}
    tt = {n: tta(fam, n) for n in names}
    out = {"fam": fam, "par": par, "names": names, "sp": sp, "tt": tt}
    # Tabel A (jadwal + waktu ke 89 e 90 %)
    tabA = []
    for n in names:
        cells = []
        for ep in SCHED:
            p = sp[n].get(ep)
            cells.append(f"{p['acc']:.2f} ({p['min']:.2f})" if p else "not run")
        t_cells = []
        for T in (89, 90):
            x = tt[n][T]
            if x["n_ok"] < x["n"]:
                t_cells.append("–")
            else:
                s = f"{x['mean']:.2f}" + (f" ± {x['sd']:.2f}" if x["sd"] is not None else "")
                t_cells.append(("≤ " if x["upper"] else "") + s)
        tabA.append([LABEL.get(n, n), f"{par[n]:,}"] + cells + t_cells)
    out["tabA"] = tabA
    # Tabel B (alvo, tercepat XT, razao)
    tabB = []
    for T in TARGETS:
        k = int(T)
        xt_ok = [(n, tt[n][k]) for n in XT_ORDER if n in tt and n != "ECN b5 32/7/8" and tt[n][k]["n_ok"] == tt[n][k]["n"] and tt[n][k]["n"] >= 3]
        xt_ok.sort(key=lambda x: x[1]["mean"])
        best = xt_ok[0] if xt_ok else None
        line = {"alvo": k, "xt_mais_rapido": best[0] if best else None, "xt_tempo": best[1]["mean"] if best else None, "xt_sd": best[1]["sd"] if best else None, "pls": {}}
        for n in PLS_ORDER + CTRL_ORDER:
            if n not in tt:
                continue
            x = tt[n][k]
            if x["n_ok"] < x["n"]:
                line["pls"][n] = None
                continue
            w = q.welch([math.log(v) for v in best[1]["vals"]], [math.log(v) for v in x["vals"]]) if best else None
            line["pls"][n] = {"mean": x["mean"], "sd": x["sd"], "upper": x["upper"], "razao": math.exp(w[0]) if w else None, "razao_lo": math.exp(w[1]) if w else None}
        tabB.append(line)
    out["tabB"] = tabB
    # Tabel C (PLS-Net contra a melhor familia XT no mesmo tempo)
    tabC = []
    for n in PLS_ORDER:
        if n not in fam:
            continue
        for ep in SCHED:
            p = sp[n].get(ep)
            if not p or p["n"] < 3:
                continue
            best = None
            for f in XT_ORDER:
                if f == "ECN b5 32/7/8":
                    continue
                vals = interp_family(fam, f, p["min"] * 60)
                if vals is not None and (best is None or st.mean(vals) > st.mean(best[1])):
                    best = (f, vals)
            if best is None:
                tabC.append({"modelo": n, "epoch": ep, "min": p["min"], "acc": p["acc"], "contra": None})
                continue
            w = q.welch(p["accs"], best[1])
            tabC.append({"modelo": n, "epoch": ep, "min": p["min"], "acc": p["acc"], "contra": best[0], "acc_contra": st.mean(best[1]), "d": w[0], "lo": w[1], "hi": w[2], "p": w[4]})
    out["tabC"] = tabC
    # Pareto
    pts = [(p["min"], p["acc"], n, ep) for n in names if n not in CTRL_ORDER for ep, p in sp[n].items()]
    front = sorted((t, a, n, ep) for t, a, n, ep in pts if not any((t2 <= t and a2 >= a and (t2 < t or a2 > a)) for t2, a2, n2, e2 in pts if (n2, e2) != (n, ep)))
    out["pareto"] = front
    pts_xt = [p for p in pts if p[2] in XT_ORDER]
    out["pareto_xt"] = sorted((t, a, n, ep) for t, a, n, ep in pts_xt if not any((t2 <= t and a2 >= a and (t2 < t or a2 > a)) for t2, a2, n2, e2 in pts_xt if (n2, e2) != (n, ep)))
    # Kontrol XN5 (README 30.39): K1, K2, K3
    ctrl = {"K1": None, "K2_v1": None, "K2_v12": None, "K3": None, "tempo_v1_v2": None}

    def verdict(a_name, b_name, yes, part, no):
        r = [delta_tm(fam, sp, a_name, e, b_name) for e in (50, 100)]
        if any(x is None for x in r):
            return None
        n_ok = sum(1 for x in r if x["lo"] > 0)
        return {"pontos": r, "n_lo_positivo": n_ok, "veredito": (yes if n_ok == 2 else part if n_ok == 1 else no)}

    if "PLS-Net v2" in fam and "PLS-Net v1" in fam:
        ctrl["K1"] = verdict("PLS-Net v1", "PLS-Net v2", "yes", "partial", "no")
        ratios = []
        for ep in SCHED:
            a, b = sp["PLS-Net v1"].get(ep), sp["PLS-Net v2"].get(ep)
            if a and b:
                ratios.append((ep, a["min"] / b["min"], a["acc"] - b["acc"]))
        ctrl["tempo_v1_v2"] = ratios
    if "Aligned ResNet" in fam:
        ctrl["K2_v1"] = verdict("PLS-Net v1", "Aligned ResNet", "ahead", "partly ahead", "not ahead")
        ctrl["K2_v12"] = verdict("PLS-Net v12", "Aligned ResNet", "ahead", "partly ahead", "not ahead")
        a, b = sp["Aligned ResNet"].get(100), sp["ResNet-tiny"].get(100)
        if a and b and a["n"] >= 3:
            r = a["min"] / b["min"]
            ctrl["K3"] = {"razao_100": r, "veredito": "explains most of the gap" if r <= 0.75 else ("alignment is not the main explanation" if r >= 0.9 else "partly")}
    out["ctrl"] = ctrl
    return out


def fmt_d(x):
    s = lambda v: f"{v:+.2f}".replace("-", MINUS)  # noqa: E731
    return f"{s(x['d'])} ({s(x['lo'])} to {s(x['hi'])})"


def table13_rows(res):
    return [list(r) for r in res["tabA"]]


def table14_rows(res):
    out = []
    for r in res["tabC"]:
        if r["contra"] is None:
            out.append([r["modelo"], str(r["epoch"]), f"{r['min']:.2f}", f"{r['acc']:.2f}", "no XT family covers this time", "–", "–"])
        else:
            out.append([r["modelo"], str(r["epoch"]), f"{r['min']:.2f}", f"{r['acc']:.2f}", r["contra"], f"{r['acc_contra']:.2f}", fmt_d(r)])
    return out


def main():
    rows = q.load()
    res = compute(rows)
    names, sp, tt = res["names"], res["sp"], res["tt"]
    print("TABELA A (acc % (min) por jadwal; tempo ate 89 e 90 %):")
    for r in res["tabA"]:
        print("  | " + " | ".join(r) + " |")
    print("\nTABELA B: tempo-ate-acuracia e razao (tempo do XT mais rapido / tempo do modelo):")
    for line in res["tabB"]:
        best = line["xt_mais_rapido"]
        txt = f"  {line['alvo']}%: XT mais rapido = {best} {line['xt_tempo']:.2f} ± {line['xt_sd']:.2f} min" if best else f"  {line['alvo']}%: nenhum XT"
        for n, v in line["pls"].items():
            txt += f" | {n}: " + ("nao alcanca" if v is None else f"{'<= ' if v['upper'] else ''}{v['mean']:.2f} ± {v['sd']:.2f}; razao {v['razao']:.2f} (lo {v['razao_lo']:.2f})")
        print(txt)
    print("\nTABELA C: acuracia no MESMO tempo contra a melhor familia XT:")
    for r in res["tabC"]:
        if r["contra"] is None:
            print(f"  {r['modelo']} E{r['epoch']}: {r['acc']:.2f} em {r['min']:.2f} min; nenhuma familia XT cobre esse tempo")
        else:
            print(f"  {r['modelo']} E{r['epoch']}: {r['acc']:.2f} em {r['min']:.2f} min | {r['contra']} {r['acc_contra']:.2f} | {fmt_d(r)} p {r['p']:.3f}")
    print("\nPARETO (medias):")
    for t, a, n, ep in res["pareto"]:
        print(f"  {n:14s} E{ep:<3d} {a:.2f} em {t:.2f} min")
    print("Pareto so com XT:", ", ".join(f"{n} E{ep}" for t, a, n, ep in res["pareto_xt"]))
    c = res["ctrl"]
    print("\nCONTROLES XN5 (README 30.39):")
    for key in ("K1", "K2_v1", "K2_v12"):
        v = c[key]
        if v is None:
            print(f"  {key}: dados incompletos")
            continue
        print(f"  {key}: {v['veredito']} (limite inferior > 0 em {v['n_lo_positivo']} de 2)")
        for x in v["pontos"]:
            print(f"     {x['modelo']} E{x['epoch']} ({x['min']:.2f} min, {x['acc']:.2f}) contra {x['contra']} {x['acc_contra']:.2f}: {fmt_d(x)}, p {x['p']:.3f}")
    print("  K3:", "dados incompletos" if c["K3"] is None else f"razao de tempo 100 epoch alres1/ResNet-tiny = {c['K3']['razao_100']:.2f} -> {c['K3']['veredito']}")
    if c["tempo_v1_v2"]:
        print("  razao de tempo v1/v2 e diferenca de acuracia por jadwal:", "; ".join(f"E{e}: {r:.2f}x, {d:+.2f}" for e, r, d in c["tempo_v1_v2"]))
    ser = {k: v for k, v in res.items() if k not in ("fam",)}
    ser["sp"] = {n: {str(e): {kk: vv for kk, vv in p.items() if kk != "accs"} for e, p in d.items()} for n, d in res["sp"].items()}
    ser["tt"] = {n: {str(T): {kk: vv for kk, vv in x.items() if kk != "vals"} for T, x in d.items()} for n, d in res["tt"].items()}
    ser["pareto"] = [{"modelo": n, "epoch": ep, "min": t, "acc": a} for t, a, n, ep in res["pareto"]]
    ser["pareto_xt"] = [{"modelo": n, "epoch": ep, "min": t, "acc": a} for t, a, n, ep in res["pareto_xt"]]
    json.dump(ser, open(q.RES / "public" / "analysis_apt.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
    print("\ntersimpan results/public/analysis_apt.json")


if __name__ == "__main__":
    main()
