# -*- coding: utf-8 -*-
"""Analisis XD2 (README 30.71; aturan dan perkiraan D1 sampai D5 dikunci ANTES dos dados): PLS-Net varian 55 (16, 48, 48; 106.280 par. em 200 kelas) no Tiny-ImageNet 32x32, R0, 200 epocas, RTX 5060, 3 seeds,
contra os cinco pares de XD (ResNet-tiny, RepNet, ResNet-8, MobileNetV3-small, ECN b5 7/8). Para cada par: diferenca de acuracia (PLS - par) e razao de tempo (par / PLS) com intervalo de Welch 95 % (log do tempo),
e a classe K1 contra o ResNet-tiny (regra de 30.46: D+, D, T ou N). Saida: results/public/analysis_xd2.json. Uso: python analyze_xd2.py"""
from __future__ import annotations

import json
import math
import statistics as st

import analyze_q1 as q
import analyze_xw as xw
import common as C

NOMES = {"resnettiny": "ResNet-tiny", "repnet": "RepNet", "resnet8": "ResNet-8", "mbv3small": "MobileNetV3-small", "ecn_b5_78": "ECN b5 7/8"}


def runs(rows, stage, tag):
    return [r for r in rows if r["stage"] == stage and r["tag"] == tag and r["dataset"] == "tin32" and r["epochs"] == 200]


def main():
    rows = q.load()
    P = runs(rows, "XD2", "pls55")
    if len(P) < 3:
        print("XD2 incompleto:", len(P), "de 3")
        return
    pa = [r["test_acc"] for r in P]
    pm = [r["train_time_s"] / 60.0 for r in P]
    out = {"pls55": {"n": len(P), "acc": st.mean(pa), "sd": st.stdev(pa), "min": st.mean(pm), "params": P[0]["params_deploy"]}, "pares": {}}
    print(f"PLS-Net v55 (n={len(P)}; {P[0]['params_deploy']:,} par.): acc {st.mean(pa):.2f} (SD {st.stdev(pa):.2f}); {st.mean(pm):.1f} min")
    for tag, nome in NOMES.items():
        B = runs(rows, "XD", tag)
        if len(B) < 3:
            continue
        ba = [r["test_acc"] for r in B]
        bm = [r["train_time_s"] / 60.0 for r in B]
        d, lo, hi = q.welch(pa, ba)[:3]
        tw = q.welch([math.log(x) for x in bm], [math.log(x) for x in pm])      # log(par) - log(PLS)
        rt, rlo, rhi = math.exp(tw[0]), math.exp(tw[1]), math.exp(tw[2])
        rec = {"n": len(B), "acc": st.mean(ba), "min": st.mean(bm), "d": d, "lo": lo, "hi": hi, "razao_tempo_par_sobre_pls": rt, "rt_lo": rlo, "rt_hi": rhi}
        if tag == "resnettiny":
            k = xw.k1_class({"n": len(P), "accs": pa, "mins": pm}, {"n": len(B), "accs": ba, "mins": bm})
            rec["k1"] = k
        out["pares"][nome] = rec
        print(f"  vs {nome:18s} (n={len(B)}) acc {st.mean(ba):6.2f} | d {d:+6.2f} [{lo:+5.2f}, {hi:+5.2f}] | tempo par/PLS {rt:5.2f}x [{rlo:4.2f}, {rhi:4.2f}]" + (f" | K1: {rec['k1']['classe']} (razao PLS/par {rec['k1']['rho']:.2f})" if rec.get("k1") else ""))
    p = out["pares"]
    rt_rt = 1.0 / p["ResNet-tiny"]["razao_tempo_par_sobre_pls"]
    itens = [
        ("(D1) razao de tempo v55 / ResNet-tiny entre 0,55 e 0,85", 0.55 <= rt_rt <= 0.85, f"{rt_rt:.2f}"),
        ("(D2a) diferenca de acuracia v55 - ResNet-tiny entre -1,0 e +1,0", -1.0 <= p["ResNet-tiny"]["d"] <= 1.0, f"{p['ResNet-tiny']['d']:+.2f}"),
        ("(D2b) classe K1 D ou D+ contra ResNet-tiny", p["ResNet-tiny"]["k1"]["classe"] in ("D", "D+"), p["ResNet-tiny"]["k1"]["classe"]),
        ("(D2c) limite inferior da diferenca contra ResNet-tiny > 0", p["ResNet-tiny"]["lo"] > 0, f"{p['ResNet-tiny']['lo']:+.2f}"),
        ("(D3) ECN mais acurado que v55 em pelo menos 3 pontos", -p["ECN b5 7/8"]["d"] >= 3.0, f"{-p['ECN b5 7/8']['d']:+.2f}"),
        ("(D4a) v55 mais acurado que ResNet-8 em pelo menos 1,0 ponto", p["ResNet-8"]["d"] >= 1.0, f"{p['ResNet-8']['d']:+.2f}"),
        ("(D4b) ResNet-8 mais rapido de treinar que v55", p["ResNet-8"]["razao_tempo_par_sobre_pls"] < 1.0, f"par/PLS {p['ResNet-8']['razao_tempo_par_sobre_pls']:.2f}"),
        ("(D5) v55 mais acurado que MobileNetV3-small em pelo menos 3,0 pontos", p["MobileNetV3-small"]["d"] >= 3.0, f"{p['MobileNetV3-small']['d']:+.2f}"),
    ]
    out["itens"] = [{"item": a, "ok": bool(b), "valor": c} for a, b, c in itens]
    print("\nPLACAR DAS PREVISOES (30.71, D1 a D5):")
    for a, b, c in itens:
        print(f"  {'OK    ' if b else 'FALHOU'} {a}: {c}")
    (C.RESULTS / "public" / "analysis_xd2.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print("\ntersimpan results/public/analysis_xd2.json")


if __name__ == "__main__":
    main()
