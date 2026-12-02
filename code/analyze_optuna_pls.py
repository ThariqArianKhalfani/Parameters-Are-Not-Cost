# -*- coding: utf-8 -*-
"""Analise do Estudo B (README 30.149 e 30.150): le results/public/optuna_pls.json (busca), runs_OPT2_w0.jsonl (confirmacao, seeds 3 a 5, 200 epocas) e runs_XZ2_w0.jsonl (R0 v2028, mesmas seeds).
Pontua as previsoes P1 a P7 e grava results/public/optuna_pls_confirm.json. Nenhum numero e digitado a mao. Uso: PYTHONPATH=<tinynn site-packages> python analyze_optuna_pls.py"""
from __future__ import annotations

import json
import math
import statistics as st
from pathlib import Path

from scipy import stats as sps

R = Path(__file__).resolve().parent.parent / "results"
rd = lambda p: [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()] if p.exists() else []  # noqa: E731
S = json.loads((R / "public" / "optuna_pls.json").read_text(encoding="utf-8"))
opt2 = [r for r in rd(R / "runs_OPT2_w0.jsonl") if r["seed"] in (3, 4, 5)]
r0 = [r for r in rd(R / "runs_XZ2_w0.jsonl") if r["tag"] == "pls2028_E200" and r["dataset"] == "cifar10" and r["seed"] in (3, 4, 5)]
assert len(r0) == 3, "referencia R0 (XZ2) incompleta"
out = {"busca": {k: S[k] for k in ("base", "melhor", "ganho_val_sobre_base", "layak", "n_val_abaixo_80", "val_min", "importancia")}}
out["tempo_busca_min"] = sum(t["tempo_s"] for t in S["tentativas"]) / 60
a = [r["test_acc"] for r in r0]
out["r0"] = {"teste": a, "media": st.mean(a), "sd": st.stdev(a), "val_media": st.mean(r["val_acc"] for r in r0), "min_por_run": st.mean(r["train_time_s"] for r in r0) / 60}
if len(opt2) == 3:
    b = [r["test_acc"] for r in sorted(opt2, key=lambda r: r["seed"])]
    d = st.mean(b) - st.mean(a)
    va, vb = st.variance(a), st.variance(b)
    se = math.sqrt(va / 3 + vb / 3)
    df = (va / 3 + vb / 3) ** 2 / ((va / 3) ** 2 / 2 + (vb / 3) ** 2 / 2) if se > 0 else 4
    tq = sps.t.ppf(0.975, df)
    out["tersetel"] = {"teste": b, "media": st.mean(b), "sd": st.stdev(b), "val_media": st.mean(r["val_acc"] for r in opt2), "min_por_run": st.mean(r["train_time_s"] for r in opt2) / 60, "hp": S["melhor"]["hp"]}
    out["selisih"] = {"dif": d, "se": se, "gl_welch": df, "ic95": [d - tq * se, d + tq * se], "p_welch": float(sps.ttest_ind(b, a, equal_var=False).pvalue)}
    out["unggul"] = bool(d - tq * se > 0)
    out["tempo_total_min"] = out["tempo_busca_min"] + sum(r["train_time_s"] for r in opt2) / 60
imp = S.get("importancia") or {}
top = max(imp, key=imp.get) if imp else None
P = [("P1", "validasi terbaik ≥ R0 + 0,30 (layak)", bool(S["layak"]), f"ganho {S['ganho_val_sobre_base']:+.2f}", 40),
     ("P5", "hiperparameter terpenting (importance) = lr", top == "lr", f"teratas: {top}; " + ", ".join(f"{k} {v:.2f}" for k, v in imp.items()) if imp else "importance tidak tersedia", 65),
     ("P6", "lr terbaik di [0,2; 0,8]", 0.2 <= S["melhor"]["hp"]["lr"] <= 0.8, f"lr terbaik {S['melhor']['hp']['lr']:.3f}", 70),
     ("P7", "≥ 1 dari 30 percobaan dengan validasi < 80%", S["n_val_abaixo_80"] >= 1, f"{S['n_val_abaixo_80']} percobaan; validasi terendah {S['val_min']:.2f}", 80)]
if "selisih" in out:
    P += [("P2", "konfirmasi: batas bawah IK95% (tersetel − R0) > 0", out["unggul"], f"selisih {d:+.2f}; IK95% [{out['selisih']['ic95'][0]:+.2f}; {out['selisih']['ic95'][1]:+.2f}]", 20),
          ("P3", "uji tersetel ≥ R0 − 0,10", st.mean(b) >= st.mean(a) - 0.10, f"{st.mean(b):.2f} vs {st.mean(a):.2f}", 70),
          ("P4", "uji tersetel ≥ R0 + 0,30", st.mean(b) >= st.mean(a) + 0.30, f"{st.mean(b):.2f} vs {st.mean(a):.2f} ({d:+.2f})", 15)]
out["perkiraan"] = [{"id": i, "isi": s, "ok": bool(o), "nilai": v, "peluang": p} for i, s, o, v, p in sorted(P)]
(R / "public" / "optuna_pls_confirm.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"BUSCA: base val {S['base']['val']:.2f} | melhor {S['melhor']['tag']} val {S['melhor']['val']:.2f} (ganho {S['ganho_val_sobre_base']:+.2f}; layak={S['layak']}) | hp {S['melhor']['hp']} | tempo busca {out['tempo_busca_min']:.1f} min")
print("importance:", imp)
print(f"R0 (XZ2, seeds 3-5): teste {out['r0']['media']:.2f} ± {out['r0']['sd']:.2f} {a}; {out['r0']['min_por_run']:.2f} min/run")
if "selisih" in out:
    print(f"TERSETEL (OPT2, seeds 3-5): teste {out['tersetel']['media']:.2f} ± {out['tersetel']['sd']:.2f} {b}; {out['tersetel']['min_por_run']:.2f} min/run")
    print(f"SELISIH {d:+.2f}  IK95% Welch [{out['selisih']['ic95'][0]:+.2f}; {out['selisih']['ic95'][1]:+.2f}]  p={out['selisih']['p_welch']:.3f}  unggul={out['unggul']}  total {out['tempo_total_min']:.0f} min")
for p in out["perkiraan"]:
    print(f"  {p['id']} {'OK   ' if p['ok'] else 'GAGAL'} (peluang {p['peluang']}%): {p['isi']} -> {p['nilai']}")
print(f"skor perkiraan: {sum(p['ok'] for p in out['perkiraan'])}/{len(out['perkiraan'])}")
