# -*- coding: utf-8 -*-
"""Analise XX onda B (README 30.134; regras e previsoes N10 a N14 gravadas ANTES dos dados; escrita depois do fim de XX3/XX4, sem alterar nenhuma regra): quatro datasets de imagens naturais 32x32 (Oxford-IIIT Pets, STL-10, Imagenette, Tiny-ImageNet),
50 epocas, R0, RTX 5060. XX3 = 11 modelos x seeds 0 a 2; XX4 = ECN (seeds 0 a 2 nos tres pequenos; seed 0 no Tiny-ImageNet). Classe de cada diferenca: Welch 95 % ('unggul' limite inferior > 0, 'kalah' limite superior < 0, senao 'seri'); n = 1 so indicativo.
Previsoes: (N10) Pets melhor acuracia <= 60 %; (N11) STL-10 <= 80 %; (N12) Imagenette <= 90 %; (N13) Tiny-ImageNet <= 55 %; (N14) v2028 'unggul' sobre ResNet-8 em >= 2 dos 4; (N6a-B) v2028 'unggul' sobre ECN em >= 1 (so n >= 2).
Saida: results/public/analysis_xxb.json. Uso: python analyze_xxb.py"""
from __future__ import annotations

import json
import statistics as st

import analyze_q1 as q
import common as C

PUB = C.RESULTS / "public"
DS = ("pets", "stl10", "imagenette", "tin32")
NM = {"pets": "Oxford-IIIT Pets", "stl10": "STL-10", "imagenette": "Imagenette", "tin32": "Tiny-ImageNet"}
MOD = {"pls1": "PLS-Net v1", "pls2002": "PLS-Net v2002", "pls2006": "PLS-Net v2006", "pls2028": "PLS-Net v2028", "resnettiny": "ResNet-tiny", "repnet": "RepNet", "resnet8": "ResNet-8",
       "mbv3small": "MobileNetV3-small", "mbv2": "MobileNetV2", "shufflenetv2": "ShuffleNetV2", "ghostnet": "GhostNet", "ecn": "ECN"}
rows = [r for r in q.load() if "5060" in r.get("gpu", "") and r["stage"] in ("XX3", "XX4")]
print(f"run de XX3 e XX4 encontrados: {len(rows)} de 142")
cel = {}
for r in rows:
    cel.setdefault((r["dataset"], MOD[r["tag"].rsplit("_E", 1)[0]]), {})[r["seed"]] = r


def accs(d, m):
    return [r["test_acc"] for _, r in sorted(cel[(d, m)].items())] if (d, m) in cel else []


def mins(d, m):
    return st.mean(r["train_time_s"] for r in cel[(d, m)].values()) / 60 if (d, m) in cel else None


def cls(a, b):
    if len(a) < 2 or len(b) < 2:
        return None
    d, lo, hi = q.welch(a, b)[:3]
    return {"d": d, "lo": lo, "hi": hi, "classe": "unggul" if lo > 0 else ("kalah" if hi < 0 else "seri")}


out = {"acc": {}, "pares": {}, "disp": {}, "tempo": {}}
print("\n1) ACURACIA DE TESTE % (media ± DP; n) e tempo de latih (min)")
print(f"{'modelo':18s} " + " ".join(f"{NM[d]:>20s}" for d in DS))
for m in MOD.values():
    cs = []
    for d in DS:
        a = accs(d, m)
        out["acc"].setdefault(m, {})[d] = {"media": st.mean(a), "sd": st.stdev(a) if len(a) > 1 else 0.0, "n": len(a), "min": mins(d, m)} if a else None
        cs.append(f"{st.mean(a):6.2f}±{(st.stdev(a) if len(a) > 1 else 0):4.2f}({len(a)}) {mins(d, m):5.1f}m" if a else "-")
    print(f"{m:18s} " + " ".join(f"{c:>20s}" for c in cs))
print("\n2) NAO SATURACAO e dispersao")
for d in DS:
    ms = [m for m in MOD.values() if accs(d, m)]
    med = {m: st.mean(accs(d, m)) for m in ms}
    b, w = max(med.values()), min(med.values())
    out["disp"][d] = {"melhor": b, "pior": w, "dispersao": b - w, "melhor_modelo": max(med, key=med.get)}
    print(f"  {NM[d]:18s} melhor {b:6.2f} ({max(med, key=med.get)}) | pior {w:6.2f} | dispersao {b - w:5.2f}")
print("\n3) PLS-Net CONTRA RIVAIS (selang Welch 95 %): * unggul, # kalah, . seri, ? n = 1")
RIV = ("ResNet-8", "RepNet", "ResNet-tiny", "MobileNetV2", "ShuffleNetV2", "GhostNet", "MobileNetV3-small", "ECN")
cnt = {}
for v in ("PLS-Net v2002", "PLS-Net v2028"):
    for riv in RIV:
        det, c = [], [0, 0, 0]
        for d in DS:
            r = cls(accs(d, v), accs(d, riv))
            out["pares"].setdefault(f"{v}|{riv}", {})[d] = r
            if r is None:
                a, b = accs(d, v), accs(d, riv)
                det.append(f"{st.mean(a) - st.mean(b):+5.2f}?")
                continue
            k = {"unggul": 0, "kalah": 1, "seri": 2}[r["classe"]]
            c[k] += 1
            det.append(f"{r['d']:+5.2f}{'*#.'[k]}")
        cnt[(v, riv)] = c
        print(f"  {v:14s} - {riv:18s} " + " ".join(f"{x:>7s}" for x in det) + f"   unggul {c[0]} | kalah {c[1]} | seri {c[2]}")
print("   (colunas: " + ", ".join(NM[d] for d in DS) + ")")
itens = [("(N10) Pets: melhor acuracia <= 60 %", out["disp"]["pets"]["melhor"] <= 60, f"{out['disp']['pets']['melhor']:.2f}"),
         ("(N11) STL-10: melhor acuracia <= 80 %", out["disp"]["stl10"]["melhor"] <= 80, f"{out['disp']['stl10']['melhor']:.2f}"),
         ("(N12) Imagenette: melhor acuracia <= 90 %", out["disp"]["imagenette"]["melhor"] <= 90, f"{out['disp']['imagenette']['melhor']:.2f}"),
         ("(N13) Tiny-ImageNet: melhor acuracia <= 55 %", out["disp"]["tin32"]["melhor"] <= 55, f"{out['disp']['tin32']['melhor']:.2f}"),
         ("(N14) v2028 'unggul' sobre ResNet-8 em >= 2 dos 4", cnt[("PLS-Net v2028", "ResNet-8")][0] >= 2, str(cnt[("PLS-Net v2028", "ResNet-8")])),
         ("(N6a-B) v2028 'unggul' sobre ECN em >= 1 (so onde n >= 2)", cnt[("PLS-Net v2028", "ECN")][0] >= 1, str(cnt[("PLS-Net v2028", "ECN")]))]
print("\nPLACAR DAS PREVISOES (30.134, onda B; analise oficial):")
for i, o, v in itens:
    print(f"  {'OK    ' if o else 'FALHOU'} {i}: {v}")
out["itens"] = [{"item": i, "ok": bool(o), "valor": v} for i, o, v in itens]
out["contagens"] = {f"{k[0]}|{k[1]}": v for k, v in cnt.items()}
(PUB / "analysis_xxb.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
print("\ntersimpan results/public/analysis_xxb.json")
