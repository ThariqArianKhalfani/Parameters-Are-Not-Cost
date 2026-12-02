# -*- coding: utf-8 -*-
"""Gera os blocos markdown (ingles) das Tabelas 43 e 44 do manuscrito v1.2 a partir de results/public/tabel_overall.json e analisis_signifikan.json (README 30.151 e 30.153). Nenhum numero e digitado a mao.
Saida: docs/_tabelas_sig_en.md (usado por code/aplicar_manuscrito_v12.py). Uso (em code/): python make_tables_sig_md.py"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PUB = ROOT / "results" / "public"
ov = json.loads((PUB / "tabel_overall.json").read_text(encoding="utf-8"))["resumo"]
sg = json.loads((PUB / "analisis_signifikan.json").read_text(encoding="utf-8"))
T = sg["tests"]
VAR = ["PLS-Net v2002", "PLS-Net v2006", "PLS-Net v2028"]
RIV = ["ResNet-tiny", "RepNet", "ResNet-8", "MobileNetV3-small", "MobileNetV2", "ShuffleNetV2", "GhostNet", "ECN b5 32/7/8"]
ECN = "ECN b5 32/7/8"
f = lambda v, d=2: f"{v:.{d}f}".replace("-", "−")  # noqa: E731


def pv(p):
    return "<0.0001" if p < 0.0001 else (f"{p:.4f}" if p < 0.01 else f"{p:.3f}")


def flag(t):
    return ("†" if t["holm"] else "*") if t["sig"] else ""


L = []
L.append("| Model | Mean accuracy (%) | Total training time (min) | Training time relative to v2002 (geometric mean) | GPU latency (ms) | CPU latency (ms) | MACs (M) | Parameters |")
L.append("|---|---|---|---|---|---|---|---|")
for m in sorted(ov, key=lambda k: -ov[k]["acc_media"]):
    r = ov[m]
    name = "ECN" if m == ECN else m
    L.append(f"| {name} | {f(r['acc_media'])} | {f(r['tempo_total_min'], 1)} | {f(r['tempo_geo_v2002'])} | {f(r['gpu_ms'])} | {f(r['cpu_ms'])} | {f(r['macs'] / 1e6, 1)} | {r['params']:,} |")
T43 = "\n".join(L)

L = []
L.append("| PLS-Net | Rival | Accuracy difference (points) | p | Training-time ratio | p | Peak-memory ratio | p |")
L.append("|---|---|---|---|---|---|---|---|")
for v in VAR:
    for r in RIV:
        a, t_, m_ = (next(t for t in T if t["var"] == v and t["rival"] == r and t["eixo"] == e) for e in ("acc", "min", "mem"))
        name = "ECN" if r == ECN else r
        L.append(f"| {v.replace('PLS-Net ', '')} | {name} | {'+' if a['efek'] > 0 else ''}{f(a['efek'])}{flag(a)} | {pv(a['p'])} | {f(t_['efek'], 3)}{flag(t_)} | {pv(t_['p'])} | {f(m_['efek'], 3)}{flag(m_)} | {pv(m_['p'])} |")
T44 = "\n".join(L)

P = sg["placar"]
tot = P["total"]
summ = {"total": tot, "por_variante": {v: P[v]["total"] for v in VAR}, "por_variante_eixo": {v: {e: P[v][e] for e in ("acc", "min", "mem")} for v in VAR}}
out = "<<T43>>\n" + T43 + "\n<<T44>>\n" + T44 + "\n<<RESUMO>>\n" + json.dumps(summ, ensure_ascii=False) + "\n"
(ROOT / "docs" / "_tabelas_sig_en.md").write_text(out, encoding="utf-8")
print(T43)
print()
print(T44)
print()
print(json.dumps(summ, ensure_ascii=False))
