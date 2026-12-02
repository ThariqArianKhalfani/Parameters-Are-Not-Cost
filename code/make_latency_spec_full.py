# -*- coding: utf-8 -*-
"""Lista COMPLETA de modelos para uma unica sessao de latencia (README 30.131), maquina ociosa: todos os (modelo, tamanho, blocos) que tem acuracia CIFAR-10 200 epocas (R0 ou receita) em cada maquina, mais v1/v2028/v2002 etc.
Pesos aleatorios (a latencia nao depende dos pesos). Uso (no laptop, so CPU): python make_latency_spec_full.py   -> latency_spec_full_5060.json e latency_spec_full_1650.json (este e enviado ao PC).
Medicao: python measure_latency_all.py --tag full5060 --spec latency_spec_full_5060.json --out results/latency_full_5060.json  (e HARNESS_GPU=1650 no PC com o spec 1650)."""
from __future__ import annotations

import json
import sys

from figdata_full import points
from models import build, deploy_params

for maq in ("5060", "1650"):
    P, _ = points(maq)
    vistos, out = set(), []
    for p in P:
        blocks = tuple(p["blocks"]) if p.get("blocks") else None
        key = (p["fam"], p["variant"], blocks)
        if key in vistos:
            continue
        vistos.add(key)
        try:
            m = build(p["fam"], 3, 10, p["variant"], blocks)
            par = int(deploy_params(m))
        except Exception as e:  # noqa: BLE001
            print("  pulado", key, repr(e)[:80])
            continue
        tag = f"full_{p['fam']}_{p['variant']}_{'x'.join(map(str, blocks)) if blocks else 'n'}"
        out.append({"dataset": "cifar10", "in_ch": 3, "nc": 10, "px": 32, "tag": tag, "model": p["fam"], "size": p["variant"], "blocks": list(blocks) if blocks else None, "params": par, "cap": 10**9, "dentro_do_teto": True})
    f = f"latency_spec_full_{maq}.json"
    json.dump(out, open(f, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(maq, len(out), "entradas ->", f)
