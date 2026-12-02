# -*- coding: utf-8 -*-
"""Lista de modelos para medir a latencia de inferencia do programa XM (README 30.105): v1, v2002, os 40 desenhos 'Lite' (2301-2340), os sete modelos de XT e o ECN, CIFAR-10 (3 canais, 10 classes, 32x32), pesos
aleatorios (a latencia nao depende dos pesos). Medicao NA MESMA SESSAO para todos (mesmo estado da maquina): python make_xm_latency_spec.py latency_spec_xm_5060.json ;
depois: python measure_latency_all.py --tag xm5060 --spec latency_spec_xm_5060.json --out results/latency_xm_5060.json (maquina SEM outro run_experiments.py)."""
from __future__ import annotations

import json
import sys

import run_experiments as RE
from models import build, deploy_params


def entries():
    out = []

    def add(tag, model, size, blocks):
        m = build(model, 3, 10, size, tuple(blocks) if blocks else None)
        out.append({"dataset": "cifar10", "in_ch": 3, "nc": 10, "px": 32, "tag": tag, "model": model, "size": size, "blocks": list(blocks) if blocks else None, "params": int(deploy_params(m)), "cap": 117450, "dentro_do_teto": True})

    for v in (1, 2002) + RE.XM_ARQ:
        add(f"pls{v}", "pls", v, None)
    for tag, model, blocks in RE.XT_FAMS:
        add(f"{tag}_c117450", model, RE.xt_size(model, blocks), blocks)
    add("ecn_b5_32_78", "ecn", 32, (5, 7, 8))
    return out


if __name__ == "__main__":
    e = entries()
    json.dump(e, open(sys.argv[1], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(len(e), "entradas ->", sys.argv[1])
