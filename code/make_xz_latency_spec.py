# -*- coding: utf-8 -*-
"""Lista de modelos para medir a latencia de inferencia dos candidatos do XZ e dos pesos de comparacao (README 30.95), CIFAR-10 (3 canais, 10 classes, 32x32), bobos aleatorios (a latencia nao depende dos pesos).
Roda na maquina com torch (PC GTX 1650): python make_xz_latency_spec.py latency_spec_xz.json ; depois: python measure_latency_all.py --tag xz1650 --spec latency_spec_xz.json --out latency_xz_1650.json (maquina SEM outro processo pesado)."""
from __future__ import annotations

import json
import sys

import run_experiments as RE
from models import build, deploy_params

PLS_IDS = (1, 55, 65, 1015, 1114) + RE.XZ_V117 + RE.XZ_V5K


def entries():
    out = []

    def add(tag, model, size, blocks):
        m = build(model, 3, 10, size, tuple(blocks) if blocks else None)
        out.append({"dataset": "cifar10", "in_ch": 3, "nc": 10, "px": 32, "tag": tag, "model": model, "size": size, "blocks": list(blocks) if blocks else None, "params": int(deploy_params(m)), "cap": 117450, "dentro_do_teto": True})

    for v in PLS_IDS:
        add(f"pls{v}", "pls", v, None)
    for tag, model, blocks in RE.XT_FAMS:                    # os sete do benchmark de 117 mil (tamanho como em XT)
        add(f"{tag}_c117450", model, RE.xt_size(model, blocks), blocks)
    add("ecn_b5_32_78", "ecn", 32, (5, 7, 8))
    for fam in ("resnettiny", "repnet"):                      # densas das classes de 5, 10 e 15 mil (tamanho padrao e vizinho maior do slot de 10 mil)
        model, blocks, _ = RE.Q_FAM[fam]
        for slot in ("S5", "S10", "S15"):
            add(f"{fam}_{slot}", model, RE.q_size(fam, slot), blocks)
        add(f"{fam}_S10up", model, RE.q_size(fam, "S10") + 1, blocks)
    return out


if __name__ == "__main__":
    e = entries()
    json.dump(e, open(sys.argv[1], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(len(e), "entradas ->", sys.argv[1])
