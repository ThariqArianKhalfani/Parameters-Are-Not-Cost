# -*- coding: utf-8 -*-
"""Volume de ativacao (Eq. 2) e MACs das variantes PLS-Net do benchmark de 20 datasets, para a nova tabela da Secao 3.3 (manuscrito v1.3; README 30.156). Usa a MESMA funcao de analyze_mechanism_fit.py
(um passe na CPU, modo treino, lote 2, elementos escritos por operadores que nao sao view, por imagem). Nenhum treino. Controle: o v1 deve reproduzir o valor ja gravado em results/public/analysis_pls_volume.json.
Saida: results/public/pls_variantes_v13.json. Uso (em code/): PYTHONPATH=<tinynn site-packages> python make_pls_volume_v13.py"""
from __future__ import annotations

import json
from pathlib import Path

import analyze_mechanism_fit as A
from models import build, deploy_params
from models_extra import PLS_VARIANTS

PUB = Path(__file__).resolve().parent.parent / "results" / "public"
ref = json.loads((PUB / "analysis_pls_volume.json").read_text(encoding="utf-8"))["PLS-Net v1|32"]
out = {}
for v in (1, 2002, 2006, 2028):
    vol, _ = A.activation_volume(lambda v=v: build("pls", 3, 10, v, None), 32)
    cfg = PLS_VARIANTS[v]
    out[str(v)] = {"cfg": {k: (list(x) if isinstance(x, tuple) else x) for k, x in cfg.items()}, "volume": vol, "params_c10": deploy_params(build("pls", 3, 10, v, None)), "params_c200": deploy_params(build("pls", 3, 200, v, None))}
assert abs(out["1"]["volume"] - ref) < 1e-6, (out["1"]["volume"], ref)
(PUB / "pls_variantes_v13.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
for k, x in out.items():
    print(k, x["cfg"], f"volume {x['volume']/1e6:.3f} M | param C10 {x['params_c10']:,} | param 200 kelas {x['params_c200']:,}")
print("controle v1 = valor gravado:", out["1"]["volume"], ref)
