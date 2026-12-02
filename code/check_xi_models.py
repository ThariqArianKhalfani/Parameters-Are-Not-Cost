# -*- coding: utf-8 -*-
"""Verificacao SEM GPU dos modelos do estudo XI (README 30.55), antes de qualquer execucao:
(a) as variantes antigas de PLS-Net (1 a 12, 21 a 24) continuam identicas bit a bit (estado inicial e saida) ao arquivo de referencia gerado ANTES da edicao do codigo;
(b) as variantes novas (31 a 42) e a v1 cabem no orcamento de parametros de inferencia em TODOS os nove datasets (117.450; CIFAR-100: 129.060);
(c) passagem direta e reversa em CPU (modo treino) sem erro. Escreve results/public/xi_modelos.json.
Uso: python check_xi_models.py [referencia_antes.json]"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch

import common as C
from models import build, deploy_params
from models_extra import PLS_VARIANTS, build_pls

CAP = {"cifar100": 129060}
CAP_DEF = 117450
DATASETS = ("cifar10", "cifar100", "fmnist", "mnist", "kmnist", "svhn", "eurosat", "gtsrb", "bloodmnist")
NOVAS = tuple(range(31, 43))
ROOT = Path(__file__).resolve().parent.parent


def estado(v: int):
    torch.manual_seed(0)
    m = build_pls(3, 10, v)
    h = hashlib.sha256()
    for k, t in m.state_dict().items():
        h.update(k.encode())
        h.update(t.detach().cpu().numpy().tobytes())
    m.eval()
    g = torch.Generator().manual_seed(1)
    x = torch.randn(4, 3, 32, 32, generator=g)
    with torch.no_grad():
        y = m(x)
    return h.hexdigest(), hashlib.sha256(y.numpy().tobytes()).hexdigest()


def main():
    torch.set_num_threads(1)
    ok = True
    saida = {"antigas_identicas": None, "modelos": {}}
    if len(sys.argv) > 1:
        ref = json.load(open(sys.argv[1], encoding="utf-8"))
        difer = []
        for v, d in ref.items():
            s, o = estado(int(v))
            if s != d["state"] or o != d["out"]:
                difer.append(v)
        saida["antigas_identicas"] = not difer
        print("variantes antigas identicas bit a bit:", "SIM" if not difer else f"NAO ({difer})", f"({len(ref)} variantes)")
        ok &= not difer
    print(f"{'var':>4s} " + " ".join(f"{d[:7]:>8s}" for d in DATASETS) + "   maxfolga")
    for v in (1,) + NOVAS:
        linha, folga_min, ps = [], 10 ** 9, {}
        for d in DATASETS:
            p = deploy_params(build("pls", C.IN_CH[d], C.NUM_CLASSES[d], v))
            cap = CAP.get(d, CAP_DEF)
            ps[d] = p
            folga_min = min(folga_min, cap - p)
            linha.append(f"{p:8,d}" + ("" if p <= cap else "!"))
            ok &= p <= cap
        m = build_pls(3, 10, v)
        m.train()
        y = m(torch.randn(4, 3, 32, 32))
        y.sum().backward()
        print(f"{v:4d} " + " ".join(linha) + f"   {folga_min:,d}")
        saida["modelos"][str(v)] = {"params": ps, "folga_min": folga_min, "config": {k: (list(x) if isinstance(x, tuple) else x) for k, x in PLS_VARIANTS[v].items()}}
    saida["ok"] = bool(ok)
    out = ROOT / "results" / "public" / "xi_modelos.json"
    out.write_text(json.dumps(saida, indent=1, ensure_ascii=False), encoding="utf-8")
    print("TUDO OK" if ok else "FALHOU: ver acima", "->", out)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
