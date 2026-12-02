# -*- coding: utf-8 -*-
"""Verificacao SEM GPU dos modelos do XJ (README 30.71), antes de qualquer execucao:
(a) as variantes antigas de PLS-Net (1 a 12, 21 a 24, 31 a 42) continuam identicas bit a bit (estado inicial e saida) ao arquivo de referencia gerado ANTES da edicao de models_extra.py;
(b) as variantes novas (51 a 55) e a v1 cabem no orcamento de parametros de inferencia em TODOS os nove datasets (117.450; CIFAR-100: 129.060) e a 55 tambem em 200 classes (Tiny-ImageNet, teto 117.450);
(c) as variantes reparametrizaveis (51, 54) dao a MESMA saida antes e depois de to_deploy (tolerancia 1e-4) em modo de avaliacao com estatisticas de BN nao triviais;
(d) MACs de inferencia (CIFAR-10, 3x32x32) e razao a v1; passagem direta e reversa em CPU (modo treino) sem erro. Escreve results/public/xj_modelos.json.
Uso: python check_xj_models.py referencia_antes.json"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch

import common as C
from infer import macs
from models import build, deploy_params, to_deploy
from models_extra import PLS_VARIANTS, build_pls

CAP = {"cifar100": 129060}
CAP_DEF = 117450
DATASETS = ("cifar10", "cifar100", "fmnist", "mnist", "kmnist", "svhn", "eurosat", "gtsrb", "bloodmnist")
NOVAS = (51, 52, 53, 54, 55)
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
    saida = {"antigas_identicas": None, "modelos": {}, "equivalencia_deploy": {}, "macs": {}}
    ref = json.load(open(sys.argv[1], encoding="utf-8"))
    difer = []
    for v, d in ref.items():
        s, o = estado(int(v))
        if s != d["state"] or o != d["out"]:
            difer.append(v)
    saida["antigas_identicas"] = not difer
    print("variantes antigas identicas bit a bit:", "SIM" if not difer else f"NAO ({difer})", f"({len(ref)} variantes)")
    ok &= not difer
    print(f"{'var':>4s} " + " ".join(f"{d[:7]:>8s}" for d in DATASETS) + "  tin32(200)   maxfolga")
    for v in (1,) + NOVAS:
        linha, folga_min, ps = [], 10 ** 9, {}
        for d in DATASETS:
            p = deploy_params(build("pls", C.IN_CH[d], C.NUM_CLASSES[d], v))
            cap = CAP.get(d, CAP_DEF)
            ps[d] = p
            folga_min = min(folga_min, cap - p)
            linha.append(f"{p:8,d}" + ("" if p <= cap else "!"))
            ok &= p <= cap
        p200 = deploy_params(build("pls", 3, 200, v))
        ps["tin32"] = p200
        tin_ok = p200 <= CAP_DEF
        if v == 55:
            ok &= tin_ok            # so a 55 e exigida em 200 classes (as demais nao foram desenhadas para isso)
        m = build_pls(3, 10, v)
        m.train()
        y = m(torch.randn(4, 3, 32, 32))
        y.sum().backward()
        print(f"{v:4d} " + " ".join(linha) + f"  {p200:9,d}{'' if tin_ok else '!'}   {folga_min:,d}")
        saida["modelos"][str(v)] = {"params": ps, "folga_min": folga_min, "config": {k: (list(x) if isinstance(x, tuple) else x) for k, x in PLS_VARIANTS[v].items()}}
    # (c) equivalencia da reparametrizacao
    for v in (51, 54):
        torch.manual_seed(3)
        m = build_pls(3, 10, v)
        m.train()
        for _ in range(6):                       # estatisticas de BN nao triviais
            m(torch.randn(32, 3, 32, 32) * 1.7 + 0.3)
        m.eval()
        x = torch.randn(8, 3, 32, 32)
        with torch.no_grad():
            y0 = m(x)
            d = to_deploy(m).eval()
            y1 = d(x)
        err = float((y0 - y1).abs().max())
        saida["equivalencia_deploy"][str(v)] = err
        ok &= err < 1e-4
        print(f"equivalencia de to_deploy na variante {v}: erro maximo {err:.2e}", "OK" if err < 1e-4 else "FALHOU")
    # (d) MACs
    base = None
    for v in (1,) + NOVAS:
        mm = macs(to_deploy(build("pls", 3, 10, v)), (3, 32, 32), "cpu")
        if v == 1:
            base = mm
        saida["macs"][str(v)] = {"macs": float(mm), "razao_v1": float(mm) / float(base)}
        print(f"MACs de inferencia v{v}: {float(mm) / 1e6:.2f} M (razao a v1 {float(mm) / float(base):.2f})")
    saida["ok"] = bool(ok)
    out = ROOT / "results" / "public" / "xj_modelos.json"
    out.write_text(json.dumps(saida, indent=1, ensure_ascii=False), encoding="utf-8")
    print("TUDO OK" if ok else "FALHOU: ver acima", "->", out)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
