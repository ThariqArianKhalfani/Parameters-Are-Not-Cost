# -*- coding: utf-8 -*-
"""Perfil de custo por PROFUNDIDADE k = 1..n dos modelos 'anytime' do XA (README 30.124) e de referencia, NA MESMA SESSAO (maquina ociosa): MACs, latencia GPU eager batch 1 (fp32 NCHW) e latencia CPU 1 thread,
com pesos aleatorios (a latencia nao depende dos pesos). Referencias medidas na mesma sessao: ResNet-8, ResNet-tiny, RepNet, PLS-Net v1 e v2028 (profundidade fixa). Saida: results/depth_profile_<GPU>.json.
Uso: HARNESS_GPU=1650 python measure_depth_profile.py   (ou 5060)"""
from __future__ import annotations

import json
import os
import sys

import torch

import run_experiments as RE
from infer import latency, macs
from measure_latency_all import cpu_lat
from models import build, deploy_params, to_deploy

GPU = os.environ.get("HARNESS_GPU", "5060")
OUT = RE.RESULTS / f"depth_profile_{GPU}.json"
dev = torch.device("cuda")
x_gpu = torch.randn(1, 3, 32, 32, device=dev)
x_cpu = torch.randn(1, 3, 32, 32)


def medir(nome, model_name, size, blocks, depth_attr=None, ks=(None,)):
    out = {}
    base = build(model_name, 3, 10, size, tuple(blocks) if blocks else None).eval()
    for k in ks:
        d = to_deploy(base)
        if k is not None:
            d.shared.k_eval = k
        p = deploy_params(base)
        mc = macs(d, (3, 32, 32), device="cuda")
        dg = d.to(dev).eval()
        with torch.inference_mode():
            g = latency(dg, x_gpu, iters=300, warm=50)
        dc = d.to("cpu").eval()
        c = cpu_lat(dc, x_cpu, 1)
        out["fixo" if k is None else str(k)] = {"params": p, "macs": mc, "gpu_eager_ms": g["median_ms"], "cpu1_ms": c["median_ms"]}
        print(f"  {nome:22s} k={k if k is not None else 'fixo'} params {p:,} | MACs {mc / 1e6:.1f} M | GPU {g['median_ms']:.3f} ms | CPU {c['median_ms']:.3f} ms", flush=True)
    return out


res = {"gpu": GPU, "perfil": {}}
res["perfil"]["ResNet-8"] = medir("ResNet-8", "cifarresnet", 8, None)
res["perfil"]["ResNet-tiny"] = medir("ResNet-tiny", "resnettiny", RE.xt_size("resnettiny", (1, 1, 1)), (1, 1, 1))
res["perfil"]["RepNet"] = medir("RepNet", "repnet", RE.xt_size("repnet", None), None)
res["perfil"]["PLS-Net v1"] = medir("PLS-Net v1", "pls", 1, None)
res["perfil"]["PLS-Net v2028"] = medir("PLS-Net v2028", "pls", 2028, None)
res["perfil"]["v2501 (anytime, 6)"] = medir("v2501 anytime", "pls", 2501, None, ks=tuple(range(1, 7)))
res["perfil"]["v2502 (fixo, 6)"] = medir("v2502 fixo 6", "pls", 2502, None)
res["perfil"]["v2503 (Lite anytime, 6)"] = medir("v2503 Lite anytime", "pls", 2503, None, ks=tuple(range(1, 7)))
OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
print("tersimpan", OUT)
