# -*- coding: utf-8 -*-
"""Latensi batch-1 de GPU, throughput e pico de memoria (infer.bench_model) para PLS-Net, controles e referencias, com pesos aleatorios (a latencia nao depende dos pesos) (README 30.42).
Rodar com a GPU VAZIA (sem nenhum outro processo python, Word ou PowerPoint). Saida: results/pls_gpu_latency_5060.json (idempotente; --force remede)."""
from __future__ import annotations

import argparse
import json
import platform
import time

import torch

from common import RESULTS
from infer import bench_model, macs
from models import build, deploy_params, to_deploy

FAMS = [("ResNet-tiny", "resnettiny", 19, (1, 1, 1)), ("RepNet", "repnet", None, None), ("ECN b5 32/7/8", "ecn", 32, (5, 7, 8)),
        ("PLS-Net v1", "pls", 1, None), ("PLS-Net v2 (no repetition)", "pls", 2, None), ("PLS-Net v4", "pls", 4, None), ("PLS-Net v12", "pls", 12, None),
        ("Aligned ResNet 16/32/80", "alres", 1, None)]


def repnet_size():
    from measure_mechanism import fit
    return fit("repnet", None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out_path = RESULTS / "pls_gpu_latency_5060.json"
    if out_path.exists() and not a.force:
        print(f"{out_path.name} ja existe; pule (use --force)")
        return
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    res = {"meta": {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "host": platform.node(), "inicio": time.strftime("%Y-%m-%d %H:%M:%S")}, "familias": {}}
    for label, model, size, blocks in FAMS:
        if model == "repnet":
            size = repnet_size()
        m = build(model, 3, 10, size, blocks)
        dm = to_deploy(m.eval()).to(dev).eval()
        t0 = time.time()
        r = {"params_deploy": deploy_params(m), "macs": macs(dm, (3, 32, 32), dev), "bench": bench_model(dm, (3, 32, 32), dev)}
        res["familias"][label] = r
        b = r["bench"]
        print(f"{label:28s} par {r['params_deploy']:>8,d} MAC {r['macs'] / 1e6:6.1f}M | b1 fp32 NCHW eager {b['fp32|NCHW|eager'].get('median_ms', float('nan')):.2f} ms; fp16 CL graph {b['fp16|CL|graph'].get('median_ms', float('nan')):.2f} ms | {time.time() - t0:.0f} s", flush=True)
    res["meta"]["fim"] = time.strftime("%Y-%m-%d %H:%M:%S")
    out_path.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("salvo", out_path)


if __name__ == "__main__":
    main()
