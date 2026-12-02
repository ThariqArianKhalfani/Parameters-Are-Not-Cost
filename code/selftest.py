# -*- coding: utf-8 -*-
"""Uji kebenaran kode (BUKAN hasil penelitian): anggaran parameter, kesetaraan fusi/re-parameterization, bentuk augmentasi, EMA.

    python code/selftest.py
"""
from __future__ import annotations

import sys

import torch
import torch.nn as nn

from common import cutmix, cutout, mixup, random_crop_flip
from models import make_model, to_deploy
from train import EMA


def randomize_bn(m: nn.Module):
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            nn.init.uniform_(mod.weight, 0.5, 1.5)
            nn.init.uniform_(mod.bias, -0.5, 0.5)
            mod.running_mean.uniform_(-0.5, 0.5)
            mod.running_var.uniform_(0.5, 1.5)


def main() -> int:
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fails = 0
    print(f"perangkat: {dev}")
    print("1) anggaran parameter (parameter INFERENSI harus <= anggaran) dan kesetaraan fusi")
    cases = [("resnettiny", 10, 40_000), ("thrifty", 10, 40_000), ("repnet", 10, 40_000), ("resnettiny", 100, 600_000), ("repnet", 100, 600_000), ("mbv3small", 100, 600_000)]
    for name, nc, budget in cases:
        m, info = make_model(name, 3, nc, budget=budget)
        ok_budget = info["params_deploy"] <= budget
        m = m.to(dev)
        randomize_bn(m)
        m.train()
        for _ in range(3):  # perbarui statistik BN agar fusi diuji pada nilai tidak trivial
            m(torch.randn(16, 3, 32, 32, device=dev))
        m.eval()
        x = torch.randn(8, 3, 32, 32, device=dev)
        with torch.no_grad():
            d = to_deploy(m)
            err = (m(x) - d(x)).abs().max().item()
        ok_eq = err < 1e-3
        fails += (not ok_budget) + (not ok_eq)
        print(f"   {name:11s} C{nc:<3d} ukuran={info['size']!s:6s} param latih {info['params_train']:>8,d} | inferensi {info['params_deploy']:>8,d} (<= {budget:,d}: {ok_budget}) | maks selisih fusi {err:.2e} ({ok_eq})")
    print("2) augmentasi")
    x = torch.randn(32, 3, 32, 32, device=dev)
    y = torch.randint(0, 10, (32,), device=dev)
    shapes_ok = all(t.shape == x.shape for t in (random_crop_flip(x), cutout(x), mixup(x, y)[0], cutmix(x, y)[0]))
    x28 = torch.randn(8, 1, 28, 28, device=dev)
    shapes_ok &= random_crop_flip(x28).shape == x28.shape
    print(f"   bentuk keluaran sama: {shapes_ok}")
    fails += not shapes_ok
    print("3) EMA")
    m, _ = make_model("resnettiny", 3, 10, budget=40_000)
    m = m.to(dev)
    e = EMA(m, 0.99)
    before = [p.clone() for p in e.ema.parameters()]
    for p in m.parameters():
        p.data.add_(0.1)
    e.update(m)
    moved = any((a - b).abs().max() > 0 for a, b in zip(before, e.ema.parameters()))
    print(f"   bobot EMA bergerak setelah update: {moved}")
    fails += not moved
    print(f"\nJUMLAH PEMERIKSAAN GAGAL: {fails}")
    return fails


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
