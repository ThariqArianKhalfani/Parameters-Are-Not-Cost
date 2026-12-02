# -*- coding: utf-8 -*-
"""Verifikasi rekonstruksi model publik (README 21). CPU saja, tanpa GPU dan tanpa data.
(1) ECN: bandingkan jumlah parameter model kami dengan SEMUA 108 angka di Tabel 6 (CIFAR-10) dan Tabel 7 (CIFAR-100) makalah arXiv 1807.00456 (6 blok x 9 konfigurasi x 2 dataset).
(2) ResNet-CIFAR He et al.: bandingkan dengan Tabel 6 makalah arXiv 1512.03385 (0,27 / 0,46 / 0,66 / 0,85 / 1,7 juta).
(3) ThriftyRes: bandingkan dengan rumus Tabel I ThriftyNets (arXiv 2007.10106): f^2*ab + 2fT + hT (+ FC).
(4) uji bentuk keluaran (forward) pada CPU."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from models import ECN, CifarResNet, ThriftyRes, count_params  # noqa: E402

CONF = [(16, 1, 2), (16, 3, 4), (16, 7, 8), (32, 1, 2), (32, 3, 4), (32, 7, 8), (64, 1, 2), (64, 3, 4), (64, 7, 8)]
T6 = {  # CIFAR-10, Tabel 6, kolom parameter per blok
    1: [47482, 97258, 195082, 187114, 385738, 776074, 742858, 1536394, 3095818],
    2: [114586, 212410, 407194, 454954, 845290, 1622506, 1813066, 3372490, 6477514],
    3: [47866, 98122, 196906, 187882, 387466, 779722, 744394, 1539850, 3103114],
    4: [115546, 214330, 411034, 456874, 849130, 1630186, 1816906, 3380170, 6492874],
    5: [9066, 17090, 32946, 28362, 55418, 108762, 97674, 195818, 389034],
    6: [19514, 35370, 66986, 64106, 117450, 223754, 228554, 421770, 806666]}
T7 = {  # CIFAR-100, Tabel 7
    1: [53332, 103108, 200932, 198724, 397348, 787684, 765988, 1559524, 3118948],
    2: [120436, 218260, 413044, 466564, 856900, 1634116, 1836196, 3395620, 6500644],
    3: [53716, 103972, 202756, 199492, 399076, 791332, 767524, 1562980, 3126244],
    4: [121396, 220180, 416884, 468484, 860740, 1641796, 1840036, 3403300, 6516004],
    5: [14916, 22940, 38796, 39972, 67028, 120372, 120804, 218948, 412164],
    6: [25364, 41220, 72836, 75716, 129060, 235364, 251684, 444900, 829796]}

bad = 0
n = 0
for ds, nc, tab in (("CIFAR-10", 10, T6), ("CIFAR-100", 100, T7)):
    for kind, vals in tab.items():
        for (ch, a, b), want in zip(CONF, vals):
            got = count_params(ECN(3, nc, ch, kind, a, b))
            n += 1
            if got != want:
                bad += 1
                print(f"BEDA  {ds} blok {kind} {ch} {a}/{b}: kami {got:,} makalah {want:,} (selisih {got - want:+,})")
print(f"ECN: {n - bad}/{n} cocok PERSIS dengan Tabel 6 dan 7")

print("ResNet-CIFAR (CIFAR-10), parameter kami lawan Tabel 6 He et al.:")
for d, want in ((20, 0.27), (32, 0.46), (44, 0.66), (56, 0.85), (110, 1.7)):
    p = count_params(CifarResNet(3, 10, d))
    print(f"  ResNet-{d}: {p:,} (makalah {want} juta) {'OK' if abs(p / 1e6 - want) < 0.015 else 'BEDA'}")

print("ThriftyRes lawan rumus Tabel I ThriftyNets (f^2*9 + 2fT + hT + FC):")
for f, t in ((64, 15), (62, 30), (61, 45)):
    formula = f * f * 9 + 2 * f * t + 5 * t + (f * 10 + 10)
    got = count_params(ThriftyRes(3, 10, f, t, 5))
    print(f"  F={f} T={t}: kami {got:,}; rumus {formula:,}; selisih {got - formula:+d} (alfa kami T*(h+1)={t * 6} lawan hT={5 * t} pada rumus)")

torch.manual_seed(0)
x = torch.randn(2, 3, 32, 32)
for name, m in (("ECN B6 16/3/4", ECN(3, 10, 16, 6, 3, 4)), ("ECN B4 32/1/2", ECN(3, 10, 32, 4, 1, 2)), ("ResNet-20", CifarResNet(3, 10, 20))):
    y = m.eval()(x)
    print(f"  forward {name}: keluaran {tuple(y.shape)}, finite={bool(torch.isfinite(y).all())}")
sys.exit(1 if bad else 0)
