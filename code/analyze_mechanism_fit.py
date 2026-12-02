# -*- coding: utf-8 -*-
"""Apakah waktu langkah latih lebih cocok dengan volume aktivasi (lalu lintas memori) atau dengan jumlah MAC? (README 30.18; deskriptif, TANPA GPU)

Untuk 9 keluarga model (README 30.8) pada resolusi 32, 48, 64 dihitung dari satu maju-pass di CPU (mode latih, batch 2): (i) elemen keluaran semua operasi aten bukan-tampilan per gambar
("volume aktivasi", proksi lalu lintas memori), (ii) jumlah operasi; MAC dari berkas mekanisme. Waktu = langkah latih mode CUDA graph batch 64 pada resolusi itu (results/mechanism_<tag>.json, bagian A).
Regresi log-log OLS: log waktu ~ log MAC; ~ log volume; ~ log MAC + log volume; dilaporkan R^2 dan koefisien. 27 titik per GPU berasal dari 9 keluarga (BUKAN pengamatan independen),
jadi hanya deskriptif: tidak ada nilai p dan tidak ada klaim kausal. Keluaran: results/public/analysis_mech_fit.json
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import measure_mechanism as mm
from models import build

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
torch.set_num_threads(2)


def activation_volume(ctor, res):
    class Acc(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.elems, self.ops = 0, 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if func.overloadpacket.__name__ not in mm.VIEW_OPS:
                leaves = out if isinstance(out, (tuple, list)) else [out]
                self.elems += sum(t.numel() for t in leaves if isinstance(t, torch.Tensor))
                self.ops += 1
            return out

    m = ctor().train()
    x = torch.randn(2, 3, res, res)
    with torch.no_grad(), Acc() as a:
        m(x)
    return a.elems / 2.0, a.ops


def ols(X, y):
    X = np.column_stack([np.ones(len(y))] + X)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta
    return beta, 1 - float(r @ r) / float(((y - y.mean()) ** 2).sum())


def main():
    fams = {f[0]: f for f in mm.families()}
    vol = {}
    for label, (_, model, size, blocks) in ((k, (None,) + v[1:]) for k, v in fams.items()):
        for res in (32, 48, 64):
            vol[(label, res)] = activation_volume(lambda: build(model, 3, 10, size, blocks), res)
        print(f"volume aktivasi {label}: " + ", ".join(f"res{r}: {vol[(label, r)][0] / 1e6:.2f} jt elemen/gambar, {vol[(label, r)][1]} operasi" for r in (32, 48, 64)), flush=True)
    out = {"volume": {f"{k[0]}|{k[1]}": {"elemen_per_gambar": v[0], "operasi": v[1]} for k, v in vol.items()}}
    for tag in ("5060", "1650"):
        f = RES / f"mechanism_{tag}.json"
        if not f.exists():
            continue
        A = json.loads(f.read_text(encoding="utf-8"))["A_resolution_scaling"]
        pts = []
        for label in fams:
            for res in (32, 48, 64):
                t = (A.get(label, {}).get(f"bs64_res{res}_graph") or {}).get("ms_step")
                mac = A.get(label, {}).get(f"macs_res{res}")
                if t and mac:
                    pts.append((label, res, t, mac, vol[(label, res)][0]))
        y = np.log([p[2] for p in pts])
        lm, lv = np.log([p[3] for p in pts]), np.log([p[4] for p in pts])
        b1, r1 = ols([lm], y)
        b2, r2 = ols([lv], y)
        b3, r3 = ols([lm, lv], y)
        # validasi lepas-satu-keluarga untuk model gabungan, MAC saja, dan volume saja
        def loo(cols):
            err = []
            labs = sorted({p[0] for p in pts})
            for held in labs:
                tr = [i for i, p in enumerate(pts) if p[0] != held]
                te = [i for i, p in enumerate(pts) if p[0] == held]
                Xtr = np.column_stack([np.ones(len(tr))] + [c[tr] for c in cols])
                beta, *_ = np.linalg.lstsq(Xtr, y[tr], rcond=None)
                Xte = np.column_stack([np.ones(len(te))] + [c[te] for c in cols])
                err += list(np.abs(Xte @ beta - y[te]))
            return float(np.exp(np.mean(err)))        # galat kali rata-rata (geometrik) pada skala waktu
        res_t = {"n_titik": len(pts), "R2_MAC": r1, "R2_volume": r2, "R2_MAC_dan_volume": r3, "koef_MAC_saja": float(b1[1]), "koef_volume_saja": float(b2[1]),
                 "koef_gabungan_MAC": float(b3[1]), "koef_gabungan_volume": float(b3[2]),
                 "galat_kali_lepas_satu_keluarga": {"MAC": loo([lm]), "volume": loo([lv]), "MAC_dan_volume": loo([lm, lv])}}
        out[tag] = res_t
        print(f"\n{tag}: {len(pts)} titik (9 keluarga x resolusi). R^2: MAC {r1:.3f} | volume aktivasi {r2:.3f} | gabungan {r3:.3f}; koefisien gabungan MAC {b3[1]:.2f}, volume {b3[2]:.2f}; "
              f"galat kali lepas-satu-keluarga: MAC {res_t['galat_kali_lepas_satu_keluarga']['MAC']:.2f}x, volume {res_t['galat_kali_lepas_satu_keluarga']['volume']:.2f}x, gabungan {res_t['galat_kali_lepas_satu_keluarga']['MAC_dan_volume']:.2f}x")
    (RES / "public" / "analysis_mech_fit.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("tersimpan results/public/analysis_mech_fit.json")


if __name__ == "__main__":
    main()
