# -*- coding: utf-8 -*-
"""Analisis keluar dini ThriftyRes dari checkpoint (README 16).

Aturan (dikunci di README 16.3 sebelum dijalankan):
  * Kebijakan: keluar pada titik keluar pertama yang keyakinannya (probabilitas softmax maksimum) >= tau; titik terakhir selalu menerima.
  * tau dipilih HANYA di validasi: tau terkecil-biaya (MAC rata-rata terendah) yang akurasi validasinya >= akurasi validasi keluaran akhir - MARGIN (0,2 poin).
  * Set uji dibaca sekali, hanya dengan tau terpilih, bila --test diberikan.
  * MAC per iterasi dihitung analitik (9 * F^2 * R^2, R = resolusi masukan iterasi); jumlahnya dicek terhadap penghitung FLOP.
Penggunaan: python exit_eval.py --ckpt results/ckpt/<berkas>.pt [--test]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from common import RESULTS, load_dataset, normalize
from infer import load_ckpt, macs

MARGIN = 0.2   # poin akurasi validasi yang boleh hilang terhadap keluaran akhir


def macs_per_iter(model) -> list:
    """MAC konvolusi tiap iterasi: 9 F^2 R^2; R dibagi 2 setelah tiap iterasi yang melakukan max-pool. Lapisan FC (F*kelas) diabaikan (sangat kecil)."""
    f, res, out = model.F, 32, []
    for t in range(model.T):
        out.append(9 * f * f * res * res)
        if t in model.pool_at:
            res //= 2
    return out


@torch.no_grad()
def probs_all(model, x_u8, mean, std, dev, bs: int = 1000) -> torch.Tensor:
    """Probabilitas softmax tiap keluaran: bentuk [E, N, kelas], E = jumlah titik keluar dini + 1."""
    model.eval()
    chunks = []
    for i in range(0, len(x_u8), bs):
        x = normalize(x_u8[i:i + bs].to(dev), mean.to(dev), std.to(dev)).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outs = model.forward_all(x)
        chunks.append(torch.stack([o.float().softmax(1) for o in outs]))
    return torch.cat(chunks, 1)


def policy(probs: torch.Tensor, y: torch.Tensor, tau: float, iters_at: list, cum_mac: list):
    """Terapkan kebijakan keluar pada tau. Kembalikan (akurasi %, iterasi rata-rata, MAC rata-rata)."""
    conf, pred = probs.max(2)                       # [E, N]
    E, N = conf.shape
    accept = conf >= tau
    accept[-1] = True
    first = accept.float().argmax(0)                # indeks keluar pertama yang menerima
    chosen = pred.gather(0, first[None]).squeeze(0)
    acc = (chosen == y).float().mean().item() * 100.0
    it = torch.tensor(iters_at, device=probs.device, dtype=torch.float32)[first].mean().item()
    mc = torch.tensor(cum_mac, device=probs.device, dtype=torch.float32)[first].mean().item()
    return acc, it, mc


def analyze(ckpt: str, use_test: bool) -> dict:
    dev = torch.device("cuda")
    model, cfg, info = load_ckpt(ckpt, dev)
    model = model.to(memory_format=torch.channels_last)
    if info["name"] != "thriftyres" or not model.exits:
        raise SystemExit("checkpoint ini tidak punya titik keluar dini")
    data = load_dataset(cfg["dataset"], dev)
    mpi = macs_per_iter(model)
    total_flop = macs(model, (info["in_ch"], 32, 32), dev)
    exit_iters = list(model.exits) + [model.T - 1]
    iters_at = [e + 1 for e in exit_iters]
    cum_mac = [float(sum(mpi[:e + 1])) for e in exit_iters]
    pv = probs_all(model, data["xva"], data["mean"], data["std"], dev)
    yv = data["yva"].to(dev)
    per_exit_val = [(pv[e].argmax(1) == yv).float().mean().item() * 100.0 for e in range(pv.shape[0])]
    final_val = per_exit_val[-1]
    grid = [round(0.30 + 0.01 * i, 2) for i in range(0, 70)] + [0.995, 0.999, 1.01]
    rows = [(tau, *policy(pv, yv, tau, iters_at, cum_mac)) for tau in grid]
    ok = [r for r in rows if r[1] >= final_val - MARGIN]
    best = min(ok, key=lambda r: r[3])             # biaya terendah yang masih memenuhi kendala validasi
    res = {"ckpt": ckpt, "exits": list(model.exits), "iters_total": model.T, "F": model.F, "mac_sum_analytic": float(sum(mpi)), "mac_flop_counter": total_flop,
           "macs_per_iter_M": [round(m / 1e6, 2) for m in mpi], "val_acc_per_exit": [round(a, 2) for a in per_exit_val], "val_acc_final": round(final_val, 2),
           "tau": best[0], "val_policy": {"acc": round(best[1], 2), "iters": round(best[2], 2), "mac_M": round(best[3] / 1e6, 2)},
           "mac_full_M": round(sum(mpi) / 1e6, 2), "mac_saving_val_pct": round(100 * (1 - best[3] / sum(mpi)), 1)}
    if use_test:
        pt = probs_all(model, data["xte"], data["mean"], data["std"], dev)
        yt = data["yte"].to(dev)
        acc, it, mc = policy(pt, yt, best[0], iters_at, cum_mac)
        res["test_acc_per_exit"] = [round((pt[e].argmax(1) == yt).float().mean().item() * 100.0, 2) for e in range(pt.shape[0])]
        res["test_policy"] = {"acc": round(acc, 2), "iters": round(it, 2), "mac_M": round(mc / 1e6, 2), "mac_saving_pct": round(100 * (1 - mc / sum(mpi)), 1)}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    res = analyze(a.ckpt, a.test)
    out = RESULTS / f"exit_eval_{Path(a.ckpt).stem}.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False))
    print("ditulis ke", out)


if __name__ == "__main__":
    main()
