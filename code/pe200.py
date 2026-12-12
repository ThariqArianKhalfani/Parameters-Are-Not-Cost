# -*- coding: utf-8 -*-
"""PE200 (README 30.181, aturan ditulis SEBELUM data): PLS-Net 200 epoch lawan ECN 50 epoch pada 20 dataset.

Aditif: tidak mengubah berkas terkunci 30.173; varian 2528 didaftarkan saat jalan. Keluaran di results/pilot/ sehingga tidak terbaca skrip analisis terkunci.
Pakai (di code/): python pe200.py            jalankan semua run yang belum ada
                  python pe200.py --list     daftar konfigurasi (tanpa GPU)
                  python pe200.py --smoke    2 run 1 epoch, tidak disimpan
"""
from __future__ import annotations

import dataclasses
import json
import sys
import time
import traceback

import torch

import models_extra
import run_experiments as RE
from common import RESULTS
from train import train_one

models_extra.PLS_VARIANTS[2528] = dict(c=(16, 40, 76), stem="s1", share=3, n1=1, kind="ir", ir_e=4)

OUT = RESULTS / "pilot"
RUNS = OUT / "runs_PE200.jsonl"
FAIL = OUT / "failures_PE200.jsonl"
INCIDENTS = OUT / "cuda_incidents_PE200.jsonl"
PLS = (("pls2528", "pls", 2528, None), ("pls2028", "pls", 2028, None))
KONTROL = (("resnettiny", "resnettiny", None, (1, 1, 1)), ("repnet", "repnet", None, None))
MIN_FREE_GB = 2.5          # jangan mulai run bila memori GPU bebas kurang (antrean terkunci berbagi GPU)


def konfigurasi():
    return [RE.rv_cfg("PE200", ds, tag, model, size, blocks, seed, 200, {})
            for group in (PLS, KONTROL) for ds in RE.RV_ALL20 for seed in (0, 1, 2) for tag, model, size, blocks in group]


def baris(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def tulis(path, rec):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main():
    cfgs = konfigurasi()
    if "--list" in sys.argv:
        print("jumlah", len(cfgs), "run_id unik", len({c.run_id for c in cfgs}))
        for c in cfgs[:4] + cfgs[120:122]:
            print(c.run_id, "| size", c.size, "aug", c.aug, "ep", c.epochs, "lr", c.lr, "wd", c.wd, "bs", c.bs, "graph", c.cuda_graph, c.amp)
        return
    if "--smoke" in sys.argv:
        for c in cfgs[:2]:
            r = train_one(dataclasses.replace(c, epochs=1, eval_every=1, run_id="smoke|" + c.run_id))
            print(c.run_id, "params", r["params_deploy"], "detik", round(r["train_time_s"], 1), "puncak MiB", r["peak_mem_train_mib"])
        return
    OUT.mkdir(parents=True, exist_ok=True)
    done = {r["run_id"] for r in baris(RUNS)}
    for i, cfg in enumerate(cfgs):
        if cfg.run_id in done:
            continue
        if sum(1 for r in baris(INCIDENTS) if r["run_id"] == cfg.run_id) >= 3:
            tulis(FAIL, {"run_id": cfg.run_id, "error": "galat CUDA 3 kali; dilewati"})
            continue
        while torch.cuda.mem_get_info()[0] < MIN_FREE_GB * 2**30:
            print(f"menunggu memori GPU (bebas {torch.cuda.mem_get_info()[0] / 2**30:.1f} GB)", flush=True)
            time.sleep(60)
        t0 = time.time()
        try:
            rec = train_one(cfg)
        except Exception:  # noqa: BLE001
            tb = traceback.format_exc()
            if any(m in tb for m in RE.CUDA_MARKERS):
                tulis(INCIDENTS, {"waktu": time.strftime("%Y-%m-%d %H:%M:%S"), "run_id": cfg.run_id, "error": tb[-900:]})
                print(f"GALAT CUDA pada {cfg.run_id}; keluar untuk dimulai ulang", flush=True)
                sys.exit(RE.CUDA_EXIT)
            tulis(FAIL, {"run_id": cfg.run_id, "error": tb[-1500:]})
            print(f"GAGAL {cfg.run_id}", flush=True)
            continue
        tulis(RUNS, rec)
        print(f"{i + 1}/{len(cfgs)} {cfg.run_id}: val {rec['val_acc']:.2f} params {rec['params_deploy']} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
