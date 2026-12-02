# -*- coding: utf-8 -*-
"""Uji asap GPU sebelum benchmark XW (README 30.46): 3 epoch (jadwal penuh 3 epoch, resep R0 + CUDA graph persis seperti XW) untuk model-model XW pada dataset baru. Memeriksa: loss hingga, akurasi validasi
jauh di atas peluang, bentuk prediksi dan akurasi seimbang dari prediksi tersimpan, dan waktu per epoch. TIDAK menulis berkas runs_*.jsonl; berkas prediksi uji dihapus sesudah itu.
Jalankan HANYA bila GPU kosong (tidak ada run_experiments.py). Pemakaian: python smoke_xw.py"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import torch

import common as C
import run_experiments as RE
import train as T


def bal_acc(preds, y, k):
    rec = [float((preds[y == c] == c).mean()) for c in range(k) if (y == c).any()]
    return 100.0 * float(np.mean(rec))


def one(ds, tag, model, size, blocks, ep=3):
    cfg = RE.xw_cfg("XWSMOKE", ds, tag, model, size, blocks, 0, ep)
    cfg.save_ckpt = False
    cfg.eval_every = 1
    t0 = time.time()
    rec = T.train_one(cfg)
    k = C.NUM_CLASSES[ds]
    preds = np.load(C.RESULTS / "preds" / (cfg.run_id.replace("|", "_").replace("/", "x") + ".npy"))
    y = C.test_labels(ds)
    assert preds.shape == y.shape, (preds.shape, y.shape)
    ba = bal_acc(preds, y, k)
    chance = 100.0 / k
    ok = bool(np.isfinite(rec["val_acc"]) and rec["val_acc"] > 2.0 * chance)
    print(f"{ds:10s} {tag:11s} {rec['params_deploy']:>8,d} par | aug {cfg.aug:8s} | val {rec['val_acc']:6.2f} teste {rec['test_acc']:6.2f} bal {ba:6.2f} (acaso {chance:4.1f}) | {rec['epoch_time_median_s']:5.2f} s/epoca | total {time.time() - t0:4.0f} s | {'OK' if ok else 'ATENCAO'}", flush=True)
    (C.RESULTS / "preds" / (cfg.run_id.replace("|", "_").replace("/", "x") + ".npy")).unlink()
    return {"ds": ds, "tag": tag, "ok": ok, "val": rec["val_acc"], "test": rec["test_acc"], "bal": ba, "s_epoch": rec["epoch_time_median_s"]}


def main():
    out = []
    core = {t: (m, s, b) for t, m, s, b in RE.XW_CORE}
    # 1) todos os modelos do XW1 e o ECN no MNIST (1 canal, 28x28, sem flip, 10 classes)
    for tag, (m, s, b) in core.items():
        out.append(one("mnist", tag, m, s if s is not None else RE.xw_fit(m, b, "mnist"), b))
    out.append(one("mnist", "ecn", "ecn", 32, (5, 7, 8), ep=1))
    # 2) ResNet-tiny e PLS-Net v1 nos demais datasets (formatos, numero de classes e aumento diferentes)
    for ds in RE.XW_DATASETS:
        if ds == "mnist":
            continue
        for tag in ("resnettiny", "pls1"):
            m, s, b = core[tag]
            out.append(one(ds, tag, m, s if s is not None else RE.xw_fit(m, b, ds), b))
    # 3) os tres depthwise em GTSRB (43 classes) e em Fashion-MNIST (1 canal), 1 epoca cada
    for ds in ("gtsrb", "fmnist"):
        for tag, m, s, b in RE.XW_DWISE:
            out.append(one(ds, tag, m, s if s is not None else RE.xw_fit(m, b, ds), b, ep=1))
    bad = [o for o in out if not o["ok"]]
    (C.RESULTS / "public" / "xw_smoke_gpu.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\nsmoke GPU:", "TUDO OK" if not bad else f"ATENCAO em {len(bad)}: {[(o['ds'], o['tag']) for o in bad]}", flush=True)
    sys.exit(0 if not bad else 2)


if __name__ == "__main__":
    main()
