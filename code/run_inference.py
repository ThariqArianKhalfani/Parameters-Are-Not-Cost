# -*- coding: utf-8 -*-
"""Tahap S5: inferensi dan latensi untuk semua checkpoint di results/ckpt (README bagian 7).
Untuk tiap model: (1) akurasi uji model latih vs model inferensi (fusi + re-parameterization) dan kesesuaian prediksi; (2) MAC, parameter;
(3) latensi batch-1 (FP32/FP16/bf16 x channels_last x CUDA graph), throughput batch 256, puncak memori. Opsi --vram-cap-gb membatasi alokator (tidak dipakai secara default).

    python run_inference.py
"""
from __future__ import annotations

import argparse
import json

import torch

from common import IN_CH, RESULTS, SIZE, evaluate, load_dataset
from infer import bench_model, cap_vram, load_ckpt, macs
from models import count_params, to_deploy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vram-cap-gb", type=float, default=0.0)
    ap.add_argument("--only", default="", help="substring nama berkas ckpt")
    a = ap.parse_args()
    dev = torch.device("cuda")
    if a.vram_cap_gb > 0:
        print(f"emulasi VRAM {a.vram_cap_gb} GB: fraksi alokator {cap_vram(a.vram_cap_gb):.3f}")
    out_path = RESULTS / "inference.json"
    res = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    cache = {}
    for f in sorted((RESULTS / "ckpt").glob("*.pt")):
        if a.only and a.only not in f.name:
            continue
        model, cfg, info = load_ckpt(f, dev)
        if cfg["stage"] == "T":
            continue
        ds = cfg["dataset"]
        if ds not in cache:
            cache[ds] = load_dataset(ds, dev)
        d = cache[ds]
        shape = (IN_CH[ds], SIZE[ds], SIZE[ds])
        dm = to_deploy(model).to(dev)
        acc_train, p1 = evaluate(model, d["xte"], d["yte"], d["mean"], d["std"], amp="none")
        acc_dep, p2 = evaluate(dm, d["xte"], d["yte"], d["mean"], d["std"], amp="none")
        r = {"run_id": cfg["run_id"], "dataset": ds, "model": info["name"], "tag": cfg["tag"], "stage": cfg["stage"], "params_train": count_params(model), "params_deploy": count_params(dm),
             "macs": macs(dm, shape, dev), "test_acc_train_fp32": acc_train, "test_acc_deploy_fp32": acc_dep, "prediksi_sama_persen": float((p1 == p2).mean() * 100),
             "gpu": torch.cuda.get_device_name(0), "vram_cap_gb": a.vram_cap_gb, "torch": torch.__version__, "bench": bench_model(dm, shape, dev)}
        res[f.stem] = r
        b = r["bench"]
        print(f"{f.stem[:60]:60s} param {r['params_deploy']:>8,d} MAC {r['macs'] / 1e6:6.1f}M | uji latih {acc_train:.2f} vs inferensi {acc_dep:.2f} (prediksi sama {r['prediksi_sama_persen']:.2f}%) | "
              f"b1 fp32 eager {b['fp32|NCHW|eager'].get('median_ms', float('nan')):.2f} ms, fp16 CL graph {b['fp16|CL|graph'].get('median_ms', float('nan')):.2f} ms", flush=True)
        out_path.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
