# -*- coding: utf-8 -*-
"""Daftar model untuk pengukuran latensi inferensi per dataset (README 30.72), CPU saja (tidak memakai GPU).
Untuk tiap dataset (sepuluh) dan tiap model benchmark (ResNet-tiny, RepNet, ResNet-8, MobileNetV3-small, PLS-Net v1 dan v12, ECN b5 32/7/8 [Tiny-ImageNet: 29 kanal],
MobileNetV2, ShuffleNetV2, GhostNet [tidak di Tiny-ImageNet], lalu varian PLS-Net baru 51 sampai 55): ukuran = ukuran PERSIS yang dipakai di pelatihan (XW1, XW1E, XW3, XD, XD2; saluran masukan dan jumlah kelas
dataset itu) dan resolusi masukan dataset itu (28x28 atau 32x32). Latensi tidak bergantung pada bobot, jadi bobot acak sudah cukup (seperti measure_pls_gpu.py).
Keluaran: results/public/latency_spec.json (daftar yang dibaca measure_latency_all.py; tanpa dependensi ke run_experiments).  Pemakaian: python make_latency_spec.py"""
from __future__ import annotations

import json

import torch

import common as C
import run_experiments as RE
from models import build, deploy_params

torch.set_num_threads(2)
DATASETS = ("cifar10", "cifar100", "tin32", "fmnist", "mnist", "kmnist", "svhn", "eurosat", "gtsrb", "bloodmnist")
NEW_PLS = (51, 52, 53, 54, 55)


def entries():
    out = []
    for ds in DATASETS:
        ch, nc, px = C.IN_CH[ds], C.NUM_CLASSES[ds], C.SIZE[ds]
        cap = RE.xw_cap(ds) if ds != "tin32" else RE.Q1_CAP
        lst = []
        if ds == "tin32":      # tamanho como em XD (tin_size) dan XD2 (varian 55); PLS-Net v1 melewati anggaran (125.512 par.) dan ditandai sebagai referensi
            for tag, model, blocks in RE.TIN_FAMS:
                lst.append((tag, model, RE.tin_size(model, blocks), blocks, True))
            lst.append(("pls55", "pls", 55, None, True))
            lst.append(("pls1_acima_do_teto", "pls", 1, None, False))
        else:
            for tag, model, size, blocks in RE.XW_CORE:
                lst.append((tag, model, size if size is not None else RE.xw_fit(model, blocks, ds), blocks, True))
            lst.append(("ecn_b5_32_78", "ecn", 32, (5, 7, 8), True))
            if ds != "cifar10" or True:
                for tag, model, size, blocks in RE.XW_DWISE:
                    lst.append((tag, model, size if size is not None else RE.xw_fit(model, blocks, ds), blocks, True))
            for v in NEW_PLS:
                lst.append((f"pls{v}", "pls", v, None, True))
        for tag, model, size, blocks, dentro in lst:
            m = build(model, ch, nc, size, blocks)
            p = deploy_params(m)
            out.append({"dataset": ds, "in_ch": ch, "nc": nc, "px": px, "tag": tag, "model": model, "size": size, "blocks": list(blocks) if blocks else None, "params": int(p), "cap": int(cap), "dentro_do_teto": bool(p <= cap)})
    return out


def main():
    e = entries()
    f = C.RESULTS / "public" / "latency_spec.json"
    f.write_text(json.dumps(e, indent=1, ensure_ascii=False), encoding="utf-8")
    print(len(e), "entradas ->", f)
    for ds in DATASETS:
        print(ds, [(x["tag"], x["params"]) for x in e if x["dataset"] == ds][:14])


if __name__ == "__main__":
    main()
