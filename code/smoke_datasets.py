# -*- coding: utf-8 -*-
"""Uji asap dataset benchmark (README 30.45), CPU saja: muat tiap dataset lewat common.load_dataset, periksa bentuk, tipe, jumlah kelas, pembagian latih/validasi/uji dan satu lintasan maju dan mundur
ResNet-tiny, RepNet, PLS-Net v1 dan ECN (bentuk masukan 1x28x28, 3x28x28 atau 3x32x32). Tidak menyentuh GPU. Tulis results/public/dataset_smoke.json."""
from __future__ import annotations

import json
import time

import torch

import common as C
from models import build, deploy_params

torch.set_num_threads(2)
NAMES = ["cifar10", "cifar100", "tin32", "fmnist", "mnist", "kmnist", "svhn", "eurosat", "gtsrb", "bloodmnist"]
MODELS = [("ResNet-tiny", "resnettiny", 19, (1, 1, 1)), ("RepNet", "repnet", None, None), ("PLS-Net v1", "pls", 1, None), ("ECN b5 32/7/8", "ecn", 32, (5, 7, 8))]


def repnet_size():
    from measure_mechanism import fit
    return fit("repnet", None)


def main():
    out = {}
    rsz = repnet_size()
    for name in NAMES:
        t0 = time.time()
        d = C.load_dataset(name, "cpu")
        ncls, ch, sz = C.NUM_CLASSES[name], C.IN_CH[name], C.SIZE[name]
        assert d["xtr"].shape[1:] == (ch, sz, sz), (name, d["xtr"].shape)
        assert d["xte"].shape[1:] == (ch, sz, sz) and d["xva"].shape[1:] == (ch, sz, sz)
        assert d["xtr"].dtype == torch.uint8
        ys = torch.cat([d["ytr"], d["yva"], d["yte"]])
        assert int(ys.min()) >= 0 and int(ys.max()) == ncls - 1 and len(torch.unique(ys)) == ncls, (name, int(ys.max()), len(torch.unique(ys)))
        assert len(d["xva"]) == C.N_VAL[name], (name, len(d["xva"]))
        x = C.normalize(d["xtr"][:8], d["mean"], d["std"])
        rec = {"n_latih": int(len(d["xtr"])), "n_val": int(len(d["xva"])), "n_uji": int(len(d["xte"])), "bentuk": [ch, sz, sz], "kelas": ncls, "mean": [round(float(m), 4) for m in d["mean"]],
               "std": [round(float(s), 4) for s in d["std"]], "kelas_minoritas_latih": int(torch.bincount(d["ytr"], minlength=ncls).min()), "kelas_mayoritas_latih": int(torch.bincount(d["ytr"], minlength=ncls).max()), "modelos": {}}
        for lab, model, size, blocks in MODELS:
            size = rsz if model == "repnet" else size
            try:
                m = build(model, ch, ncls, size, blocks).train()
                y = m(x)
                assert tuple(y.shape) == (8, ncls), y.shape
                y.sum().backward()
                rec["modelos"][lab] = {"ok": True, "par_inferencia": int(deploy_params(build(model, ch, ncls, size, blocks)))}
            except Exception as e:  # noqa: BLE001
                rec["modelos"][lab] = {"ok": False, "erro": f"{type(e).__name__}: {str(e)[:100]}"}
        out[name] = rec
        bad = [k for k, v in rec["modelos"].items() if not v["ok"]]
        print(f"{name:10s} latih {rec['n_latih']:6d} val {rec['n_val']:5d} uji {rec['n_uji']:6d} | {ch}x{sz}x{sz} | {ncls:3d} kelas | min/max kelas latih {rec['kelas_minoritas_latih']}/{rec['kelas_mayoritas_latih']} | modelos {'OK' if not bad else 'FALHA ' + ','.join(bad)} | {time.time() - t0:.0f} s", flush=True)
    (C.RESULTS / "public").mkdir(parents=True, exist_ok=True)
    (C.RESULTS / "public" / "dataset_smoke.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("tersimpan results/public/dataset_smoke.json")


if __name__ == "__main__":
    main()
