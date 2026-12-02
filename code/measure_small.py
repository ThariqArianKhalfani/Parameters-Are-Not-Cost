# -*- coding: utf-8 -*-
"""Ukur INFERENSI semua arsitektur slot 5-15 rb parameter CIFAR-10 (README 22.4) dengan protokol S5/21.3 yang SAMA (infer.bench_model), pada GPU yang SAMA dan SEPI,
ditambah tiga jangkar dari 21.7 (ResNet-20, ECN blok 6 16/3/4, ResNet-tiny 37 rb) untuk memeriksa drift antar sesi. Dua putaran (maju lalu mundur).
Hasil: results/public/inference_small.json. Jalankan SENDIRIAN setelah semua pelatihan selesai."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import measure_public as MP  # noqa: E402
from common import RESULTS  # noqa: E402
from infer import bench_model, macs  # noqa: E402
from models import count_params, make_model, to_deploy  # noqa: E402
from run_experiments import Q_CAPS, Q_FAM, q_fams, q_size  # noqa: E402

ANCHORS = ("pub_resnet20_c10", "pub_ecn_b6_16_34_c10", "ours_resnettiny_c10")


def specs():
    out = []
    for slot in Q_CAPS:
        for fam in q_fams(slot):
            model, blocks, grp = Q_FAM[fam]
            out.append((f"q_{fam}_{slot}", "cifar10", model, q_size(fam, slot), blocks, None, f"{grp}: {fam} {slot}"))
    out += [s for s in MP.SPECS if s[0] in ANCHORS]
    return out


def main():
    if not MP.gpu_quiet():
        sys.exit("GPU tidak sepi: hentikan pekerjaan GPU lain dulu (pengukuran waktu hanya sah pada GPU sepi)")
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    models = {}
    for sid, ds, name, size, blocks, budget, note in specs():
        m, info = make_model(name, 3, MP.NC[ds], budget=budget, size=size, blocks=blocks)
        dm = to_deploy(m.eval())
        models[sid] = (dm, {"id": sid, "dataset": ds, "model": name, "size": info["size"], "blocks": info["blocks"], "keterangan": note, "params_train": info["params_train"],
                            "params_deploy": count_params(dm), "macs_juta": round(macs(dm, (3, 32, 32), "cpu") / 1e6, 2)})
    ids = list(models)
    res = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "waktu": time.strftime("%Y-%m-%d %H:%M:%S"), "putaran": [], "meta": {k: v[1] for k, v in models.items()}}
    for rnd, order in enumerate((ids, ids[::-1])):
        out = {}
        for sid in order:
            out[sid] = b = bench_model(models[sid][0], (3, 32, 32), dev)
            print(f"[putaran {rnd + 1}] {sid}: b1 fp16 CL graph {b['fp16|CL|graph']['median_ms']:.3f} ms | thr b256 fp16 {b['throughput_img_per_s_b256_CL']['fp16']:.0f} img/s | params {models[sid][1]['params_deploy']}", flush=True)
        res["putaran"].append(out)
    (RESULTS / "public").mkdir(parents=True, exist_ok=True)
    (RESULTS / "public" / "inference_small.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("tersimpan: results/public/inference_small.json")


if __name__ == "__main__":
    main()
