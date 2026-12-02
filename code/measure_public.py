# -*- coding: utf-8 -*-
"""Ukur INFERENSI semua arsitektur (milik kami dan rekonstruksi model publik) dengan protokol S5 yang sama (infer.bench_model), pada GPU yang SAMA dan SEPI (README 21).
Latensi dan throughput hanya bergantung pada ARSITEKTUR, bukan nilai bobot, jadi model dibangun baru (bobot acak) dalam bentuk inferensi (BN dilipat bila bisa); akurasinya datang dari run latih.
Dua putaran (urutan maju lalu mundur) untuk mendeteksi drift termal. Hasil: results/public/inference_public.json.
Jalankan SENDIRIAN: tidak boleh ada pekerjaan GPU lain."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import RESULTS  # noqa: E402
from infer import bench_model, macs  # noqa: E402
from models import count_params, deploy_params, make_model, to_deploy  # noqa: E402

# (id, dataset, model, size, blocks, budget, keterangan)
SPECS = [
    # --- milik kami, CIFAR-10 (anggaran 40.000)
    ("ours_thriftyres_T15_c10", "cifar10", "thriftyres", None, (15, 5), 40000, "kami: ThriftyRes T=15"),
    ("ours_thriftyres_T30_c10", "cifar10", "thriftyres", None, (30, 5), 40000, "kami: ThriftyRes T=30"),
    ("ours_thriftyres_T45_c10", "cifar10", "thriftyres", None, (45, 5), 40000, "kami: ThriftyRes T=45"),
    ("ours_thrifty_old_c10", "cifar10", "thrifty", None, None, 40000, "kami: ThriftyStyle lama"),
    ("ours_resnettiny_c10", "cifar10", "resnettiny", None, None, 40000, "kami: ResNet-tiny"),
    ("ours_repnet_c10", "cifar10", "repnet", None, None, 40000, "kami: RepNet"),
    ("ours_mbv3small_w1_c10", "cifar10", "mbv3small", 1.0, None, None, "pembanding: MobileNetV3-small 1.0"),
    # --- milik kami, CIFAR-100 (anggaran 600.000)
    ("ours_resnettiny_c100", "cifar100", "resnettiny", None, None, 600000, "kami: ResNet-tiny (model final KD+CutMix)"),
    ("ours_repnet_c100", "cifar100", "repnet", None, None, 600000, "kami: RepNet"),
    ("ours_mbv3small_c100", "cifar100", "mbv3small", None, None, 600000, "kami: MobileNetV3-small 551 rb"),
    ("ours_mbv3small_w1_c100", "cifar100", "mbv3small", 1.0, None, None, "pembanding: MobileNetV3-small 1.0"),
    # --- rekonstruksi publik, CIFAR-10
    ("pub_resnet20_c10", "cifar10", "cifarresnet", 20, None, None, "publik: ResNet-20 (He et al.)"),
    ("pub_resnet32_c10", "cifar10", "cifarresnet", 32, None, None, "publik: ResNet-32"),
    ("pub_resnet44_c10", "cifar10", "cifarresnet", 44, None, None, "publik: ResNet-44"),
    ("pub_resnet56_c10", "cifar10", "cifarresnet", 56, None, None, "publik: ResNet-56"),
    ("pub_ecn_b6_16_34_c10", "cifar10", "ecn", 16, (6, 3, 4), None, "publik: ECN blok 6, 16 kanal, skala 3/4"),
    ("pub_ecn_b6_32_12_c10", "cifar10", "ecn", 32, (6, 1, 2), None, "publik: ECN blok 6, 32 kanal, skala 1/2"),
    ("pub_ecn_b5_32_34_c10", "cifar10", "ecn", 32, (5, 3, 4), None, "publik: ECN blok 5, 32 kanal, skala 3/4"),
    # --- rekonstruksi publik, CIFAR-100
    ("pub_resnet20_c100", "cifar100", "cifarresnet", 20, None, None, "publik: ResNet-20"),
    ("pub_resnet32_c100", "cifar100", "cifarresnet", 32, None, None, "publik: ResNet-32"),
    ("pub_resnet44_c100", "cifar100", "cifarresnet", 44, None, None, "publik: ResNet-44"),
    ("pub_resnet56_c100", "cifar100", "cifarresnet", 56, None, None, "publik: ResNet-56"),
    ("pub_ecn_b6_64_34_c100", "cifar100", "ecn", 64, (6, 3, 4), None, "publik: ECN blok 6, 64 kanal, skala 3/4 (444.900 par.)"),
    ("pub_ecn_b5_64_78_c100", "cifar100", "ecn", 64, (5, 7, 8), None, "publik: ECN blok 5, 64 kanal, skala 7/8 (412.164 par.)"),
    # --- arsitektur ThriftyNets di CIFAR-100 (T=40, anggaran 600.000): akurasi hanya klaim makalah kecuali nanti dilatih
    ("ours_thriftyres_T40_c100", "cifar100", "thriftyres", None, (40, 5), 600000, "ThriftyNets (rekonstruksi kami) T=40 pada 600 rb par."),
]
NC = {"cifar10": 10, "cifar100": 100}


def gpu_quiet() -> bool:
    out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    util, mem = [int(x) for x in out.split(",")]
    print(f"GPU sebelum ukur: util {util}%, memori {mem} MiB", flush=True)
    return util <= 10 and mem <= 1500


def build_all():
    models = {}
    for sid, ds, name, size, blocks, budget, note in SPECS:
        m, info = make_model(name, 3, NC[ds], budget=budget, size=size, blocks=blocks)
        dm = to_deploy(m.eval())
        models[sid] = (dm, {"id": sid, "dataset": ds, "model": name, "size": info["size"], "blocks": info["blocks"], "keterangan": note,
                            "params_train": info["params_train"], "params_deploy": count_params(dm), "macs_juta": round(macs(dm, (3, 32, 32), "cpu") / 1e6, 2)})
    return models


def main():
    if not gpu_quiet():
        sys.exit("GPU tidak sepi: hentikan pekerjaan GPU lain dulu (pengukuran waktu hanya sah pada GPU sepi)")
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    models = build_all()
    ids = list(models)
    res = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "waktu": time.strftime("%Y-%m-%d %H:%M:%S"), "putaran": [], "meta": {k: v[1] for k, v in models.items()}}
    x = torch.randn(256, 3, 32, 32, device=dev)
    for _ in range(300):                                    # pemanasan GPU/clock sebelum pengukuran
        pass
    for rnd, order in enumerate((ids, ids[::-1])):
        out = {}
        for sid in order:
            dm = models[sid][0]
            out[sid] = bench_model(dm, (3, 32, 32), dev)
            b = out[sid]
            print(f"[putaran {rnd + 1}] {sid}: b1 fp32 eager {b['fp32|NCHW|eager']['median_ms']:.3f} ms | b1 fp16 CL graph {b['fp16|CL|graph']['median_ms']:.3f} ms | "
                  f"thr b256 fp16 {b['throughput_img_per_s_b256_CL']['fp16']:.0f} img/s | mem {b['peak_mem_mib_b1_fp32']:.0f} MiB", flush=True)
        res["putaran"].append(out)
    (RESULTS / "public").mkdir(parents=True, exist_ok=True)
    (RESULTS / "public" / "inference_public.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("tersimpan: results/public/inference_public.json")


if __name__ == "__main__":
    main()
