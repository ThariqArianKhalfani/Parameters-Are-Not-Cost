# -*- coding: utf-8 -*-
"""Ukur INFERENSI arsitektur kelompok G (G1 CIFAR-10 17 rb sampai 117 rb par.; G2 CIFAR-100 15 rb sampai 129 rb par.) plus jangkar, dengan protokol 21.3 (infer.bench_model), pada GPU SEPI (README 25.4).
Dua putaran (maju lalu mundur). Penggunaan: python measure_g.py [nama_berkas_keluaran.json] -> results/public/<nama>. Jalankan SENDIRIAN: tidak boleh ada pekerjaan GPU lain."""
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
from run_experiments import STAGES  # noqa: E402

ANCHORS = ("pub_resnet20_c10", "pub_ecn_b6_16_34_c10", "ours_resnettiny_c10", "pub_resnet20_c100", "pub_ecn_b6_64_34_c100")


def specs():
    out = []
    seen = set()
    for stg in ("G1", "G2", "G3", "K3", "L1"):
        for c in STAGES[stg](None, {}):
            sid = f"{stg}_{c.tag}"
            if sid in seen:        # beberapa seed memakai arsitektur yang sama: ukur sekali
                continue
            seen.add(sid)
            out.append((sid, c.dataset, c.model, c.size, c.blocks, c.budget, f"{stg}: {c.tag}"))
    out += [s for s in MP.SPECS if s[0] in ANCHORS]
    return out


def main():
    outname = sys.argv[1] if len(sys.argv) > 1 else "inference_g.json"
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
            try:
                out[sid] = b = bench_model(models[sid][0], (3, 32, 32), dev)
                print(f"[putaran {rnd + 1}] {sid}: b1 fp16 CL graph {b['fp16|CL|graph']['median_ms']:.3f} ms | thr b256 fp16 {b['throughput_img_per_s_b256_CL']['fp16']} | params {models[sid][1]['params_deploy']}", flush=True)
            except Exception as e:  # noqa: BLE001  (mis. memori habis pada model besar: dicatat, tidak menghentikan pengukuran lain)
                out[sid] = {"error": f"{type(e).__name__}: {str(e)[:120]}"}
                print(f"[putaran {rnd + 1}] {sid}: GAGAL {out[sid]['error']}", flush=True)
        res["putaran"].append(out)
    (RESULTS / "public").mkdir(parents=True, exist_ok=True)
    (RESULTS / "public" / outname).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("tersimpan: results/public/" + outname)


if __name__ == "__main__":
    main()
