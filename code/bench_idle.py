# -*- coding: utf-8 -*-
"""Pengukuran di GPU KOSONG (README 30.188; aturan dan dugaan ditulis SEBELUM data).

Bagian A: waktu SATU langkah latih sintetis (maju + mundur + SGD; batch 256, bf16, channels_last, CUDA graph = konfigurasi latih)
          pada 32x32 dan 64x64 untuk ECN b5 32/7/8, PLS-Net v2528, PLS-Net v2028, ResNet-tiny (lebar maksimum <= 117.450 parameter) dan RepNet.
          50 langkah pemanasan, 5 pengulangan x 200 langkah per lintasan; DUA lintasan (urutan model maju lalu mundur) agar tidak ada model yang selalu
          berjalan paling dingin atau paling panas; median dan rentang atas 10 pengulangan. Memori puncak = torch.cuda.max_memory_allocated selama langkah sintetis.
Bagian B: pengukuran ulang WAKTU run PE200 yang semula berjalan saat GPU dibagi dengan antrean lain (README 30.182): v2528 dan v2028, 200 epoch,
          seed 0, pada retinamnist, dermamnist, bloodmnist, eurosat, gtsrb dan pets (12 run; run_id berawalan PE200T|). Hanya waktunya yang dipakai.
Keluaran: results/public/bench_idle.json; run Bagian B di results/pilot/runs_PE200T.jsonl.
Pakai (di code/): python bench_idle.py [--a] [--b]   (tanpa opsi: A lalu B). Laptop di tombol listrik, tidak ada proses lain di GPU.
"""
from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import math
import statistics as st
import subprocess
import sys
import time

import torch

import measure_mechanism as mm
import models_extra
import run_experiments as RE
from common import RESULTS
from models import build, deploy_params
from train import train_one

with contextlib.redirect_stdout(io.StringIO()):
    import analyze_20 as A

models_extra.PLS_VARIANTS[2528] = dict(c=(16, 40, 76), stem="s1", share=3, n1=1, kind="ir", ir_e=4)

OUT = RESULTS / "public" / "bench_idle.json"
RUNS_T = RESULTS / "pilot" / "runs_PE200T.jsonl"
BS, N_STEPS, REPS, WARM = 256, 200, 5, 50
ECN = "ECN b5 32/7/8"
MODELOS = {ECN: ("ecn", 32, (5, 7, 8)), "PLS-Net v2528": ("pls", 2528, None), "PLS-Net v2028": ("pls", 2028, None),
           "ResNet-tiny": ("resnettiny", mm.fit("resnettiny", (1, 1, 1)), (1, 1, 1)), "RepNet": ("repnet", mm.fit("repnet", None), None)}
DS_B = ("retinamnist", "dermamnist", "bloodmnist", "eurosat", "gtsrb", "pets")
PLS_B = (("pls2528", "pls", 2528, None), ("pls2028", "pls", 2028, None))


def gpu_state() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,clocks.mem,utilization.gpu,memory.used,power.draw", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"indisponivel: {e}"


def langkah(name, res, dev) -> dict:
    """Satu lintasan pengukuran satu model pada resolusi `res`."""
    mdl, size, blocks = MODELOS[name]
    rig = None
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        rig = mm.Rig(build(mdl, 3, 10, size, blocks), BS, res, dev, True, True)
        rig.capture()
        for _ in range(WARM):
            rig.run()
        torch.cuda.synchronize()
        reps = []
        for _ in range(REPS):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(N_STEPS):
                rig.run()
            b.record()
            torch.cuda.synchronize()
            reps.append(a.elapsed_time(b) / N_STEPS)
        return {"reps_ms": reps, "mem_puncak_mib": torch.cuda.max_memory_allocated() / 2**20, "gpu_sesudah": gpu_state()}
    except Exception as ex:  # noqa: BLE001
        return {"erro": f"{type(ex).__name__}: {str(ex)[:300]}"}
    finally:
        del rig
        torch.cuda.empty_cache()


def bagian_a(dev) -> dict:
    out = {"batch": BS, "langkah_per_repetisi": N_STEPS, "repetisi_per_lintasan": REPS, "lintasan": 2, "params": {}, "res": {}}
    for name, (mdl, size, blocks) in MODELOS.items():
        out["params"][name] = deploy_params(build(mdl, 3, 10, size, blocks))
    for res in (32, 64):
        rec = {n: {"reps_ms": [], "mem_puncak_mib": [], "erro": None} for n in MODELOS}
        for lint, ordem in enumerate((list(MODELOS), list(MODELOS)[::-1])):
            for name in ordem:
                r = langkah(name, res, dev)
                if "erro" in r:
                    rec[name]["erro"] = r["erro"]
                    print(f"  {res}x{res} lintasan {lint + 1} {name:14s} GAGAL: {r['erro']}", flush=True)
                    continue
                rec[name]["reps_ms"] += r["reps_ms"]
                rec[name]["mem_puncak_mib"].append(r["mem_puncak_mib"])
                print(f"  {res}x{res} lintasan {lint + 1} {name:14s} median {st.median(r['reps_ms']):7.2f} ms/langkah | memori {r['mem_puncak_mib']:7.0f} MiB | {r['gpu_sesudah']}", flush=True)
        for name, r in rec.items():
            if r["reps_ms"]:
                r["ms_median"], r["ms_min"], r["ms_max"] = st.median(r["reps_ms"]), min(r["reps_ms"]), max(r["reps_ms"])
                r["mem_puncak_mib"] = max(r["mem_puncak_mib"])
        base = rec[ECN]
        for name, r in rec.items():
            if "ms_median" in r and "ms_median" in base:
                r["rasio_ECN_sobre_model"] = base["ms_median"] / r["ms_median"]
        out["res"][str(res)] = rec
    return out


def baris(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def bagian_b() -> dict:
    RUNS_T.parent.mkdir(parents=True, exist_ok=True)
    done = {r["run_id"] for r in baris(RUNS_T)}
    for ds in DS_B:
        for tag, mdl, size, blocks in PLS_B:
            cfg = RE.rv_cfg("PE200", ds, tag, mdl, size, blocks, 0, 200, {})
            rid = "PE200T|" + cfg.run_id
            if rid in done:
                continue
            t0 = time.time()
            rec = train_one(dataclasses.replace(cfg, run_id=rid))
            with open(RUNS_T, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"B {rid}: val {rec['val_acc']:.2f} teste {rec['test_acc']:.2f} {rec['train_time_s']:.0f}s (total {time.time() - t0:.0f}s) | {gpu_state()}", flush=True)
    orig = {}
    for r in baris(RESULTS / "pilot" / "runs_PE200.jsonl"):
        if r["seed"] == 0:
            orig[(r["tag"].rsplit("_E200", 1)[0], r["dataset"])] = r
    res = {}
    for r in baris(RUNS_T):
        tag = r["tag"].rsplit("_E200", 1)[0]
        o = orig.get((tag, r["dataset"]))
        ecn_min = A.D[(r["dataset"], ECN)]["min"]
        res[f"{tag}|{r['dataset']}"] = {"detik_ulang": r["train_time_s"], "detik_asli": o["train_time_s"] if o else None, "acc_uji_ulang": r["test_acc"], "acc_uji_asli": o["test_acc"] if o else None,
                                        "rasio_ke_ECN50_ulang": r["train_time_s"] / 60 / ecn_min, "rasio_ke_ECN50_asli": (o["train_time_s"] / 60 / ecn_min) if o else None,
                                        "mem_puncak_mib": r["peak_mem_train_mib"]}
    return res


def main() -> None:
    a_only, b_only = "--a" in sys.argv, "--b" in sys.argv
    do_a, do_b = a_only or not b_only, b_only or not a_only
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    out = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    out["gpu"] = torch.cuda.get_device_name(0)
    out["inicio_" + ("A" if do_a else "B")] = time.strftime("%Y-%m-%d %H:%M:%S")
    out["gpu_antes"] = gpu_state()
    print("GPU antes:", out["gpu_antes"], flush=True)
    if do_a and "A" not in out:
        out["A"] = bagian_a(dev)
        out["A_fim"] = time.strftime("%Y-%m-%d %H:%M:%S")
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    if do_b:
        out["B"] = bagian_b()
        out["B_fim"] = time.strftime("%Y-%m-%d %H:%M:%S")
        out["gpu_depois"] = gpu_state()
        OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("gravado", OUT, flush=True)


if __name__ == "__main__":
    main()
    sys.exit(0)
