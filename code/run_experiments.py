# -*- coding: utf-8 -*-
"""Pengatur eksperimen tahap S1 sampai S6 dan guru T (README bagian 7). Dapat dilanjutkan (run yang sudah ada dilewati) dan memakai beberapa proses pekerja.

    python run_experiments.py --stage S2 --epochs 30 --seeds 5 --workers 3
Keputusan data-dependen (R0 dari S2a, augmentasi terbaik dari S2, resep terbaik dari S2/S2b, arsitektur terbaik dari S3/S4) dihitung dari akurasi VALIDASI
saja dan disimpan di results/settings.json.
"""
from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

from common import RESULTS
from train import Cfg, train_one

ROOT = Path(__file__).resolve().parent.parent
SETTINGS = RESULTS / "settings.json"
B10, B100 = 40_000, 600_000
CUDA_EXIT = 75          # kode keluar pekerja yang konteks CUDA-nya rusak; peluncur memulainya ulang (maksimum MAX_RESTART kali per pekerja)
MAX_RESTART = 4
CUDA_MARKERS = ("CUDA error", "AcceleratorError", "cuDNN error", "CUDNN_STATUS", "CUBLAS_STATUS", "out of memory", "OutOfMemoryError")


def n_incidents(run_id: str) -> int:
    p = RESULTS / "cuda_incidents.jsonl"
    if not p.exists():
        return 0
    return sum(1 for line in p.read_text(encoding="utf-8").splitlines() if line.strip() and json.loads(line).get("run_id") == run_id)


START_STAGGER_S = 25   # jeda mulai antar pekerja agar pencarian algoritma cudnn.benchmark tidak berbenturan memori di awal


# ------------------------------------------------------------------------------------------------ penyimpanan
def read_runs() -> list:
    rows = []
    for f in sorted(glob.glob(str(RESULTS / "runs*.jsonl"))):
        with open(f, encoding="utf-8") as fh:
            rows += [json.loads(line) for line in fh if line.strip()]
    return rows


def settings() -> dict:
    return json.loads(SETTINGS.read_text(encoding="utf-8")) if SETTINGS.exists() else {}


def save_settings(d: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    SETTINGS.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")


def mean_val(rows, **flt) -> float:
    v = [r["val_acc"] for r in rows if all(r.get(k) == x for k, x in flt.items())]
    return sum(v) / len(v) if v else float("nan")


# ------------------------------------------------------------------------------------------------ resep
def recipe_fields(tag: str, st: dict) -> dict:
    """Bidang Cfg untuk resep R0..R5 (README bagian 6-7). R5 memakai augmentasi terbaik hasil S2 (st['best_aug'])."""
    r0 = st.get("r0", {"lr": 0.2, "wd": 5e-4})
    base = {"lr": r0["lr"], "wd": r0["wd"], "ls": 0.0, "ema": False, "aug": "cropflip", "kd": False}
    steps = {"R0": {}, "R1": {"ls": 0.1}, "R2": {"ls": 0.1, "ema": True}, "R3a": {"ls": 0.1, "ema": True, "aug": "cutout"}, "R3b": {"ls": 0.1, "ema": True, "aug": "mixup"},
             "R3c": {"ls": 0.1, "ema": True, "aug": "cutmix"}, "R4": {"ls": 0.1, "ema": True, "kd": True}, "R5": {"ls": 0.1, "ema": True, "aug": st.get("best_aug", "cropflip"), "kd": True}}
    return {**base, **steps[tag]}


def mk(stage, tag, dataset, model, seed, epochs, budget, st, recipe=None, **kw) -> Cfg:
    f = recipe_fields(recipe, st) if recipe else {}
    if f.get("kd"):
        f["teacher"] = str(RESULTS / "teachers" / f"{dataset}.pt")
    f.update(kw)
    rid = f"{stage}|{tag}|{dataset}|{model}|e{epochs}|s{seed}"
    return Cfg(dataset=dataset, model=model, budget=budget, epochs=epochs, seed=seed, stage=stage, tag=tag, run_id=rid, **f)


# ------------------------------------------------------------------------------------------------ tahap
def stage_T(a, st):
    return [Cfg(dataset=d, model="resnet18", budget=None, epochs=a.teacher_epochs, lr=0.1, wd=5e-4, ls=0.1, seed=0, stage="T", tag="teacher", save_ckpt=True,
                ckpt_path=str(RESULTS / "teachers" / f"{d}.pt"), run_id=f"T|teacher|{d}|resnet18|e{a.teacher_epochs}|s0", eval_every=5) for d in ("cifar10", "cifar100")]


def stage_S1(a, st):
    variants = {"cpu_fp32": dict(data_mode="cpu", amp="none", channels_last=False), "gpu_fp32": dict(amp="none", channels_last=False),
                "gpu_bf16": dict(amp="bf16", channels_last=False), "gpu_bf16_cl": dict(amp="bf16", channels_last=True),
                "gpu_bf16_cl_bs512": dict(amp="bf16", channels_last=True, bs=512, lr=0.4)}
    return [Cfg(dataset="cifar10", model="resnettiny", budget=B10, epochs=4, seed=s, stage="S1", tag=v, eval_every=4, run_id=f"S1|{v}|cifar10|resnettiny|e4|s{s}", **kw)
            for v, kw in variants.items() for s in range(3)]


def stage_S2a(a, st):
    return [Cfg(dataset="cifar10", model="resnettiny", budget=B10, epochs=a.epochs, seed=0, stage="S2a", tag=f"lr{lr}_wd{wd}", lr=lr, wd=wd, run_id=f"S2a|lr{lr}_wd{wd}|cifar10|resnettiny|e{a.epochs}|s0")
            for lr in (0.1, 0.2, 0.4) for wd in (1e-4, 5e-4)]


def stage_S2(a, st):
    return [mk("S2", t, "cifar10", "resnettiny", s, a.epochs, B10, st, recipe=t) for s in range(a.seeds) for t in ("R0", "R1", "R2", "R3a", "R3b", "R3c", "R4")]


def stage_S2b(a, st):
    cfgs = []
    for s in range(a.seeds):
        cfgs.append(mk("S2b", "R5", "cifar10", "resnettiny", s, a.epochs, B10, st, recipe="R5"))
        cfgs.append(mk("S2b", "R6", "cifar10", "resnettiny", s, 2 * a.epochs, B10, st, recipe="R5"))
    return cfgs


def _archs(dataset, st):
    best = st.get("best_recipe", "R0")
    recs = ["R0"] if best == "R0" else ["R0", best]
    return recs


def stage_S3(a, st):
    cfgs = []
    for s in range(a.seeds):
        for model, budget, size in (("resnettiny", B10, None), ("repnet", B10, None), ("thrifty", B10, None), ("mbv3small", None, 1.0)):
            for rec in _archs("cifar10", st):
                tag = f"{model}{'_w1.0' if size else ''}|{rec}"
                cfgs.append(mk("S3", tag, "cifar10", model, s, a.epochs, budget, st, recipe=rec, size=size, save_ckpt=(s == 0)))
    return cfgs


def stage_S4(a, st):
    cfgs = []
    for s in range(a.seeds4):
        for model, budget, size in (("resnettiny", B100, None), ("repnet", B100, None), ("mbv3small", B100, None), ("mbv3small", None, 1.0)):
            for rec in _archs("cifar100", st):
                tag = f"{model}{'_w1.0' if size else ''}|{rec}"
                cfgs.append(mk("S4", tag, "cifar100", model, s, a.epochs, budget, st, recipe=rec, size=size, save_ckpt=(s == 0)))
    return cfgs


def stage_S6(a, st):
    cfgs = []
    for dataset, budget, n in (("cifar10", B10, a.seeds), ("cifar100", B100, a.seeds4)):
        b = st.get(f"best_arch_{dataset}")
        if not b:
            raise SystemExit(f"belum ada keputusan arsitektur terbaik untuk {dataset}; jalankan --decide S3/S4 dulu")
        for s in range(n):
            cfgs.append(mk("S6", f"{b['model']}|{b['recipe']}", dataset, b["model"], s, a.long_epochs, budget, st, recipe=b["recipe"], save_ckpt=(s == 0)))
    return cfgs


E7 = 60   # jadwal penyaringan Fase 2 (README 14)


def stage_S7(a, st):
    """Fase 2, putaran 1 (penyaringan, 1 seed, SELEKSI HANYA DARI AKURASI VALIDASI): LR dan weight decay untuk thrifty lama, dan ThriftyRes (F=64, T=15, h=5)."""
    cfgs = []
    for model, lr, wd in (("thrifty", 0.4, 5e-4), ("thrifty", 0.1, 5e-4), ("thrifty", 0.2, 5e-4), ("thrifty", 0.1, 5e-5),
                          ("thriftyres", 0.1, 5e-4), ("thriftyres", 0.2, 5e-4), ("thriftyres", 0.1, 5e-5), ("thriftyres", 0.4, 5e-4)):
        tag = f"{model}_lr{lr}_wd{wd}"
        cfgs.append(Cfg(dataset="cifar10", model=model, budget=B10, epochs=E7, seed=0, lr=lr, wd=wd, stage="S7", tag=tag, run_id=f"S7|{tag}|cifar10|{model}|e{E7}|s0", eval_every=10))
    return cfgs


E8 = 200  # jadwal penyaringan Fase 2 putaran 2 (README 14.5)


def stage_S8(a, st):
    """Fase 2, putaran 2 (1 seed, 200 epoch, SELEKSI HANYA DARI VALIDASI): ThriftyRes lr 0,4 wd 5e-4 (pilihan S7) lawan wd 1e-3, T=30, dan distilasi murni."""
    teacher = str(RESULTS / "teachers" / "cifar10.pt")
    variants = [("T30", dict(blocks=(30, 5))), ("KD", dict(kd=True, kd_alpha=0.5, kd_T=4.0, teacher=teacher)), ("wd1e-3", dict(wd=1e-3)), ("ref", {})]
    cfgs = []
    for name, kw in variants:
        tag = f"thriftyres_{name}"
        fields = dict(dataset="cifar10", model="thriftyres", budget=B10, epochs=E8, seed=0, lr=0.4, wd=5e-4, stage="S8", tag=tag, eval_every=20, run_id=f"S8|{tag}|cifar10|thriftyres|e{E8}|s0")
        fields.update(kw)
        cfgs.append(Cfg(**fields))
    return cfgs


def stage_S9(a, st):
    """Fase 2, putaran 3 (1 seed, 200 epoch, SELEKSI HANYA DARI VALIDASI; README 14.8): T=45, dan batch 128 (2x langkah, lr 0,2) pada T=15 dan T=30."""
    variants = [("T45_bs256", dict(blocks=(45, 5), bs=256, lr=0.4)),
                ("T15_bs128", dict(blocks=(15, 5), bs=128, lr=0.2)),
                ("T30_bs128", dict(blocks=(30, 5), bs=128, lr=0.2))]
    cfgs = []
    for name, kw in variants:
        tag = f"thriftyres_{name}"
        fields = dict(dataset="cifar10", model="thriftyres", budget=B10, epochs=E8, seed=0, wd=5e-4, stage="S9", tag=tag, eval_every=20, run_id=f"S9|{tag}|cifar10|thriftyres|e{E8}|s0")
        fields.update(kw)
        cfgs.append(Cfg(**fields))
    return cfgs


def stage_S10(a, st):
    """Fase 2, putaran 4 (1 seed, SELEKSI HANYA DARI VALIDASI; README 14.10): jadwal 400 epoch pada T=45 (penentu) dan T=15 (diagnostik)."""
    cfgs = []
    for name, T in (("T45_e400", 45), ("T15_e400", 15)):
        tag = f"thriftyres_{name}"
        cfgs.append(Cfg(dataset="cifar10", model="thriftyres", budget=B10, epochs=400, seed=0, lr=0.4, wd=5e-4, bs=256, blocks=(T, 5), stage="S10", tag=tag,
                        eval_every=20, run_id=f"S10|{tag}|cifar10|thriftyres|e400|s0"))
    return cfgs


def stage_S11(a, st):
    """Fase 3, kecepatan latih (README 15.3). JALANKAN SENDIRIAN (--workers 1) dengan GPU kosong. resnettiny B10, 4 epoch, 3 pengulangan, tujuh varian + generalitas."""
    variants = {"cpu_fp32": dict(data_mode="cpu", amp="none", channels_last=False),
                "gpu_bf16_cl": dict(amp="bf16", channels_last=True),
                "gpu_bf16_cl_bs512": dict(amp="bf16", channels_last=True, bs=512, lr=0.4),
                "graph_bf16_cl": dict(amp="bf16", channels_last=True, cuda_graph=True),
                "graph_bf16_cl_bs512": dict(amp="bf16", channels_last=True, bs=512, lr=0.4, cuda_graph=True),
                "graph_bf16_nchw": dict(amp="bf16", channels_last=False, cuda_graph=True),
                "graph_fp32_nchw": dict(amp="none", channels_last=False, cuda_graph=True)}
    cfgs = [Cfg(dataset="cifar10", model="resnettiny", budget=B10, epochs=4, seed=s, stage="S11", tag=v, eval_every=4, run_id=f"S11|{v}|cifar10|resnettiny|e4|s{s}", **kw)
            for v, kw in variants.items() for s in range(3)]
    for name, model, blocks in (("thriftyres15", "thriftyres", (15, 5)), ("thriftyres45", "thriftyres", (45, 5)), ("mbv3small", "mbv3small", None)):
        for mode in ("eager", "graph"):
            tag = f"gen_{name}_{mode}"
            cfgs.append(Cfg(dataset="cifar10", model=model, budget=B10 if model == "thriftyres" else None, blocks=blocks, epochs=3, seed=0, lr=0.4, wd=5e-4,
                            cuda_graph=(mode == "graph"), stage="S11", tag=tag, eval_every=3, run_id=f"S11|{tag}|cifar10|{model}|e3|s0"))
    return cfgs


def stage_S11b(a, st):
    """Fase 3, kesetaraan akurasi graph (README 15.3): resnettiny B10 R0 30 epoch seed 0..2 dengan CUDA graph, dibandingkan (HANYA validasi) dengan run eager S3."""
    return [mk("S11b", "resnettiny|R0|graph", "cifar10", "resnettiny", s, 30, B10, st, recipe="R0", cuda_graph=True) for s in range(3)]


def stage_S12(a, st):
    """Fase 3, B100 (README 15.5, bersyarat S11b lulus): resnettiny R0 dengan CUDA graph, jadwal panjang. 1 seed, SELEKSI HANYA DARI VALIDASI."""
    cfgs = []
    for epochs, wd in ((400, 5e-4), (800, 5e-4), (800, 1e-3)):
        tag = f"resnettiny_graph_e{epochs}_wd{wd}"
        cfgs.append(Cfg(dataset="cifar100", model="resnettiny", budget=B100, epochs=epochs, seed=0, lr=0.4, wd=wd, bs=256, cuda_graph=True, stage="S12", tag=tag,
                        eval_every=50, run_id=f"S12|{tag}|cifar100|resnettiny|e{epochs}|s0"))
    return cfgs


def stage_S13(a, st):
    """Fase 3, B100 putaran resep (README 15.7): resnettiny CIFAR-100 600K, eager, 200 epoch, lr 0,4 wd 5e-4, satu faktor per run. 1 seed, SELEKSI HANYA DARI VALIDASI."""
    teacher = str(RESULTS / "teachers" / "cifar100.pt")
    variants = [("KD", dict(kd=True, kd_alpha=0.7, kd_T=4.0, teacher=teacher)), ("cutmix", dict(aug="cutmix")), ("LS", dict(ls=0.1)), ("mixup", dict(aug="mixup"))]
    cfgs = []
    for name, kw in variants:
        tag = f"resnettiny_{name}"
        fields = dict(dataset="cifar100", model="resnettiny", budget=B100, epochs=200, seed=0, lr=0.4, wd=5e-4, bs=256, stage="S13", tag=tag, eval_every=20,
                      run_id=f"S13|{tag}|cifar100|resnettiny|e200|s0")
        fields.update(kw)
        cfgs.append(Cfg(**fields))
    return cfgs


def stage_T2(a, st):
    """Guru CIFAR-100 lebih kuat (README 15.8): ResNet-18, resep T yang sama, 150 epoch; berkas BARU agar guru 30 epoch tidak tertimpa."""
    return [Cfg(dataset="cifar100", model="resnet18", budget=None, epochs=150, lr=0.1, wd=5e-4, ls=0.1, seed=0, stage="T2", tag="teacher150", save_ckpt=True,
                ckpt_path=str(RESULTS / "teachers" / "cifar100_e150.pt"), run_id="T2|teacher150|cifar100|resnet18|e150|s0", eval_every=10)]


def _s14_cfg(name, aug, epochs, teacher_file):
    tag = f"resnettiny_{name}"
    return Cfg(dataset="cifar100", model="resnettiny", budget=B100, epochs=epochs, seed=0, lr=0.4, wd=5e-4, bs=256, aug=aug, kd=True, kd_alpha=0.7, kd_T=4.0,
               teacher=str(RESULTS / "teachers" / teacher_file), stage="S14" if teacher_file == "cifar100.pt" else "S14b", tag=tag, eval_every=20,
               run_id=f"{'S14' if teacher_file == 'cifar100.pt' else 'S14b'}|{tag}|cifar100|resnettiny|e{epochs}|s0")


def stage_S14(a, st):
    """Fase 3, B100 putaran gabungan (README 15.8): KD + CutMix 200, KD + MixUp 200, KD + CutMix 400 (guru 30 epoch). 1 seed, SELEKSI HANYA DARI VALIDASI."""
    return [_s14_cfg("KD_cutmix_e200", "cutmix", 200, "cifar100.pt"), _s14_cfg("KD_mixup_e200", "mixup", 200, "cifar100.pt"), _s14_cfg("KD_cutmix_e400", "cutmix", 400, "cifar100.pt")]


def stage_S14b(a, st):
    """Fase 3, B100: KD (guru 150 epoch, T2) + CutMix 200 epoch (README 15.8)."""
    return [_s14_cfg("KD150_cutmix_e200", "cutmix", 200, "cifar100_e150.pt")]


def stage_S11c(a, st):
    """Fase 3, pengukuran ulang BERSIH baseline kecepatan latih (README 17.1; S11 terganggu dry-run). Jalankan SENDIRIAN, tanpa proses lain."""
    variants = {"cpu_fp32_re": dict(data_mode="cpu", amp="none", channels_last=False), "gpu_bf16_cl_re": dict(amp="bf16", channels_last=True),
                "graph_bf16_cl_re": dict(amp="bf16", channels_last=True, cuda_graph=True)}
    return [Cfg(dataset="cifar10", model="resnettiny", budget=B10, epochs=4, seed=s, stage="S11c", tag=v, eval_every=4, run_id=f"S11c|{v}|cifar10|resnettiny|e4|s{s}", **kw)
            for v, kw in variants.items() for s in range(3)]


def stage_T3(a, st):
    """Guru CIFAR-10 lebih kuat (README 20): ResNet-18, resep T, 150 epoch; berkas BARU results/teachers/cifar10_e150.pt (guru 30 epoch tidak ditimpa)."""
    return [Cfg(dataset="cifar10", model="resnet18", budget=None, epochs=150, lr=0.1, wd=5e-4, ls=0.1, seed=0, stage="T3", tag="teacher150", save_ckpt=True,
                ckpt_path=str(RESULTS / "teachers" / "cifar10_e150.pt"), run_id="T3|teacher150|cifar10|resnet18|e150|s0", eval_every=10)]


def _s17_cfg(name, **kw):
    tag = f"thriftyres_T15_{name}"
    return Cfg(**{**dict(dataset="cifar10", model="thriftyres", budget=B10, blocks=(15, 5), epochs=200, seed=0, lr=0.4, wd=5e-4, bs=256, stage="S17", tag=tag, eval_every=20,
                         run_id=f"S17|{tag}|cifar10|thriftyres|e200|s0"), **kw})


def stage_S17(a, st):
    """Fase 5, CIFAR-10 penyaringan metode pada T=15 (proksi murah T=45), 200 epoch, 1 seed, SELEKSI HANYA DARI VALIDASI (README 20). Pembanding: S8 ref val 89,48."""
    return [_s17_cfg("EMA", ema=True, ema_decay=0.999), _s17_cfg("AA", aug="autoaug")]


def stage_S17b(a, st):
    """Fase 5, CIFAR-10: distilasi dari guru kuat T3 (dijalankan SETELAH T3 selesai)."""
    return [_s17_cfg("KD150", kd=True, kd_alpha=0.7, kd_T=4.0, teacher=str(RESULTS / "teachers" / "cifar10_e150.pt"))]


def _s18_cfg(name, epochs=200, **kw):
    tag = f"resnettiny_KD150_cutmix_{name}"
    return Cfg(**{**dict(dataset="cifar100", model="resnettiny", budget=B100, epochs=epochs, seed=0, lr=0.4, wd=5e-4, bs=256, aug="cutmix", kd=True, kd_alpha=0.7, kd_T=4.0,
                         teacher=str(RESULTS / "teachers" / "cifar100_e150.pt"), stage="S18", tag=tag, eval_every=20,
                         run_id=f"S18|{tag}|cifar100|resnettiny|e{epochs}|s0"), **kw})


def stage_S18(a, st):
    """Fase 5, CIFAR-100 di atas resep terbaik S14b (KD guru 150 epoch + CutMix, 200 epoch, val 74,76): + EMA, + AutoAugment. 1 seed, SELEKSI HANYA DARI VALIDASI (README 20.1)."""
    return [_s18_cfg("EMA", ema=True, ema_decay=0.999), _s18_cfg("AA", aug="autoaug+cutmix")]


def stage_S18b(a, st):
    """Fase 5, CIFAR-100: resep terbaik S14b dengan 400 epoch (README 20.1)."""
    return [_s18_cfg("e400", epochs=400)]


def stage_T4(a, st):
    """Guru CIFAR-100 lebih kuat lagi (README 20.4): ResNet-18, 300 epoch, CutMix + LS 0,1, lr 0,1; berkas BARU results/teachers/cifar100_e300cm.pt."""
    return [Cfg(dataset="cifar100", model="resnet18", budget=None, epochs=300, lr=0.1, wd=5e-4, ls=0.1, aug="cutmix", seed=0, stage="T4", tag="teacher300cm", save_ckpt=True,
                ckpt_path=str(RESULTS / "teachers" / "cifar100_e300cm.pt"), run_id="T4|teacher300cm|cifar100|resnet18|e300|s0", eval_every=10)]


def stage_S19(a, st):
    """Fase 5, CIFAR-100: resep S14b (KD + CutMix, 200 epoch) dengan guru T4 (README 20.4). 1 seed, SELEKSI HANYA DARI VALIDASI."""
    return [_s18_cfg("T4teacher", teacher=str(RESULTS / "teachers" / "cifar100_e300cm.pt"), stage="S19", tag="resnettiny_KD300cm_cutmix_e200", run_id="S19|resnettiny_KD300cm_cutmix_e200|cifar100|resnettiny|e200|s0")]


def _s20_cfgs(seeds):
    return [Cfg(dataset="cifar10", model="thriftyres", budget=B10, blocks=(45, 5), epochs=200, seed=s, lr=0.4, wd=5e-4, bs=256, trainval=True, stage="S20", tag="thriftyres_T45_50k",
                eval_every=50, save_ckpt=(s == 0), run_id=f"S20|thriftyres_T45_50k|cifar10|thriftyres|e200|s{s}") for s in seeds]


def stage_S20a(a, st):
    """Konfirmatori akhir CIFAR-10 (README 20.7, DIKUNCI): thriftyres T=45, dilatih pada 50.000 gambar; seed 0, 2, 4 (proses A)."""
    return _s20_cfgs((0, 2, 4))


def stage_S20b(a, st):
    """Konfirmatori akhir CIFAR-10 (README 20.7): seed 1, 3 (proses B)."""
    return _s20_cfgs((1, 3))


def _s15_cfgs(seeds):
    """Konfirmatori akhir CIFAR-100 (README 20.9, DIKUNCI): resnettiny 582.014 par., KD (guru 150 epoch, alpha 0,7, suhu 4) + CutMix, 200 epoch, dilatih pada 50.000 gambar."""
    return [Cfg(dataset="cifar100", model="resnettiny", budget=B100, epochs=200, seed=s, lr=0.4, wd=5e-4, bs=256, aug="cutmix", kd=True, kd_alpha=0.7, kd_T=4.0,
                teacher=str(RESULTS / "teachers" / "cifar100_e150.pt"), trainval=True, stage="S15", tag="resnettiny_KD150_cutmix_50k", eval_every=50, save_ckpt=(s == 0),
                run_id=f"S15|resnettiny_KD150_cutmix_50k|cifar100|resnettiny|e200|s{s}") for s in seeds]


def stage_S15a(a, st):
    return _s15_cfgs((0, 2, 4))


def stage_S15b(a, st):
    return _s15_cfgs((1, 3))


def stage_S15(a, st):
    """Konfirmatori B100 (README 17 butir 2): 5 seed, SATU konfigurasi, uji dibaca sekali per run. Konfigurasi dibaca dari settings.json['b100_final'] yang diisi SETELAH
    diumumkan di README (tidak ada bawaan, agar tidak terjalankan tanpa deklarasi). Kunci yang dikenali: aug, kd, kd_alpha, kd_T, teacher (nama berkas di results/teachers), epochs."""
    f = st.get("b100_final")
    if not f:
        raise SystemExit("settings.json['b100_final'] belum diisi: umumkan konfigurasi akhir B100 di README dulu, lalu isi (lihat README 15.8 dan 17)")
    cfgs = []
    for s in range(5):
        kw = dict(aug=f.get("aug", "cropflip"), kd=bool(f.get("kd", False)), kd_alpha=f.get("kd_alpha", 0.7), kd_T=f.get("kd_T", 4.0))
        if kw["kd"]:
            kw["teacher"] = str(RESULTS / "teachers" / f["teacher"])
        cfgs.append(Cfg(dataset="cifar100", model="resnettiny", budget=B100, epochs=int(f["epochs"]), seed=s, lr=0.4, wd=5e-4, bs=256, stage="S15", tag=f["name"], eval_every=20,
                        save_ckpt=(s == 0), run_id=f"S15|{f['name']}|cifar100|resnettiny|e{int(f['epochs'])}|s{s}", **kw))
    return cfgs


def stage_S16(a, st):
    """Konfirmatori B10 (README 17 butir 3, DIKUNCI): thriftyres T=45 (F=61, 39.869 par.), batch 256, lr 0,4, wd 5e-4, cropflip, 200 epoch, seed 0..4, uji dibaca sekali per run."""
    return [Cfg(dataset="cifar10", model="thriftyres", budget=B10, blocks=(45, 5), epochs=200, seed=s, lr=0.4, wd=5e-4, bs=256, stage="S16", tag="thriftyres_T45", eval_every=20,
                save_ckpt=(s == 0), run_id=f"S16|thriftyres_T45|cifar10|thriftyres|e200|s{s}") for s in range(5)]


# ------------------------------------------------------------------------------------------------ REKONSTRUKSI MODEL PUBLIK (README 21)
def _pub(stage, tag, dataset, model, size, blocks, seed, **kw) -> Cfg:
    """Cfg model publik. size = kedalaman (cifarresnet) atau kanal awal (ecn). Semua run: bobot epoch terakhir, uji dibaca sekali, checkpoint pemulihan tiap 10 epoch."""
    ep = kw.get("epochs", 200)
    rid = f"{stage}|{tag}|{dataset}|{model}{size}|e{ep}|s{seed}"
    base = dict(dataset=dataset, model=model, budget=None, size=size, blocks=blocks, seed=seed, stage=stage, tag=tag, run_id=rid, eval_every=50, save_ckpt=(seed == 0), resume_every=10)
    base.update(kw)
    return Cfg(**base)


# Protokol B ("bersama" = resep R0 kami: SGD Nesterov lr 0,4, wd 5e-4, batch 256, pemanasan 15% + kosinus, bf16, cropflip, 200 epoch, 45.000/5.000/10.000)
PROTO_B = dict(epochs=200, bs=256, lr=0.4, wd=5e-4)
# Protokol A He et al. (arXiv 1512.03385 bagian 4.2): SGD momentum 0,9 biasa, lr 0,1 dibagi 10 pada 50% dan 75% langkah, wd 1e-4, batch 128, 64.000 iterasi (= 182 epoch pada 45.000 gambar), tanpa pemanasan
PROTO_A_HE = dict(epochs=182, bs=128, lr=0.1, wd=1e-4, momentum=0.9, nesterov=False, sched="step", milestones=(0.5, 0.75), warmup_frac=0.0, eval_every=26)


def stage_P1a(a, st):
    """ResNet-20/32/44/56 CIFAR-10, protokol A (makalah He et al.). Urutan seed-dulu agar hasil sebagian seimbang. n=3 untuk 20; n=2 untuk 32 dan 56; n=1 untuk 44 (revisi biaya, README 21.6)."""
    seeds = {20: (0, 1, 2), 32: (0, 1), 44: (0,), 56: (0, 1)}
    return [_pub("P1a", f"he_resnet{d}_protoA", "cifar10", "cifarresnet", d, None, s, **PROTO_A_HE) for s in (0, 1, 2) for d in (20, 32, 44, 56) if s in seeds[d]]


def stage_P1b(a, st):
    """ResNet-20/32/44/56 CIFAR-10, protokol B (resep R0 kami): 3 seed (20, 32, 56), 2 seed (44) (revisi biaya, README 21.6)."""
    return [_pub("P1b", f"he_resnet{d}_protoB", "cifar10", "cifarresnet", d, None, s, **PROTO_B) for s in (0, 1, 2) for d in (20, 32, 44, 56) if not (s == 2 and d == 44)]


def stage_P1c(a, st):
    """ResNet CIFAR-100, protokol B: kedalaman 20 dan 32 (di dalam anggaran 600 rb) 3 seed; 44 dan 56 (di luar anggaran) 1 seed."""
    out = []
    for s in (0, 1, 2):
        for d in (20, 32, 44, 56):
            if s > 0 and d in (44, 56):
                continue
            out.append(_pub("P1c", f"he_resnet{d}_protoB", "cifar100", "cifarresnet", d, None, s, **PROTO_B))
    return out


def stage_P2a(a, st):
    """ECN blok 6 CIFAR-10 (16 kanal, skala 3/4, 35.370 par.; klaim 89,92 pada 500 epoch). Protokol A ECN (Tabel 6): 500 epoch, batch 512, lr 0,1 dibagi 10 pada 40% dan 80%, 50.000 gambar,
    momentum 0,9 biasa dan wd 5e-4 (DUA TERAKHIR TIDAK DISEBUT MAKALAH: asumsi kami). 1 seed."""
    return [_pub("P2a", "ecn_b6_16_34_protoA", "cifar10", "ecn", 16, (6, 3, 4), 0, epochs=500, bs=512, lr=0.1, wd=5e-4, momentum=0.9, nesterov=False, sched="step", milestones=(0.4, 0.8),
                 warmup_frac=0.0, trainval=True, eval_every=100)]


def stage_P2b(a, st):
    """ECN blok 6 CIFAR-10 (35.370 par.) protokol B, 3 seed."""
    return [_pub("P2b", "ecn_b6_16_34_protoB", "cifar10", "ecn", 16, (6, 3, 4), s, **PROTO_B) for s in (0, 1, 2)]


def stage_P2c(a, st):
    """ECN blok 6 CIFAR-100 (64 kanal, skala 3/4, 444.900 par.; klaim 76,80 pada 500 epoch) protokol B, 2 seed (200 epoch, batch 256, 45.000 gambar)."""
    return [_pub("P2c", "ecn_b6_64_34_protoB", "cifar100", "ecn", 64, (6, 3, 4), s, **PROTO_B) for s in (0, 1)]


def stage_P2d(a, st):
    """ECN blok 6 CIFAR-100 protokol A (500 epoch, batch 128, lr 0,1 dibagi 10 pada 40% dan 80%, 50.000 gambar), 1 seed. SANGAT MAHAL; dijalankan hanya bila waktu ada."""
    return [_pub("P2d", "ecn_b6_64_34_protoA", "cifar100", "ecn", 64, (6, 3, 4), 0, epochs=500, bs=128, lr=0.1, wd=5e-4, momentum=0.9, nesterov=False, sched="step", milestones=(0.4, 0.8),
                 warmup_frac=0.0, trainval=True, eval_every=100)]


def stage_P3a(a, st):
    """ThriftyNets (ThriftyRes = rekonstruksi kami dari Persamaan 2) CIFAR-10 dengan protokol MAKALAH (arXiv 2007.10106 bagian IV): 50.000 gambar, 500 batch/epoch (batch 100), 200 epoch,
    SGD lr 0,1 dibagi 10 pada epoch 50/100/150, augmentasi crop+flip. Momentum 0,9 biasa dan wd 5e-4 TIDAK disebut makalah (asumsi kami). Klaim: T=15 90,15 +- 0,42; T=45 90,95 +- 0,45 (rata-rata 5 run). Revisi biaya (README 21.6): T=15 2 seed, T=45 1 seed."""
    kw = dict(epochs=200, bs=100, lr=0.1, wd=5e-4, momentum=0.9, nesterov=False, sched="step", milestones=(0.25, 0.5, 0.75), warmup_frac=0.0, trainval=True, eval_every=50)
    out = []
    for s in (0, 1):
        out.append(_pub("P3a", "thriftynet_T15_protoA", "cifar10", "thriftyres", None, (15, 5), s, budget=B10, **kw))
        if s == 0:
            out.append(_pub("P3a", "thriftynet_T45_protoA", "cifar10", "thriftyres", None, (45, 5), s, budget=B10, **kw))
    return out


def stage_P3b(a, st):
    """Model KAMI di protokol B dengan seed tambahan agar sebanding (n=3): ThriftyRes T=15 (seed 1, 2; seed 0 = S8 thriftyres_ref) dan ResNet-tiny 37.036 par. 200 epoch (3 seed)."""
    out = [_pub("P3b", "thriftyres_T15_protoB", "cifar10", "thriftyres", None, (15, 5), s, budget=B10, **PROTO_B) for s in (1, 2)]
    out += [_pub("P3b", "resnettiny_protoB", "cifar10", "resnettiny", None, None, s, budget=B10, **PROTO_B) for s in (0, 1, 2)]
    return out


# ------------------------------------------------------------------------------------------------ RENTANG 5-15 RB PARAMETER, CIFAR-10 (README 22)
Q_CAPS = {"S5": 5250, "S10": 10500, "S15": 15750}   # batas parameter INFERENSI per slot = nominal (5/10/15 rb) + 5%; tiap keluarga memakai ukuran TERBESAR yang muat
Q_FAM = {  # keluarga: (model, blocks, kelompok). ECN = model publik (rekonstruksi, README 21.1); kelompok "kami" = model kami
    "ecn_b5": ("ecn", (5, 1, 2), "publik"), "ecn_b6": ("ecn", (6, 1, 2), "publik"),
    "ecn_b5_paper": ("ecn", (5, 1, 2), "publik"),   # KONFIGURASI MAKALAH (16 kanal, 9.066 par., klaim 84,56): ukuran tetap 16, hanya di slot S10 (ukuran terbesar yang muat di S10 adalah 17, bukan 16)
    "thriftyres_T15": ("thriftyres", (15, 5), "kami"), "thriftyres_T30": ("thriftyres", (30, 5), "kami"), "thriftyres_T45": ("thriftyres", (45, 5), "kami"),
    "thrifty_lama": ("thrifty", None, "kami"), "resnettiny": ("resnettiny", (1, 1, 1), "kami"), "repnet": ("repnet", None, "kami")}
Q_RECIPE = dict(cuda_graph=True, resume_every=0)     # resep R0 (PROTO_B) dengan CUDA graph (README 15.3 dan 22.3); resume tidak didukung bersama graph; run kecil, diulang utuh bila putus
_Q_CACHE: dict = {}


def q_size(fam: str, slot: str):
    """Ukuran (kanal awal / lebar / filter) terbesar keluarga `fam` yang parameter INFERENSI-nya <= batas slot (parameter menaik monoton terhadap ukuran pada rentang ini; dicek di README 22)."""
    key = (fam, slot)
    if fam == "ecn_b5_paper":
        assert slot == "S10"
        return 16
    if key not in _Q_CACHE:
        from models import build, deploy_params
        model, blocks, _ = Q_FAM[fam]
        best = None
        for c in range(3, 80):
            try:
                p = deploy_params(build(model, 3, 10, c, blocks))
            except Exception:  # noqa: BLE001  (ukuran terlalu kecil untuk keluarga ini)
                continue
            if p <= Q_CAPS[slot]:
                best = c
            else:
                break
        _Q_CACHE[key] = best
    return _Q_CACHE[key]


def q_fams(slot: str) -> list:
    return [f for f in Q_FAM if f != "ecn_b5_paper" or slot == "S10"]


def _q_cfg(stage: str, fam: str, slot: str, seed: int) -> Cfg:
    model, blocks, _ = Q_FAM[fam]
    return _pub(stage, f"{fam}_{slot}", "cifar10", model, q_size(fam, slot), blocks, seed, **PROTO_B, **Q_RECIPE)


def _q1a(slot):
    def f(a, st):
        """Q1a (README 22.2): semua kandidat, 1 seed (seed 0), protokol B + graph, CIFAR-10, satu slot parameter."""
        return [_q_cfg(f"Q1a_{slot}", fam, slot, 0) for fam in q_fams(slot)]
    return f


def q_select(slot: str) -> dict:
    """Pemilihan Q1b HANYA dari akurasi VALIDASI seed 0 (Q1a): dua model kami terbaik per slot; semua ECN (publik) maju. Dicatat di results/q_selection.jsonl."""
    rows = [r for r in read_runs() if r.get("stage") == f"Q1a_{slot}"]
    val = {r["tag"][:-(len(slot) + 1)]: r["val_acc"] for r in rows}
    if set(val) != set(q_fams(slot)):
        raise SystemExit(f"Q1a_{slot} belum lengkap ({sorted(val)}); Q1b tidak dapat memilih")
    ours = sorted([f for f in val if Q_FAM[f][2] == "kami"], key=lambda f: (-val[f], f))[:2]
    pub = [f for f in val if Q_FAM[f][2] == "publik"]
    sel = {"slot": slot, "val_seed0": val, "kami_terpilih": ours, "publik": pub}
    p = RESULTS / "q_selection.jsonl"
    if not (p.exists() and f'"slot": "{slot}"' in p.read_text(encoding="utf-8")):
        with open(p, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({**sel, "waktu": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False) + "\n")
    return sel


def _q1b(slot):
    def f(a, st):
        """Q1b (README 22.2): seed 1 dan 2 untuk semua ECN dan dua model kami terbaik (menurut validasi Q1a) per slot."""
        sel = q_select(slot)
        return [_q_cfg(f"Q1b_{slot}", fam, slot, s) for s in (1, 2) for fam in sel["publik"] + sel["kami_terpilih"]]
    return f


def stage_Q1c(a, st):
    """ECN blok 5 16/1/2 (9.066 par.; klaim 84,56 pada 500 epoch) dengan protokol ECN (README 21.2): 500 epoch, batch 512, lr 0,1 dibagi 10 pada 40% dan 80%, 50.000 gambar,
    momentum 0,9 biasa dan wd 5e-4 (dua terakhir tidak disebut makalah: asumsi kami). 1 seed. Eager (resume checkpoint aktif)."""
    return [_pub("Q1c", "ecn_b5_16_12_protoA", "cifar10", "ecn", 16, (5, 1, 2), 0, epochs=500, bs=512, lr=0.1, wd=5e-4, momentum=0.9, nesterov=False, sched="step", milestones=(0.4, 0.8),
                 warmup_frac=0.0, trainval=True, eval_every=100)]


Q_STAGES = {**{f"Q1a_{s}": _q1a(s) for s in Q_CAPS}, **{f"Q1b_{s}": _q1b(s) for s in Q_CAPS}, "Q1c": stage_Q1c}

# ------------------------------------------------------------------------------------------------ KELOMPOK GTX 1650: RENTANG PARAMETER LEBIH LUAS (README 23)
G_RECIPE = dict(amp="none", channels_last=False, cuda_graph=True, resume_every=0, eval_bs=250)   # protokol B tetapi fp32 + NCHW (GTX 1650: tanpa bf16 asli, tanpa tensor core; uji waktu README 22.8/23.2)


def g_size(model: str, blocks, ncls: int, cap: int):
    """Ukuran terbesar keluarga `model` dengan parameter inferensi <= cap (monoton menaik terhadap ukuran)."""
    from models import build, deploy_params
    best = None
    for c in range(3, 400):
        try:
            p = deploy_params(build(model, 3, ncls, c, blocks))
        except Exception:  # noqa: BLE001
            continue
        if p <= cap:
            best = c
        else:
            break
    return best


G_EAGER = {"ecn_b6_32_34"}     # model yang OOM pada GTX 1650 4 GB saat CUDA graph (README 26.14): dijalankan MODE BIASA (tanpa graph); batch, lr, wd, epoch, fp32 sama; graph dan eager terbukti setara (15.6)


def _g_cfg(stage, tag, dataset, model, size, blocks, seed) -> Cfg:
    kw = {**PROTO_B, **G_RECIPE}
    if tag in G_EAGER:
        kw["cuda_graph"] = False
    return _pub(stage, tag, dataset, model, size, blocks, seed, **kw)


# Konfigurasi ECN yang dipublikasikan (Tabel 6; parameter CIFAR-10 cocok persis, README 21.1) yang berkanal awal <= 32 (64 kanal diperkirakan melebihi 4 GB pada batch 256): (blok, kanal, pembilang, penyebut)
G1_ECN = [(5, 16, 3, 4), (6, 16, 1, 2), (5, 32, 1, 2), (5, 16, 7, 8), (5, 32, 3, 4), (6, 32, 1, 2), (6, 16, 7, 8), (5, 32, 7, 8), (6, 32, 3, 4)]
G1_CAPS = (19514, 32946, 66986, 117450)      # batas parameter untuk model kami (= parameter ECN yang dipublikasikan pada slot itu; kami tidak boleh lebih besar)


def stage_G1(a, st):
    """Kelompok GTX 1650 (fp32), CIFAR-10, rentang 17 rb sampai 117 rb parameter, 1 seed (pemetaan; README 23). Urutan prioritas: murah dulu."""
    out = []
    for cap in G1_CAPS:
        for fam, model, blocks in (("resnettiny", "resnettiny", (1, 1, 1)), ("repnet", "repnet", None)):
            out.append(_g_cfg("G1", f"{fam}_c{cap}", "cifar10", model, g_size(model, blocks, 10, cap), blocks, 0))
    ecn = lambda k, c, n, d: _g_cfg("G1", f"ecn_b{k}_{c}_{n}{d}", "cifar10", "ecn", c, (k, n, d), 0)  # noqa: E731
    out += [ecn(*t) for t in G1_ECN[:4]]
    for cap in G1_CAPS[:2]:
        out.append(_g_cfg("G1", f"thriftyres_T15_c{cap}", "cifar10", "thriftyres", g_size("thriftyres", (15, 5), 10, cap), (15, 5), 0))
    out += [ecn(*t) for t in G1_ECN[4:]]
    return out


Q_STAGES["G1"] = stage_G1

# ------------------------------------------------------------------------------------------------ Q2: PENINGKATAN BERBASIS ECN, SLOT 10 RB (README 24)
Q2S_VARIANTS = [  # (tag, blocks=(blok, pembilang, penyebut, iterasi), kanal awal, perubahan Cfg). B0 = ECN blok 5 skala 1/2 kanal 17 (9.972 par.) = model Q1 slot 10 rb.
    ("B0", (5, 1, 2, 3), 17, {}),
    ("IT6", (5, 1, 2, 6), 15, {}),          # 6 iterasi per blok (makalah: 3), kanal diperkecil agar parameter <= 10.500: 9.550
    ("IT4", (5, 1, 2, 4), 17, {}),          # 10.482
    ("IT5", (5, 1, 2, 5), 16, {}),          # 10.026
    ("SC34", (5, 3, 4, 3), 11, {}),         # skala 3/4 (6 lapis lebih sempit), 10.309
    ("LS01", (5, 1, 2, 3), 17, dict(ls=0.1)),
    ("WD2e-4", (5, 1, 2, 3), 17, dict(wd=2e-4)),
    ("WD1e-3", (5, 1, 2, 3), 17, dict(wd=1e-3)),
    ("LR0.2", (5, 1, 2, 3), 17, dict(lr=0.2)),
    ("LR0.8", (5, 1, 2, 3), 17, dict(lr=0.8)),
    ("E400", (5, 1, 2, 3), 17, dict(epochs=400)),
]


def stage_Q2s(a, st):
    """Q2 penyaringan (README 24): 11 varian ECN di slot 10 rb, CIFAR-10, seed 0, protokol B-fp32 (GTX 1650; B0 ikut sebagai pembanding di kelompok yang sama). Seleksi HANYA dari validasi."""
    out = []
    for tag, blocks, size, kw in Q2S_VARIANTS:
        fields = {**PROTO_B, **G_RECIPE, **kw}
        out.append(_pub("Q2s", f"ecn_{tag}", "cifar10", "ecn", size, blocks, 0, **fields))
    return out


Q_STAGES["Q2s"] = stage_Q2s

# ------------------------------------------------------------------------------------------------ KELENGKAPAN DATA (README 25)
# Run yang dulu dilewati aturan "galat CUDA dua kali" (README 21.9; penyebab: konflik memori sementara antar-proses, bukan kegagalan deterministik) dikecualikan dari aturan itu. Pengecualian terdokumentasi.
INCIDENT_EXEMPT = {"P3a|thriftynet_T15_protoA|cifar10|thriftyresNone|e200|s0",
                   "G1|ecn_b6_32_34|cifar10|ecn32|e200|s0",   # OOM graph di GTX 1650 (2 insiden 2026-11-10 09:21 dan 09:22); diulang dalam mode biasa (README 26.14)
                   "G2|ecn_b6_32_34|cifar100|ecn32|e200|s0"}  # OOM juga dalam mode biasa (2 insiden 2026-11-11 03:07 dan 03:09; 3,40 GiB teralokasi dari 3,63 GiB); diulang dengan PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (README 30.15)


def stage_K1(a, st):
    """K1 (README 25): ulang ThriftyNets T=15 seed 0 protokol makalah (P3a), run_id SAMA dengan yang dilewati agar checkpoint pemulihan (epoch 180 dari 200) dipakai; hanya 20 epoch tersisa."""
    kw = dict(epochs=200, bs=100, lr=0.1, wd=5e-4, momentum=0.9, nesterov=False, sched="step", milestones=(0.25, 0.5, 0.75), warmup_frac=0.0, trainval=True, eval_every=50)
    return [_pub("P3a", "thriftynet_T15_protoA", "cifar10", "thriftyres", None, (15, 5), 0, budget=B10, **kw)]


def stage_K2(a, st):
    """K2 (README 25): ECN blok 6 64/3/4 (444.900 par.) pada CIFAR-100 dengan jalur akhir model kami (S15): KD (guru ResNet-18 150 epoch, alpha 0,7, suhu 4) + CutMix, 200 epoch, 50.000 gambar,
    lr 0,4, wd 5e-4, batch 256, bf16; seed 0, 1, 2. Eager dengan checkpoint pemulihan (KD dan CutMix tidak mendukung graph)."""
    return [Cfg(dataset="cifar100", model="ecn", budget=None, size=64, blocks=(6, 3, 4), epochs=200, seed=s, lr=0.4, wd=5e-4, bs=256, aug="cutmix", kd=True, kd_alpha=0.7, kd_T=4.0,
                teacher=str(RESULTS / "teachers" / "cifar100_e150.pt"), trainval=True, stage="K2", tag="ecn_b6_64_34_KD150_cutmix_50k", eval_every=50, save_ckpt=(s == 0), resume_every=10,
                run_id=f"K2|ecn_b6_64_34_KD150_cutmix_50k|cifar100|ecn64|e200|s{s}") for s in (0, 1, 2)]


# G2: kelompok GTX 1650 (fp32), CIFAR-100, 15 rb sampai 129 rb parameter, 1 seed (README 25.2)
G2_ECN = [(5, 16, 1, 2), (5, 16, 3, 4), (6, 16, 1, 2), (5, 16, 7, 8), (5, 32, 1, 2), (6, 16, 3, 4), (5, 32, 3, 4), (6, 16, 7, 8), (6, 32, 1, 2), (6, 32, 3, 4)]
G2_CAPS = (25364, 41220, 75716, 129060)       # batas parameter model kami = parameter ECN yang dipublikasikan pada slot itu (CIFAR-100, Tabel 7)


def stage_G2(a, st):
    out = []
    for cap in G2_CAPS:
        for fam, model, blocks in (("resnettiny", "resnettiny", (1, 1, 1)), ("repnet", "repnet", None)):
            out.append(_g_cfg("G2", f"{fam}_c{cap}", "cifar100", model, g_size(model, blocks, 100, cap), blocks, 0))
    out += [_g_cfg("G2", f"ecn_b{k}_{c}_{n}{d}", "cifar100", "ecn", c, (k, n, d), 0) for k, c, n, d in G2_ECN]
    return out


def stage_Q2c(a, st):
    """Q2c (README 24.2, konfirmatori): ECN blok 5 skala 1/2 kanal 17 (9.972 par.) dengan 400 epoch (satu-satunya varian Q2s yang lolos ambang validasi), seed 0, 1, 2 di RTX 5060 (bf16, graph, protokol B).
    Pembanding: ECN yang sama 200 epoch n=3 (Q1b_S10 dan Q1a_S10)."""
    return [_pub("Q2c", "ecn_b5_E400_S10", "cifar10", "ecn", 17, (5, 1, 2), s, **{**PROTO_B, **Q_RECIPE, "epochs": 400}) for s in (0, 1, 2)]


def stage_Q2d(a, st):
    """Q2d (README 24.2, kontrol keadilan): ThriftyRes T=30 slot 10 rb (filter 30, 10.390 par.) dengan 400 epoch, seed 0, 1, 2 di RTX 5060 (bf16, graph, protokol B), agar keluarga kami mendapat anggaran epoch yang sama."""
    return [_pub("Q2d", "thriftyres_T30_E400_S10", "cifar10", "thriftyres", 30, (30, 5), s, **{**PROTO_B, **Q_RECIPE, "epochs": 400}) for s in (0, 1, 2)]


# ------------------------------------------------------------------------------------------------ SEMUA RENTANG (README 26)
K3_ECN = [(5, 64, 3, 4), (5, 64, 7, 8)]       # ECN yang dipublikasikan pada CIFAR-100: 218.948 par. (112 juta MAC) dan 412.164 par. (196 juta MAC); jalur KD+CutMix model akhir kami
L1_BUDGETS = (25364, 41220, 75716, 129060, 218948, 251684, 412164)   # batas parameter ResNet-tiny pada CIFAR-100 (= parameter ECN yang dipublikasikan pada slot itu)
G3_ECN = [(5, 64, 3, 4), (6, 32, 7, 8), (6, 64, 1, 2), (5, 64, 7, 8), (6, 64, 3, 4)]    # ECN yang dipublikasikan pada CIFAR-10: 195.818 / 223.754 / 228.554 / 389.034 / 421.770 par.
G3_CAPS = (195818, 228554, 389034, 421770)


def _c100_pipeline(stage, tag, model, size, blocks, budget, seed, resume=10, save=False):
    return Cfg(dataset="cifar100", model=model, budget=budget, size=size, blocks=blocks, epochs=200, seed=seed, lr=0.4, wd=5e-4, bs=256, aug="cutmix", kd=True, kd_alpha=0.7, kd_T=4.0,
               teacher=str(RESULTS / "teachers" / "cifar100_e150.pt"), trainval=True, stage=stage, tag=tag, eval_every=50, save_ckpt=save, resume_every=resume,
               run_id=f"{stage}|{tag}|cifar100|{model}{size if size is not None else 'b' + str(budget)}|e200|s{seed}")


def stage_K3(a, st):
    """K3 (README 26): ECN yang dipublikasikan pada CIFAR-100 (218.948 dan 412.164 par.) dengan jalur akhir model kami (KD + CutMix + 50.000 gambar, 200 epoch; sama dengan K2), 1 seed."""
    out = [_c100_pipeline("K3", f"ecn_b{k}_{c}_{n}{d}_KD150_cutmix_50k", "ecn", c, (k, n, d), None, 0) for k, c, n, d in K3_ECN]
    # README 28.2 (dikunci SEBELUM data seed 1 dan 2): ECN 218.948 par. (kandidat CIFAR-100 <= 219 rb) diulang pada seed 1 dan 2 agar n=3; penamaan run identik dengan seed 0
    out += [_c100_pipeline("K3", "ecn_b5_64_34_KD150_cutmix_50k", "ecn", 64, (5, 3, 4), None, s) for s in (1, 2)]
    return out


def stage_L1(a, st):
    """L1 (README 26): ResNet-tiny pada CIFAR-100 dengan jalur akhir model kami (KD + CutMix + 50.000 gambar, 200 epoch) pada tujuh batas parameter, seed 0 dan 1 (seed 2 didaftarkan terpisah bila perlu)."""
    return [_c100_pipeline("L1", f"resnettiny_KD150_cutmix_50k_b{cap}", "resnettiny", None, None, cap, s) for s in (0, 1) for cap in L1_BUDGETS]


def stage_G3(a, st):
    """G3 (README 26): CIFAR-10, 195 rb sampai 422 rb par., RTX 5060 (bf16, graph, protokol B), 1 seed: ResNet-tiny dan RepNet pada batas parameter ECN, lalu ECN yang dipublikasikan."""
    out = []
    for cap in G3_CAPS:
        for fam, model, blocks in (("resnettiny", "resnettiny", (1, 1, 1)), ("repnet", "repnet", None)):
            out.append(_pub("G3", f"{fam}_c{cap}", "cifar10", model, g_size(model, blocks, 10, cap), blocks, 0, **PROTO_B, **Q_RECIPE))
    out += [_pub("G3", f"ecn_b{k}_{c}_{n}{d}", "cifar10", "ecn", c, (k, n, d), 0, **PROTO_B, **Q_RECIPE) for k, c, n, d in G3_ECN]
    return out


Q_STAGES["K3"] = stage_K3
Q_STAGES["L1"] = stage_L1
Q_STAGES["G3"] = stage_G3
Q_STAGES["Q2c"] = stage_Q2c
Q_STAGES["Q2d"] = stage_Q2d
Q_STAGES["K1"] = stage_K1
Q_STAGES["K2"] = stage_K2
QS_FAMS = ("ecn_b5", "repnet", "resnettiny", "thriftyres_T30")     # README 27: ECN (publik) lawan tiga keluarga kami pada slot S10 (<= 10.500 parameter inferensi; ukuran terbesar yang muat, sama dengan Q1)
QS_EPOCHS = (25, 50, 100, 200)
QS_SEEDS = (0, 1, 2)


def stage_QS(a, st):
    """Q-speed (README 27, konfirmatori, dikunci SEBELUM data): kecepatan latih dan akurasi pada epoch tetap. CIFAR-10, slot S10, GTX 1650 fp32 (G_RECIPE: graph, NCHW, eval_bs 250), SATU proses pada satu waktu
    (waktu latih bersih). Tiap panjang epoch = jadwal kosinus PENUH baru (pemanasan 15% dari panjang itu), bukan potongan jadwal 200 epoch. Urutan: seed demi seed (hasil sebagian tetap berguna)."""
    out = []
    for seed in QS_SEEDS:
        for fam in QS_FAMS:
            model, blocks, _ = Q_FAM[fam]
            for ep in QS_EPOCHS:
                out.append(_pub("QS", f"{fam}_S10_E{ep}", "cifar10", model, q_size(fam, "S10"), blocks, seed, **{**PROTO_B, **G_RECIPE, "epochs": ep}))
    return out


Q_STAGES["QS"] = stage_QS

QB_BASE = (("cifarresnet", 8, None, "resnet8"), ("mbv3small", 0.2, None, "mbv3small_w020"))   # pembanding cepat STANDAR; ResNet-8 He et al. = 75.050 par.; MobileNetV3-small lebar 0,2 = 87.274 par. (lebar 0,25 = 118.242 melewati batas G1 117.450)


def stage_QB(a, st):
    """QB (README 27.7, konfirmatori, dikunci SEBELUM data): pembanding cepat standar pada anggaran G1 (<= 117.450 par.), CIFAR-10, GTX 1650 fp32, protokol G1 persis (G_RECIPE, 200 epoch), 3 seed, satu proses pada satu waktu.
    Dibandingkan dengan seed 0 G1 (ECN, RepNet, ResNet-tiny) secara deskriptif; n=3 untuk ketiganya ada di README 27.7."""
    out = []
    for seed in (0, 1, 2):
        for model, size, blocks, tag in QB_BASE:
            out.append(_pub("QB", tag, "cifar10", model, size, blocks, seed, **{**PROTO_B, **G_RECIPE}))
    for seed in (1, 2):     # sisi kami: seed 0 sudah ada di G1 (protokol identik via _g_cfg); seed 1 dan 2 dijalankan di sini agar n=3
        for fam, model, blocks in (("repnet", "repnet", None), ("resnettiny", "resnettiny", (1, 1, 1))):
            out.append(_g_cfg("QB", f"{fam}_c117450", "cifar10", model, g_size(model, blocks, 10, 117450), blocks, seed))
    return out


Q_STAGES["QB"] = stage_QB


def _c10_pipeline(stage, tag, model, size, blocks, seed, resume=10, save=False):
    """Jalur akhir kami pada CIFAR-10 (sama dengan _c100_pipeline: KD guru ResNet-18 150 epoch, alpha 0,7, T 4, CutMix, 50.000 gambar, 200 epoch, lr 0,4, wd 5e-4, batch 256, bf16, eager dengan checkpoint pemulihan)."""
    return Cfg(dataset="cifar10", model=model, budget=None, size=size, blocks=blocks, epochs=200, seed=seed, lr=0.4, wd=5e-4, bs=256, aug="cutmix", kd=True, kd_alpha=0.7, kd_T=4.0,
               teacher=str(RESULTS / "teachers" / "cifar10_e150.pt"), trainval=True, stage=stage, tag=tag, eval_every=50, save_ckpt=save, resume_every=resume,
               run_id=f"{stage}|{tag}|cifar10|{model}{size}|e200|s{seed}")


def stage_K10(a, st):
    """K10 (README 28.3, konfirmatori, dikunci SEBELUM data): ECN blok 5 (keluarga ECN terbaik pada Q1) pada slot S5, S10, S15 CIFAR-10 dengan jalur akhir kami; 3 seed. Pembanding: ECN yang sama dengan resep R0 n=3 (Q1a dan Q1b)."""
    out = []
    for seed in (0, 1, 2):
        for slot in ("S5", "S10", "S15"):
            model, blocks, _ = Q_FAM["ecn_b5"]
            out.append(_c10_pipeline("K10", f"ecn_b5_{slot}_KD150_cutmix_50k", model, q_size("ecn_b5", slot), blocks, seed, save=(seed == 0)))
    return out


def stage_K2L(a, st):
    """K2L (README 28.4, EKSPLORATORI, seed 0): ECN blok 6 64/3/4 (444.900 par.) dengan jalur akhir kami pada 400 epoch (K2 memakai 200), untuk mengukur kemiringan akurasi terhadap epoch menuju klaim ECN 2000 epoch (78,99). Satu seed; bukan putusan."""
    return [Cfg(dataset="cifar100", model="ecn", budget=None, size=64, blocks=(6, 3, 4), epochs=400, seed=0, lr=0.4, wd=5e-4, bs=256, aug="cutmix", kd=True, kd_alpha=0.7, kd_T=4.0,
                teacher=str(RESULTS / "teachers" / "cifar100_e150.pt"), trainval=True, stage="K2L", tag="ecn_b6_64_34_KD150_cutmix_50k_E400", eval_every=50, save_ckpt=True, resume_every=10,
                run_id="K2L|ecn_b6_64_34_KD150_cutmix_50k_E400|cifar100|ecn64|e400|s0")]


Q_STAGES["K10"] = stage_K10
Q_STAGES["K2L"] = stage_K2L
Q_STAGES["G2"] = stage_G2


# ------------------------------------------------------------------------------------------------ PROGRAM Q1 (README 30; dikunci SEBELUM data)
Q1_CAP = 117450            # anggaran parameter inferensi bersama (= G1/QB: ECN b5 32/7/8 yang dipublikasikan, 108.762 par. pada 10 kelas, dengan pembulatan G1)
Q1_C100_CAP = 129060       # anggaran ablasi CIFAR-100 (= G2: batas ResNet-tiny yang sama dengan ECN b5 32/7/8 pada 100 kelas)
XB_FAMS = (("mbv2", "mbv2_c117450"), ("shufflenetv2", "shufflenetv2_c117450"), ("ghostnet", "ghostnet_c117450"))
TIN_FAMS = (("resnettiny", "resnettiny", (1, 1, 1)), ("repnet", "repnet", None), ("resnet8", "cifarresnet", None), ("mbv3small", "mbv3small", None), ("ecn_b5_78", "ecn", (5, 7, 8)))


def tin_size(model: str, blocks):
    """Ukuran keluarga pada tin32 (200 kelas) dengan parameter inferensi <= Q1_CAP: ukuran terbesar yang muat; ResNet-8 tetap (kedalaman 8, tidak dapat diperbesar)."""
    if model == "cifarresnet":
        return 8
    if model == "mbv3small":
        from models import make_model
        return make_model("mbv3small", 3, 200, budget=Q1_CAP)[1]["size"]
    return g_size(model, blocks, 200, Q1_CAP)


def stage_XE(a, st):
    """XE (README 30.4): ECN b5 32/7/8 (108.762 par.) CIFAR-10, seed 1 dan 2, protokol G1 persis (GTX 1650 fp32, graph); seed 0 = run G1 yang ada (tag dan konfigurasi identik)."""
    return [_g_cfg("XE", "ecn_b5_32_78", "cifar10", "ecn", 32, (5, 7, 8), s) for s in (1, 2)]


def stage_XB(a, st):
    """XB (README 30.3): MobileNetV2, ShuffleNetV2, GhostNet pada anggaran G1 (<= 117.450 par.) CIFAR-10, protokol G1/QB persis (GTX 1650 fp32, graph), seed 0, 1, 2 (seed demi seed)."""
    return [_g_cfg("XB", tag, "cifar10", model, g_size(model, None, 10, Q1_CAP), None, seed) for seed in (0, 1, 2) for model, tag in XB_FAMS]


def stage_XD(a, st):
    """XD (README 30.5): Tiny-ImageNet 32x32 ('tin32'), 5 keluarga pada anggaran <= 117.450 par. (200 kelas), resep R0 (PROTO_B, CUDA graph, bf16, RTX 5060), seed 0, 1, 2 (seed demi seed; satu proses pada satu waktu)."""
    return [_pub("XD", tag, "tin32", model, tin_size(model, blocks), blocks, seed, **PROTO_B, **Q_RECIPE) for seed in (0, 1, 2) for tag, model, blocks in TIN_FAMS]


def stage_T5(a, st):
    """Guru tin32 (README 30.6): ResNet-18, resep T2 yang sama (lr 0,1, wd 5e-4, ls 0,1, 150 epoch), pada 90.000 gambar latih; berkas BARU results/teachers/tin32_e150.pt."""
    return [Cfg(dataset="tin32", model="resnet18", budget=None, epochs=150, lr=0.1, wd=5e-4, ls=0.1, seed=0, stage="T5", tag="teacher150", save_ckpt=True,
                ckpt_path=str(RESULTS / "teachers" / "tin32_e150.pt"), run_id="T5|teacher150|tin32|resnet18|e150|s0", eval_every=10)]


def _tin_pipeline(stage, tag, model, size, blocks, seed, resume=10, save=False):
    """Jalur akhir kami pada tin32 (sama dengan _c100_pipeline; guru tin32_e150.pt; 100.000 gambar latih+validasi internal)."""
    return Cfg(dataset="tin32", model=model, budget=None, size=size, blocks=blocks, epochs=200, seed=seed, lr=0.4, wd=5e-4, bs=256, aug="cutmix", kd=True, kd_alpha=0.7, kd_T=4.0,
               teacher=str(RESULTS / "teachers" / "tin32_e150.pt"), trainval=True, stage=stage, tag=tag, eval_every=50, save_ckpt=save, resume_every=resume,
               run_id=f"{stage}|{tag}|tin32|{model}{size}|e200|s{seed}")


def stage_XR(a, st):
    """XR (README 30.6): jalur akhir (KD + CutMix + 100.000 gambar) pada tin32: ResNet-tiny seed 0, 1, 2 (konfirmatori) dan ECN b5 7/8 seed 0 (deskriptif, n=1)."""
    s_rt = tin_size("resnettiny", (1, 1, 1))
    out = [_tin_pipeline("XR", "resnettiny_KD150_cutmix_trainval", "resnettiny", s_rt, (1, 1, 1), s) for s in (0, 1, 2)]
    out.append(_tin_pipeline("XR", "ecn_b5_78_KD150_cutmix_trainval", "ecn", tin_size("ecn", (5, 7, 8)), (5, 7, 8), 0))
    return out


XA_CELLS = {  # sel: (augmentasi, KD, latih pada latih+validasi) - rancangan faktorial KD x CutMix pada 45.000 gambar, ditambah efek 50.000 gambar tanpa dan dengan jalur penuh
    "00_45k": ("cropflip", False, False), "10_45k": ("cropflip", True, False), "01_45k": ("cutmix", False, False), "11_45k": ("cutmix", True, False),
    "00_50k": ("cropflip", False, True), "11_50k": ("cutmix", True, True)}


def stage_XA(a, st):
    """XA (README 30.7): ablasi jalur latih pada ResNet-tiny CIFAR-100 (<= 129.060 par.), 6 sel x 3 seed (seed demi seed), semuanya mode biasa (tanpa graph), bf16, 200 epoch, checkpoint pemulihan; guru cifar100_e150.pt."""
    size = g_size("resnettiny", (1, 1, 1), 100, Q1_C100_CAP)
    out = []
    for seed in (0, 1, 2):
        for cell, (aug, kd, tv) in XA_CELLS.items():
            out.append(Cfg(dataset="cifar100", model="resnettiny", budget=None, size=size, blocks=(1, 1, 1), epochs=200, seed=seed, lr=0.4, wd=5e-4, bs=256, aug=aug, kd=kd, kd_alpha=0.7, kd_T=4.0,
                           teacher=str(RESULTS / "teachers" / "cifar100_e150.pt") if kd else None, trainval=tv, stage="XA", tag=f"resnettiny_{cell}", eval_every=50, save_ckpt=False, resume_every=10,
                           run_id=f"XA|resnettiny_{cell}|cifar100|resnettiny{size}|e200|s{seed}"))
    return out


XT_FAMS = (("resnettiny", "resnettiny", (1, 1, 1)), ("repnet", "repnet", None), ("resnet8", "cifarresnet", None), ("mbv3small", "mbv3small", None),
           ("mbv2", "mbv2", None), ("shufflenetv2", "shufflenetv2", None), ("ghostnet", "ghostnet", None))
XT_EPOCHS = (25, 50, 100, 200)


def xt_size(model: str, blocks):
    if model == "cifarresnet":
        return 8
    if model == "mbv3small":
        return 0.2
    return g_size(model, blocks, 10, Q1_CAP)


def stage_XT(a, st):
    """XT (README 30.23, dikunci sebelum data): waktu-ke-akurasi. CIFAR-10, 7 keluarga pada anggaran <= 117.450 par. (ResNet-tiny, RepNet, ResNet-8, MobileNetV3-small 0,2, MobileNetV2, ShuffleNetV2, GhostNet),
    RTX 5060 resep R0 (CUDA graph, bf16), panjang epoch 25, 50, 100, 200 (jadwal kosinus penuh baru per panjang), seed 0, 1, 2 = 84 run; ditambah ECN b5 32/7/8 seed 0 pada keempat panjang (deskriptif) = 4 run.
    Urutan: seed demi seed, lalu panjang epoch, lalu keluarga; ECN paling akhir (paling lambat)."""
    out = []
    for seed in (0, 1, 2):
        for ep in XT_EPOCHS:
            for tag, model, blocks in XT_FAMS:
                out.append(_pub("XT", f"{tag}_c117450_E{ep}", "cifar10", model, xt_size(model, blocks), blocks, seed, **{**PROTO_B, **Q_RECIPE, "epochs": ep}))
    for ep in XT_EPOCHS:
        out.append(_pub("XT", f"ecn_b5_32_78_c117450_E{ep}", "cifar10", "ecn", 32, (5, 7, 8), 0, **{**PROTO_B, **Q_RECIPE, "epochs": ep}))
    return out


Q_STAGES["XT"] = stage_XT
Q_STAGES["XE"] = stage_XE
Q_STAGES["XB"] = stage_XB
Q_STAGES["XD"] = stage_XD
Q_STAGES["T5"] = stage_T5
Q_STAGES["XR"] = stage_XR
Q_STAGES["XA"] = stage_XA
Q_STAGES["XM"] = lambda a, st: []
Q_STAGES["XM2"] = lambda a, st: []      # pseudo-tahap (README 30.18): bagian B (profil kernel CUPTI) pada batch 64 untuk semua model (ECN tidak muat pada batch 256 di GPU 4 GB)      # pseudo-tahap: pengukuran mekanisme dan latensi CPU (README 30.8), dijalankan oleh run_worker lewat measure_mechanism.py (bukan pelatihan)

# ------------------------------------------------------------------------------------------------ XN: studi desain PLS-Net (README 30.36; dikunci SEBELUM data)
XN_EPOCHS = (25, 50, 100)


def stage_XN1(a, st):
    """XN1 (README 30.36): penyaringan 7 varian PLS-Net (models_extra.PLS_VARIANTS), CIFAR-10, RTX 5060, resep R0 PERSIS seperti XT (PROTO_B + Q_RECIPE: CUDA graph, bf16, channels_last), 25 epoch, seed 0.
    Pemilihan varian untuk XN2 HANYA dari akurasi VALIDASI (bukan uji)."""
    from models_extra import PLS_VARIANTS

    return [_pub("XN1", f"pls{v}_E25", "cifar10", "pls", v, None, 0, **{**PROTO_B, **Q_RECIPE, "epochs": 25}) for v in sorted(PLS_VARIANTS)]


def _xn_top2():
    """Dua varian dengan akurasi validasi tertinggi pada XN1 (seri: id lebih kecil). Bila XN1 belum ada (uji kering): (1, 5)."""
    f = RESULTS / "runs_XN1_w0.jsonl"
    if not f.exists():
        return [1, 5]
    rows = {}
    for line in open(f, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            rows[int(r["size"])] = r["val_acc"]
    if len(rows) < 2:
        return [1, 5]
    return [v for v, _ in sorted(rows.items(), key=lambda kv: (-kv[1], kv[0]))[:2]]


def stage_XN2(a, st):
    """XN2 (README 30.36): konfirmasi 2 varian teratas menurut validasi XN1; seed 0, 1, 2 x 25, 50, 100 epoch; resep R0 persis seperti XT (pembanding XT n=3 pada GPU dan resep yang sama). Urutan: seed, varian, panjang."""
    return [_pub("XN2", f"pls{v}_E{ep}", "cifar10", "pls", v, None, seed, **{**PROTO_B, **Q_RECIPE, "epochs": ep}) for seed in (0, 1, 2) for v in _xn_top2() for ep in XN_EPOCHS]


Q_STAGES["XN1"] = stage_XN1
Q_STAGES["XN2"] = stage_XN2


def stage_XN3(a, st):
    """XN3 (README 30.37): putaran 2 de desenho: variantes 8 a 12, 25 epocas, seed 0, resep R0 como XT e XN1; selecao SOMENTE por acuracia de VALIDACAO."""
    return [_pub("XN3", f"pls{v}_E25", "cifar10", "pls", v, None, 0, **{**PROTO_B, **Q_RECIPE, "epochs": 25}) for v in (8, 9, 10, 11, 12)]


def _xn4_top1():
    """Variante de maior acuracia de VALIDACAO (25 epocas, seed 0) entre as variantes s1 de XN1 (1, 2, 3, 4, 6) e de XN3 (8 a 12) (empate: id menor). Sem XN3: variante 1."""
    best = None
    for fn in ("runs_XN1_w0.jsonl", "runs_XN3_w0.jsonl"):
        f = RESULTS / fn
        if not f.exists():
            continue
        for line in open(f, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                v = int(r["size"])
                if v in (5, 7):          # variantes S2D ficam fora (ja descartadas por validacao)
                    continue
                key = (-r["val_acc"], v)
                if best is None or key < best[0]:
                    best = (key, v)
    return best[1] if best else 1


def stage_XN4(a, st):
    """XN4 (README 30.37): confirmacao final da variante de maior validacao (XN1 e XN3), seeds 0, 1, 2 x 25, 50, 100, 200 epocas; resep R0 como XT (pareamento com XT n=3, inclusive 200 epocas)."""
    v = _xn4_top1()
    return [_pub("XN4", f"pls{v}_E{ep}", "cifar10", "pls", v, None, seed, **{**PROTO_B, **Q_RECIPE, "epochs": ep}) for seed in (0, 1, 2) for ep in (25, 50, 100, 200)]


Q_STAGES["XN3"] = stage_XN3
Q_STAGES["XN4"] = stage_XN4


def stage_XN5(a, st):
    """XN5 (README 30.39; dikunci SEBELUM data): dois controles e uma complementacao, CIFAR-10, RTX 5060 vazia, receita R0 exatamente como XT e XN4, seeds 0, 1, 2.
    (a) controle de MECANISMO: PLS-Net v2 (sem repeticao, mesmos parametros que v1) x 25, 50, 100, 200 epocas; (b) controle de ALINHAMENTO: 'alres' v1 (ResNet-8 com larguras 16/32/80, multiplas de 16, ~104 mil parametros) x 25, 50, 100, 200;
    (c) v1 em 200 epocas (completa o jadwal de v1). Ordem intercalada por seed para diluir deriva de clock."""
    out = []
    for seed in (0, 1, 2):
        for ep in (25, 50, 100, 200):
            out.append(_pub("XN5", f"pls2_E{ep}", "cifar10", "pls", 2, None, seed, **{**PROTO_B, **Q_RECIPE, "epochs": ep}))
            out.append(_pub("XN5", f"alres1_E{ep}", "cifar10", "alres", 1, None, seed, **{**PROTO_B, **Q_RECIPE, "epochs": ep}))
        out.append(_pub("XN5", "pls1_E200", "cifar10", "pls", 1, None, seed, **{**PROTO_B, **Q_RECIPE, "epochs": 200}))
    return out


Q_STAGES["XN5"] = stage_XN5


# ------------------------------------------------------------------------------------------------ XW: benchmark multi-dataset (README 30.46; dikunci SEBELUM data)
# Resep R0 PERSIS seperti XT (PROTO_B + Q_RECIPE: SGD Nesterov lr 0,4, wd 5e-4, batch 256, pemanasan 15 % + kosinus, bf16, channels_last, CUDA graph, bobot epoch terakhir, RTX 5060 kosong), tanpa penyetelan per dataset.
XW_DATASETS = ("bloodmnist", "eurosat", "gtsrb", "mnist", "kmnist", "fmnist", "cifar100", "svhn")      # kecil dulu: dataset lengkap lebih awal; CIFAR-10 = XT dan XN; Tiny-ImageNet = XD
XW_NOFLIP = ("mnist", "kmnist", "svhn", "gtsrb", "organsmnist", "organcmnist")      # flip horizontal mengubah makna angka, huruf dan rambu: aug "crop" (hanya crop acak, padding refleksi 4)
XW_CAP = {"cifar100": Q1_C100_CAP, "tin32": 133272, "tin64": 133272}                    # CIFAR-100: anggaran yang sama dengan ablasi XA (129.060); selain itu 117.450; tin64 = mesmo orcamento de tin32 (200 classes)
XW_CORE = (("resnettiny", "resnettiny", None, (1, 1, 1)), ("repnet", "repnet", None, None), ("pls1", "pls", 1, None), ("pls12", "pls", 12, None),
           ("resnet8", "cifarresnet", 8, None), ("mbv3small", "mbv3small", 0.2, None))
XW_DWISE = (("mbv2", "mbv2", None, None), ("shufflenetv2", "shufflenetv2", None, None), ("ghostnet", "ghostnet", None, None))


def xw_cap(ds: str) -> int:
    return XW_CAP.get(ds, Q1_CAP)


def xw_fit(model: str, blocks, ds: str):
    """Ukuran terbesar keluarga yang dapat diskalakan dengan parameter inferensi <= anggaran dataset, dihitung dengan saluran masukan dan jumlah kelas dataset itu."""
    from common import IN_CH, NUM_CLASSES
    from models import build, deploy_params
    best = None
    for c in range(3, 400):
        try:
            p = deploy_params(build(model, IN_CH[ds], NUM_CLASSES[ds], c, blocks))
        except Exception:  # noqa: BLE001
            continue
        if p <= xw_cap(ds):
            best = c
        else:
            break
    return best


def xw_cfg(stage, ds, tag, model, size, blocks, seed, ep) -> Cfg:
    aug = "crop" if ds in XW_NOFLIP else "cropflip"
    return _pub(stage, f"{tag}_E{ep}", ds, model, size if size is not None else xw_fit(model, blocks, ds), blocks, seed, **{**PROTO_B, **Q_RECIPE, "epochs": ep, "aug": aug})


def stage_XW1(a, st):
    """XW1 (README 30.46): inti. 6 model (ResNet-tiny, RepNet, PLS-Net v1 dan v12, ResNet-8, MobileNetV3-small 0,2) x seed 0, 1, 2 x 50 epoch pada 8 dataset (7 baru + CIFAR-100). Dataset demi dataset (kecil dulu), seed demi seed, model bergantian."""
    return [xw_cfg("XW1", ds, tag, model, size, blocks, seed, 50) for ds in XW_DATASETS for seed in (0, 1, 2) for tag, model, size, blocks in XW_CORE]


def stage_XW1E(a, st):
    """XW1E (README 30.46): ECN b5 32/7/8 (rekonstruksi kami), seed 0 saja, 50 epoch, 8 dataset (deskriptif, n=1)."""
    return [xw_cfg("XW1E", ds, "ecn", "ecn", 32, (5, 7, 8), 0, 50) for ds in XW_DATASETS]


def stage_XW2(a, st):
    """XW2 (README 30.46): jadwal 200 epoch untuk ResNet-tiny dan PLS-Net v1, seed 0, 1, 2, 8 dataset."""
    return [xw_cfg("XW2", ds, tag, model, size, blocks, seed, 200) for ds in XW_DATASETS for seed in (0, 1, 2) for tag, model, size, blocks in XW_CORE if tag in ("resnettiny", "pls1")]


def stage_XW3(a, st):
    """XW3 (README 30.46): pembanding depthwise (MobileNetV2, ShuffleNetV2, GhostNet) seed 0, 1, 2 x 50 epoch, 8 dataset; prioritas terendah."""
    return [xw_cfg("XW3", ds, tag, model, size, blocks, seed, 50) for ds in XW_DATASETS for seed in (0, 1, 2) for tag, model, size, blocks in XW_DWISE]


Q_STAGES["XW1"] = stage_XW1
Q_STAGES["XW1E"] = stage_XW1E
Q_STAGES["XW2"] = stage_XW2
Q_STAGES["XW3"] = stage_XW3


# ------------------------------------------------------------------------------------------------ XS64 (README 30.165; DIKUNCI SEBELUM os dados): Tiny-ImageNet em 64x64 nativo, exploratorio
# Braco A: o mesmo codigo, entrada 64x64 (bloco compartilhado em 16x16). Braco B: stem de passo 2 (bloco compartilhado em 8x8, volume de ativacao de 32x32). Densas como em 32x32 (ResNet-tiny e ResNet-8), sem stem de passo 2.
# Resep R0 persis seperti XW (PROTO_B + Q_RECIPE, 50 epoch), orcamento 133.272 par. (200 classes), seed 0 (fase 1, 1 seed), aug cropflip.
XS64_ARMS = (("pls2028A", "pls", 2028, None), ("pls2002A", "pls", 2002, None), ("pls2028B", "pls", 3028, None), ("pls2002B", "pls", 3002, None),
             ("resnettiny", "resnettiny", None, (1, 1, 1)), ("resnet8", "cifarresnet", 8, None))


def stage_XS64A(a, st):
    """XS64A (README 30.165): fase 1, 6 redes x seed 0 x 50 epocas em tin64, resep R0; exploratorio, sem selecao pelo teste."""
    return [xw_cfg("XS64A", "tin64", tag, model, size, blocks, 0, 50) for tag, model, size, blocks in XS64_ARMS]


Q_STAGES["XS64A"] = stage_XS64A


# ------------------------------------------------------------------------------------------------ Programa de penguatan (README 30.48; dikunci SEBELUM data): XW4, XP, XC, XS, XK, XQ
def stage_XW4(a, st):
    """XW4 (README 30.48): controles do PLS-Net em todos os datasets: ResNet denso ALINHADO (16, 32, 80; 'alres' 1) e PLS-Net v2 (sem repeticao), 3 seeds x 50 epocas x 8 datasets = 48 run."""
    return [xw_cfg("XW4", ds, tag, model, size, None, seed, 50) for ds in XW_DATASETS for seed in (0, 1, 2) for tag, model, size in (("alres1", "alres", 1), ("pls2", "pls", 2))]


def stage_XP(a, st):
    """XP (README 30.48): ablacao de POSICAO da repeticao (CIFAR-10, RTX 5060, R0; variantes 21 a 24 = P0, P32, P16, P8 com os mesmos parametros e larguras), seeds 0, 1, 2 x 50 e 200 epocas = 24 run."""
    return [_pub("XP", f"pls{v}_E{ep}", "cifar10", "pls", v, None, seed, **{**PROTO_B, **Q_RECIPE, "epochs": ep}) for seed in (0, 1, 2) for ep in (50, 200) for v in (21, 22, 23, 24)]


def stage_XC(a, st):
    """XC (README 30.48): replicacao CONFIRMATORIA em CIFAR-10 com seeds NOVAS 3 a 7: ResNet-tiny e PLS-Net v1, 50 e 200 epocas, R0 = 20 run."""
    rt = xt_size("resnettiny", (1, 1, 1))
    out = []
    for seed in (3, 4, 5, 6, 7):
        for ep in (50, 200):
            out.append(_pub("XC", f"resnettiny_E{ep}", "cifar10", "resnettiny", rt, (1, 1, 1), seed, **{**PROTO_B, **Q_RECIPE, "epochs": ep}))
            out.append(_pub("XC", f"pls1_E{ep}", "cifar10", "pls", 1, None, seed, **{**PROTO_B, **Q_RECIPE, "epochs": ep}))
    return out


XS_SETTINGS = ((0.2, 5e-4), (0.8, 5e-4), (0.4, 2.5e-4), (0.4, 1e-3))


def stage_XS(a, st):
    """XS (README 30.48): sensibilidade a lr e wd (CIFAR-10, 50 epocas, ResNet-tiny e PLS-Net v1, seeds 0 a 2): (lr, wd) = (0,2; 5e-4), (0,8; 5e-4), (0,4; 2,5e-4), (0,4; 1e-3) = 24 run; o ponto base (0,4; 5e-4) vem de XT e XN2."""
    rt = xt_size("resnettiny", (1, 1, 1))
    out = []
    for seed in (0, 1, 2):
        for lr, wd in XS_SETTINGS:
            kw = {**PROTO_B, **Q_RECIPE, "epochs": 50, "lr": lr, "wd": wd}
            out.append(_pub("XS", f"resnettiny_lr{lr}_wd{wd}", "cifar10", "resnettiny", rt, (1, 1, 1), seed, **kw))
            out.append(_pub("XS", f"pls1_lr{lr}_wd{wd}", "cifar10", "pls", 1, None, seed, **kw))
    return out


def stage_XK(a, st):
    """XK (README 30.48): receita final (KD do ResNet-18 de 150 epocas + CutMix + 50.000 imagens, 200 epocas, modo eager) em CIFAR-10 para ResNet-tiny e PLS-Net v1, seeds 0, 1, 2 = 6 run."""
    rt = xt_size("resnettiny", (1, 1, 1))
    out = []
    for seed in (0, 1, 2):
        out.append(_c10_pipeline("XK", "resnettiny_KD150_cutmix_50k", "resnettiny", rt, (1, 1, 1), seed, save=(seed == 0)))
        out.append(_c10_pipeline("XK", "pls1_KD150_cutmix_50k", "pls", 1, None, seed, save=(seed == 0)))
    return out


Q_STAGES["XW4"] = stage_XW4
Q_STAGES["XP"] = stage_XP
Q_STAGES["XC"] = stage_XC
Q_STAGES["XS"] = stage_XS
Q_STAGES["XK"] = stage_XK


def stage_XF(a, st):
    """XF (README 30.50; GTX 1650): replicacao do PLS-Net na segunda GPU (Turing, SEM tensor core): protocolo G (fp32, NCHW, CUDA graph, 200 epocas, batch 256, lr 0,4, wd 5e-4), CIFAR-10, seeds 0, 1, 2:
    PLS-Net v1, PLS-Net v2 (sem repeticao) e ResNet denso alinhado (16, 32, 80; 'alres' 1) = 9 run; comparadores ResNet-tiny e RepNet de G1 e QB (n=3). Seed demi seed."""
    return [_g_cfg("XF", f"{tag}_c117450", "cifar10", model, size, None, seed) for seed in (0, 1, 2) for tag, model, size in (("pls1", "pls", 1), ("pls2", "pls", 2), ("alres1", "alres", 1))]


Q_STAGES["XF"] = stage_XF
Q_STAGES["XQ"] = lambda a, st: []      # pseudo-tahap (README 30.48): varredura de alinhamento de largura (measure_alignment.py), bukan pelatihan

# ------------------------------------------------------------------------------------------------ XI: estudo de MELHORIA do PLS-Net (README 30.55; protocolo, regras K16 a K20 e previsoes DIRIGIDOS e GRAVADOS antes dos dados)
# XI1: triagem de 12 variantes novas (models_extra 31 a 42) + v1 de referencia, CIFAR-10, R0, 25 epocas, seeds 0 e 1; selecao SO pela acuracia de VALIDACAO (regra em _xi_select). XI2: confirmacao da variante selecionada com seeds NOVAS 3 a 7
# (50 e 200 epocas), contra v1 e ResNet-tiny de XC (mesmas seeds). XI3: benchmark de 9 datasets (seeds 0, 1, 2; 50 epocas) da variante selecionada, so se K16 nao for "nao confirmada".
XI_VARS = tuple(range(31, 43))
XI_LIMIAR_VAL = 0.30      # a variante selecionada precisa superar a v1 em >= 0,30 ponto de acuracia de validacao (media de 2 seeds)
XI_MAX_TEMPO = 1.35       # e custar no maximo 1,35 vez o tempo por epoca (mediana) da v1 no mesmo estagio
XI_SEEDS_CONF = (3, 4, 5, 6, 7)


def _xi_rows(stage):
    f = RESULTS / f"runs_{stage}_w0.jsonl"
    return [json.loads(line) for line in open(f, encoding="utf-8") if line.strip()] if f.exists() else []


def _xi_select():
    """Regra de selecao do XI (README 30.55), so VALIDACAO: entre as variantes 31 a 42 com os dois seeds concluidos, parametros <= 117.450 e tempo por epoca <= 1,35 x o da v1 (mesmo estagio), escolher a de maior
    acuracia de validacao media (empate: id menor); so vale se superar a v1 em >= 0,30 ponto. Escreve results/public/xi_selecao.json (tabela completa) e devolve {'sel': id ou None, ...}."""
    import statistics as stt
    by = {}
    for r in _xi_rows("XI1"):
        if r["tag"].endswith("_E25"):
            by.setdefault(int(r["size"]), []).append(r)
    tab = {}
    for v, rs in by.items():
        if len({r["seed"] for r in rs}) < 2:
            continue
        tab[v] = dict(val=stt.mean(r["val_acc"] for r in rs), ept=stt.mean(r["epoch_time_median_s"] for r in rs), params=rs[0]["params_deploy"], n=len(rs))
    sel = None
    if 1 in tab:
        base = tab[1]
        elig = {v: x for v, x in tab.items() if v in XI_VARS and x["params"] <= Q1_CAP and x["ept"] <= XI_MAX_TEMPO * base["ept"]}
        if elig:
            v, x = sorted(elig.items(), key=lambda kv: (-kv[1]["val"], kv[0]))[0]
            if x["val"] - base["val"] >= XI_LIMIAR_VAL:
                sel = v
    res = {"sel": sel, "limiar_val": XI_LIMIAR_VAL, "max_tempo": XI_MAX_TEMPO,
           "tabela": {str(v): {**x, "d_val": (x["val"] - tab[1]["val"]) if 1 in tab else None, "razao_tempo": (x["ept"] / tab[1]["ept"]) if 1 in tab else None} for v, x in sorted(tab.items())}}
    try:
        out = RESULTS / "public" / "xi_selecao.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass
    return res


def _xi_welch(a, b):
    import math
    import statistics as stt
    from scipy import stats
    na, nb = len(a), len(b)
    va, vb = stt.variance(a), stt.variance(b)
    se = math.sqrt(va / na + vb / nb)
    d = stt.mean(a) - stt.mean(b)
    df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1)) if se > 0 else na + nb - 2
    tq = stats.t.ppf(0.975, df)
    return d, d - tq * se, d + tq * se


def _xi_k16(s):
    """K16 (README 30.55): variante s (XI2) menos v1 (XC), seeds 3 a 7, em 50 e 200 epocas: diferenca de acuracia de teste com intervalo de Welch 95 % e razao de tempo."""
    import statistics as stt
    x2, xc = _xi_rows("XI2"), _xi_rows("XC")
    out = {}
    for ep in (50, 200):
        A = [r for r in x2 if r["tag"] == f"pls{s}_E{ep}" and r["seed"] in XI_SEEDS_CONF]
        B = [r for r in xc if r["tag"] == f"pls1_E{ep}" and r["seed"] in XI_SEEDS_CONF]
        if len(A) >= 3 and len(B) >= 3:
            d, lo, hi = _xi_welch([r["test_acc"] for r in A], [r["test_acc"] for r in B])
            out[ep] = dict(d=d, lo=lo, hi=hi, tr=stt.mean(r["train_time_s"] for r in A) / stt.mean(r["train_time_s"] for r in B))
    return out


def stage_XI1(a, st):
    """XI1 (README 30.55): triagem (CIFAR-10, R0 como XT e XN1, 25 epocas, seeds 0 e 1): v1 de referencia + variantes 31 a 42. Selecao SO por validacao (_xi_select). 26 run."""
    return [_pub("XI1", f"pls{v}_E25", "cifar10", "pls", v, None, seed, **{**PROTO_B, **Q_RECIPE, "epochs": 25}) for seed in (0, 1) for v in (1,) + XI_VARS]


def stage_XI2(a, st):
    """XI2 (README 30.55): confirmacao da variante selecionada por _xi_select, seeds NOVAS 3 a 7 x 50 e 200 epocas (10 run); sem selecao, nenhuma run."""
    s = _xi_select()["sel"]
    if s is None:
        return []
    return [_pub("XI2", f"pls{s}_E{ep}", "cifar10", "pls", s, None, seed, **{**PROTO_B, **Q_RECIPE, "epochs": ep}) for seed in XI_SEEDS_CONF for ep in (50, 200)]


def stage_XI3(a, st):
    """XI3 (README 30.55): benchmark da variante selecionada: CIFAR-10 (seeds 0 a 2) e os 8 datasets de XW (seeds 0 a 2), 50 epocas = 27 run; so se existe selecao e K16 NAO e 'nao confirmada' (limite inferior > 0 em pelo menos um comprimento)."""
    s = _xi_select()["sel"]
    if s is None:
        return []
    k16 = _xi_k16(s)
    if not any(v["lo"] > 0 for v in k16.values()):
        return []
    out = [_pub("XI3", f"pls{s}_E50", "cifar10", "pls", s, None, seed, **{**PROTO_B, **Q_RECIPE, "epochs": 50}) for seed in (0, 1, 2)]
    out += [xw_cfg("XI3", ds, f"pls{s}", "pls", s, None, seed, 50) for ds in XW_DATASETS for seed in (0, 1, 2)]
    return out


Q_STAGES["XI1"] = stage_XI1
Q_STAGES["XI2"] = stage_XI2
Q_STAGES["XI3"] = stage_XI3


# ------------------------------------------------------------------------------------------------ XD2 e XJ: PLS-Net no Tiny-ImageNet e segunda rodada de MELHORIA (README 30.71; protocolo, regras K21 a K25 e previsoes GRAVADOS antes dos dados)
# XD2: PLS-Net v55 (larguras 16, 48, 48; 106.280 par. em 200 classes; escolha SO por encaixe no teto, sem olhar acuracia) em tin32, R0 como XD, 200 epocas, seeds 0, 1, 2 (3 run).
# XJ1: triagem (CIFAR-10, R0 como XT e XN1, 25 epocas, seeds 0, 1, 2): v1 de referencia + variantes 51 a 55; selecao SO por acuracia de VALIDACAO (_xj_select). XJ2: confirmacao da variante selecionada com seeds NOVAS 3 a 7
# (50 e 200 epocas) contra v1 e ResNet-tiny de XC. XJ3: benchmark de 9 datasets (seeds 0, 1, 2; 50 epocas), so se K21 nao for "nao confirmada".
XJ_VARS = (51, 52, 53, 54, 55)
XJ_LIMIAR_VAL = 0.30      # a variante selecionada precisa superar a v1 em >= 0,30 ponto de acuracia de validacao (media de 3 seeds)
XJ_MAX_TEMPO = 1.30       # custar no maximo 1,30 vez o tempo por epoca (mediana) da v1 no mesmo estagio
XJ_MAX_MACS = 1.15        # e no maximo 1,15 vez os MACs de inferencia da v1 (acuracia por custo de inferencia nao pode piorar)
XJ_SEEDS_CONF = (3, 4, 5, 6, 7)


def stage_XD2(a, st):
    """XD2 (README 30.71): PLS-Net v55 em Tiny-ImageNet 32x32, protocolo XD persis (PROTO_B, R0, 200 epocas, RTX 5060), seeds 0, 1, 2."""
    return [_pub("XD2", "pls55", "tin32", "pls", 55, None, seed, **PROTO_B, **Q_RECIPE) for seed in (0, 1, 2)]


def _xj_select():
    """Regra de selecao do XJ (README 30.71), so VALIDACAO: entre as variantes 51 a 55 com os tres seeds concluidos, parametros <= 117.450, tempo por epoca <= 1,30 x o da v1 (mesmo estagio) e MACs <= 1,15 x o da v1, escolher a de
    maior acuracia de validacao media (empate: id menor); so vale se superar a v1 em >= 0,30 ponto. Escreve results/public/xj_selecao.json (tabela completa) e devolve {'sel': id ou None, ...}."""
    import statistics as stt
    by = {}
    for r in _xi_rows("XJ1"):
        if r["tag"].endswith("_E25"):
            by.setdefault(int(r["size"]), []).append(r)
    tab = {}
    for v, rs in by.items():
        if len({r["seed"] for r in rs}) < 3:
            continue
        tab[v] = dict(val=stt.mean(r["val_acc"] for r in rs), ept=stt.mean(r["epoch_time_median_s"] for r in rs), params=rs[0]["params_deploy"], macs=rs[0]["macs"], n=len(rs))
    sel = None
    if 1 in tab:
        base = tab[1]
        elig = {v: x for v, x in tab.items() if v in XJ_VARS and x["params"] <= Q1_CAP and x["ept"] <= XJ_MAX_TEMPO * base["ept"] and x["macs"] <= XJ_MAX_MACS * base["macs"]}
        if elig:
            v, x = sorted(elig.items(), key=lambda kv: (-kv[1]["val"], kv[0]))[0]
            if x["val"] - base["val"] >= XJ_LIMIAR_VAL:
                sel = v
    res = {"sel": sel, "limiar_val": XJ_LIMIAR_VAL, "max_tempo": XJ_MAX_TEMPO, "max_macs": XJ_MAX_MACS,
           "tabela": {str(v): {**x, "d_val": (x["val"] - tab[1]["val"]) if 1 in tab else None, "razao_tempo": (x["ept"] / tab[1]["ept"]) if 1 in tab else None, "razao_macs": (x["macs"] / tab[1]["macs"]) if 1 in tab else None} for v, x in sorted(tab.items())}}
    try:
        out = RESULTS / "public" / "xj_selecao.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass
    return res


def _xj_k21(s):
    """K21 (README 30.71): variante s (XJ2) menos v1 (XC), seeds 3 a 7, em 50 e 200 epocas: diferenca de acuracia de teste com intervalo de Welch 95 % e razao de tempo."""
    import statistics as stt
    x2, xc = _xi_rows("XJ2"), _xi_rows("XC")
    out = {}
    for ep in (50, 200):
        A = [r for r in x2 if r["tag"] == f"pls{s}_E{ep}" and r["seed"] in XJ_SEEDS_CONF]
        B = [r for r in xc if r["tag"] == f"pls1_E{ep}" and r["seed"] in XJ_SEEDS_CONF]
        if len(A) >= 3 and len(B) >= 3:
            d, lo, hi = _xi_welch([r["test_acc"] for r in A], [r["test_acc"] for r in B])
            out[ep] = dict(d=d, lo=lo, hi=hi, tr=stt.mean(r["train_time_s"] for r in A) / stt.mean(r["train_time_s"] for r in B))
    return out


def stage_XJ1(a, st):
    """XJ1 (README 30.71): triagem (CIFAR-10, R0, 25 epocas, seeds 0, 1, 2): v1 + variantes 51 a 55. Selecao SO por validacao (_xj_select). 18 run."""
    return [_pub("XJ1", f"pls{v}_E25", "cifar10", "pls", v, None, seed, **{**PROTO_B, **Q_RECIPE, "epochs": 25}) for seed in (0, 1, 2) for v in (1,) + XJ_VARS]


def stage_XJ2(a, st):
    """XJ2 (README 30.71): confirmacao da variante selecionada por _xj_select, seeds NOVAS 3 a 7 x 50 e 200 epocas (10 run); sem selecao, nenhuma run."""
    s = _xj_select()["sel"]
    if s is None:
        return []
    return [_pub("XJ2", f"pls{s}_E{ep}", "cifar10", "pls", s, None, seed, **{**PROTO_B, **Q_RECIPE, "epochs": ep}) for seed in XJ_SEEDS_CONF for ep in (50, 200)]


def stage_XJ3(a, st):
    """XJ3 (README 30.71): benchmark da variante selecionada: CIFAR-10 (seeds 0 a 2) e os 8 datasets de XW (seeds 0 a 2), 50 epocas = 27 run; so se existe selecao e K21 NAO e 'nao confirmada' (limite inferior > 0 em pelo menos um comprimento)."""
    s = _xj_select()["sel"]
    if s is None:
        return []
    k21 = _xj_k21(s)
    if not any(v["lo"] > 0 for v in k21.values()):
        return []
    out = [_pub("XJ3", f"pls{s}_E50", "cifar10", "pls", s, None, seed, **{**PROTO_B, **Q_RECIPE, "epochs": 50}) for seed in (0, 1, 2)]
    out += [xw_cfg("XJ3", ds, f"pls{s}", "pls", s, None, seed, 50) for ds in XW_DATASETS for seed in (0, 1, 2)]
    return out


Q_STAGES["XD2"] = stage_XD2
Q_STAGES["XJ1"] = stage_XJ1
Q_STAGES["XJ2"] = stage_XJ2
Q_STAGES["XJ3"] = stage_XJ3


# ------------------------------------------------------------------------------------------------ XU: PLS-Net 'nano' (~5 mil parametros; README 30.85; protocolo e previsoes gravados ANTES dos dados)
XU_VARS = (61, 62, 63, 64, 65, 66, 67, 68)
XU_CAP = 5250                      # = Q_CAPS["S5"]: slot de 5 mil parametros de inferencia (nominal + 5 %)
XU_SEEDS_CONF = (3, 4, 5)          # seeds NOVAS para a confirmacao
XU_EMPATE = 0.10                   # variantes a menos de 0,10 ponto de validacao da melhor empatam; vence a de menor tempo por epoca


def _xu_select():
    """Regra de selecao do XU (README 30.85), so VALIDACAO: entre as variantes 61 a 68 com os tres seeds de XU1 (50 epocas) concluidos e parametros de inferencia <= 5.250, escolher a de maior acuracia de validacao media;
    variantes a menos de 0,10 ponto da melhor empatam e vence a de menor tempo por epoca (mediana). Escreve results/public/xu_selecao.json e devolve {'sel': id ou None, ...}."""
    import statistics as stt
    by = {}
    for r in _xi_rows("XU1"):
        by.setdefault(int(r["size"]), []).append(r)
    tab = {}
    for v, rs in by.items():
        if len({r["seed"] for r in rs}) < 3:
            continue
        tab[v] = dict(val=stt.mean(r["val_acc"] for r in rs), ept=stt.mean(r["epoch_time_median_s"] for r in rs), params=rs[0]["params_deploy"], macs=rs[0]["macs"], n=len(rs))
    elig = {v: x for v, x in tab.items() if v in XU_VARS and x["params"] <= XU_CAP}
    sel = None
    if elig:
        top = max(x["val"] for x in elig.values())
        sel = sorted((x["ept"], v) for v, x in elig.items() if top - x["val"] < XU_EMPATE)[0][1]
    res = {"sel": sel, "cap": XU_CAP, "empate": XU_EMPATE, "tabela": {str(v): x for v, x in sorted(tab.items())}}
    try:
        out = RESULTS / "public" / "xu_selecao.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass
    return res


def stage_XU1(a, st):
    """XU1 (README 30.85): triagem (CIFAR-10, R0 com CUDA graph, 50 epocas, seeds 0, 1, 2) das variantes 61 a 68 no slot de 5 mil parametros; selecao SO por validacao (_xu_select). 24 run."""
    return [_pub("XU1", f"pls{v}_E50", "cifar10", "pls", v, None, seed, **{**PROTO_B, **Q_RECIPE, "epochs": 50}) for seed in (0, 1, 2) for v in XU_VARS]


def stage_XU2(a, st):
    """XU2 (README 30.85): confirmacao da variante selecionada, seeds NOVAS 3, 4 e 5, 200 epocas (3 run); sem selecao, nenhuma run."""
    s = _xu_select()["sel"]
    if s is None:
        return []
    return [_pub("XU2", f"pls{s}_E200", "cifar10", "pls", s, None, seed, **{**PROTO_B, **Q_RECIPE, "epochs": 200}) for seed in XU_SEEDS_CONF]


def stage_XU3(a, st):
    """XU3 (README 30.85): pembanding padat no mesmo slot e no MESMO estado da maquina: ResNet-tiny e RepNet no slot S5 (ukuran terbesar <= 5.250 par.), 200 epocas, seeds 0, 1, 2 (6 run). ECN S5 vem de Q1a_S5 e Q1b_S5 (3 seeds)."""
    return [_q_cfg("XU3", fam, "S5", seed) for seed in (0, 1, 2) for fam in ("resnettiny", "repnet")]


Q_STAGES["XU1"] = stage_XU1
Q_STAGES["XU2"] = stage_XU2
Q_STAGES["XU3"] = stage_XU3


# ------------------------------------------------------------------------------------------------ XV: classes de peso (README 30.89; protocolo e previsoes V1 a V13 gravados ANTES dos dados)
XV_IDS = {"S10": tuple(range(1001, 1021)), "S15": tuple(range(1101, 1121)), "big": tuple(range(1201, 1212))}
XV_CAP = {"S10": 10500, "S15": 15750, "big": 467200}      # S10 e S15 = Q_CAPS; big = 444.900 (ECN b6 64/3/4) + 5 %
XV_STAGE = {"S10": "XV1", "S15": "XV2", "big": "XV5"}
XV_SEEDS_CONF = (3, 4, 5)
XV_EMPATE = 0.10


def _xv_select(slot):
    """Selecao do XV (README 30.89), so VALIDACAO: entre as variantes da classe com todos os seeds da triagem concluidos (3 em S10/S15, 2 em big) e parametros de inferencia <= teto da classe, a de maior acuracia de validacao media;
    variantes a menos de 0,10 ponto da melhor empatam e vence a de menor tempo por epoca (mediana). Escreve results/public/xv_selecao_<slot>.json e devolve {'sel': id ou None, ...}."""
    import statistics as stt
    need = 2 if slot == "big" else 3
    by = {}
    for r in _xi_rows(XV_STAGE[slot]):
        by.setdefault(int(r["size"]), []).append(r)
    tab = {}
    for v, rs in by.items():
        if len({r["seed"] for r in rs}) < need:
            continue
        tab[v] = dict(val=stt.mean(r["val_acc"] for r in rs), ept=stt.mean(r["epoch_time_median_s"] for r in rs), params=rs[0]["params_deploy"], macs=rs[0]["macs"], n=len(rs))
    elig = {v: x for v, x in tab.items() if v in XV_IDS[slot] and x["params"] <= XV_CAP[slot]}
    sel = None
    if elig:
        top = max(x["val"] for x in elig.values())
        sel = sorted((x["ept"], v) for v, x in elig.items() if top - x["val"] < XV_EMPATE)[0][1]
    res = {"slot": slot, "sel": sel, "cap": XV_CAP[slot], "empate": XV_EMPATE, "tabela": {str(v): x for v, x in sorted(tab.items())}}
    try:
        out = RESULTS / "public" / f"xv_selecao_{slot}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass
    return res


def _xv_screen(slot, dataset, epochs, seeds):
    return [_pub(XV_STAGE[slot], f"pls{v}_E{epochs}", dataset, "pls", v, None, seed, **{**PROTO_B, **Q_RECIPE, "epochs": epochs}) for seed in seeds for v in XV_IDS[slot]]


def stage_XV1(a, st):
    """XV1 (README 30.89): triagem da classe de 10 mil parametros (CIFAR-10, R0, 50 epocas, seeds 0, 1, 2): 20 variantes. Selecao SO por validacao (_xv_select). 60 run."""
    return _xv_screen("S10", "cifar10", 50, (0, 1, 2))


def stage_XV2(a, st):
    """XV2 (README 30.89): triagem da classe de 15 mil parametros (CIFAR-10, R0, 50 epocas, seeds 0, 1, 2): 20 variantes. 60 run."""
    return _xv_screen("S15", "cifar10", 50, (0, 1, 2))


def stage_XV3(a, st):
    """XV3 (README 30.89): confirmacao das variantes selecionadas em S10 e S15, seeds NOVAS 3, 4, 5, 200 epocas (ate 6 run); sem selecao, nenhuma run para a classe."""
    out = []
    for slot in ("S10", "S15"):
        s = _xv_select(slot)["sel"]
        if s is not None:
            out += [_pub("XV3", f"pls{s}_{slot}_E200", "cifar10", "pls", s, None, seed, **{**PROTO_B, **Q_RECIPE, "epochs": 200}) for seed in XV_SEEDS_CONF]
    return out


def stage_XV4(a, st):
    """XV4 (README 30.89): densas nas classes S10 e S15 no MESMO estado da maquina que XV3, CIFAR-10, R0, 200 epocas, seeds 0, 1, 2: ResNet-tiny e RepNet no tamanho padrao (maior <= teto) e, so em S10, o vizinho maior
    (tamanho + 1: ResNet-tiny 11.266 e RepNet 10.540 par.), porque no tamanho padrao as densas ficam abaixo do teto (7.900 e 7.390). 18 run."""
    out = []
    for seed in (0, 1, 2):
        for slot in ("S10", "S15"):
            for fam in ("resnettiny", "repnet"):
                out.append(_q_cfg("XV4", fam, slot, seed))
        for fam in ("resnettiny", "repnet"):
            model, blocks, _ = Q_FAM[fam]
            out.append(_pub("XV4", f"{fam}_S10up", "cifar10", model, q_size(fam, "S10") + 1, blocks, seed, **PROTO_B, **Q_RECIPE))
    return out


def stage_XV5(a, st):
    """XV5 (README 30.89): triagem da classe de 445 mil parametros (CIFAR-100, R0, 50 epocas, seeds 0 e 1): 11 variantes (1201 a 1210 amostradas e 1211 = v1 com larguras x2). Selecao SO por validacao. 22 run."""
    return _xv_screen("big", "cifar100", 50, (0, 1))


def stage_XV6(a, st):
    """XV6 (README 30.89): confirmacao da variante selecionada em 'big' em CIFAR-100, 200 epocas, seeds NOVAS 3, 4, 5: R0 (sem receita; com CUDA graph) e receita final (KD do ResNet-18 de 150 epocas + CutMix + 50.000 imagens, eager) = 6 run."""
    s = _xv_select("big")["sel"]
    if s is None:
        return []
    out = [_pub("XV6", f"pls{s}_R0_E200", "cifar100", "pls", s, None, seed, **{**PROTO_B, **Q_RECIPE, "epochs": 200}) for seed in XV_SEEDS_CONF]
    out += [_c100_pipeline("XV6", f"pls{s}_KD150_cutmix_50k", "pls", s, None, None, seed, save=False) for seed in XV_SEEDS_CONF]
    return out


def stage_XV7(a, st):
    """XV7 (README 30.89, EXPLORATORIO, 1 seed): ECN b5 32/7/8 (108.762 par.) com a receita final em CIFAR-10 (seed 0), para saber se a receita sobe o ECN na classe de 117 mil (PLS-Net v1 com a receita: 91,66; ECN R0 nesta GPU: 91,84, 1 seed)."""
    return [_c10_pipeline("XV7", "ecn_b5_32_78_KD150_cutmix_50k", "ecn", 32, (5, 7, 8), 0, save=False)]


for _n, _f in (("XV1", stage_XV1), ("XV2", stage_XV2), ("XV3", stage_XV3), ("XV4", stage_XV4), ("XV5", stage_XV5), ("XV6", stage_XV6), ("XV7", stage_XV7)):
    Q_STAGES[_n] = _f


# ------------------------------------------------------------------------------------------------ XZ: exploracao ampla do PLS-Net (README 30.93; protocolo, regras e previsoes Z1 a Z12 gravados ANTES dos dados)
# A maquina e escolhida por HARNESS_GPU: "5060" (padrao; R0 com bf16) ou "1650" (GTX; fp32, NCHW, CUDA graph, eval_bs 250; grupo de hardware SEPARADO, nunca misturado com a 5060). Cada maquina usa SO os seus proprios resultados.
import os as _os

XZ_GPU = _os.environ.get("HARNESS_GPU", "5060")
XZ_V117 = tuple(range(2001, 2037))
XZ_V5K = tuple(range(2101, 2121))
XZ_SCREEN_EP = 25
XZ_SEEDS_CONF = (3, 4, 5)
XZ_GATE = 0.30            # a variante selecionada precisa superar a referencia (v1 em 117 mil; v65 em 5 mil) em >= 0,30 ponto de validacao media
XZ_TEMPO_A, XZ_TEMPO_B = 2.0, 1.15       # selecao A: tempo por epoca <= 2,0 x o da v1; selecao B: <= 1,15 x o da v1
XZ_EMPATE = 0.10


def _xz_cfg(stage, tag, dataset, model, size, blocks, seed, epochs, **extra):
    kw = {**PROTO_B, **(G_RECIPE if XZ_GPU == "1650" else Q_RECIPE), "epochs": epochs, **extra}
    return _pub(stage, tag, dataset, model, size, blocks, seed, **kw)


def _xz_table(stage, ids, need=3):
    import statistics as stt
    by = {}
    for r in _xi_rows(stage):
        by.setdefault(int(r["size"]), []).append(r)
    tab = {}
    for v, rs in by.items():
        if v in ids and len({r["seed"] for r in rs}) >= need:
            tab[v] = dict(val=stt.mean(r["val_acc"] for r in rs), ept=stt.mean(r["epoch_time_median_s"] for r in rs), params=rs[0]["params_deploy"], macs=rs[0]["macs"], n=len(rs))
    return tab


def _xz_pick(tab, cap, ref, lim_tempo, ref_ept):
    """Variante de maior validacao com parametros <= cap, tempo por epoca <= lim_tempo x ref_ept e validacao >= ref + XZ_GATE; empate (< 0,10 do melhor): menor tempo por epoca."""
    elig = {v: x for v, x in tab.items() if x["params"] <= cap and (lim_tempo is None or x["ept"] <= lim_tempo * ref_ept) and x["val"] >= ref + XZ_GATE}
    if not elig:
        return None
    top = max(x["val"] for x in elig.values())
    return sorted((x["ept"], v) for v, x in elig.items() if top - x["val"] < XZ_EMPATE)[0][1]


def _xz_select(slot):
    """Selecao do XZ, SO validacao. 117: referencia v1 (id 1, mesmo estagio XZ1); devolve selA (tempo <= 2,0 x v1) e selB (<= 1,15 x v1). 5k: referencia v65 (XZ5); devolve sel (sem limite de tempo).
    Escreve results/public/xz_selecao_<slot>_<GPU>.json."""
    if slot == "117":
        tab = _xz_table("XZ1", XZ_V117 + (1,))
        res = {"slot": slot, "gpu": XZ_GPU, "selA": None, "selB": None, "tabela": {str(v): x for v, x in sorted(tab.items())}}
        if 1 in tab:
            ref, ept = tab[1]["val"], tab[1]["ept"]
            res["selA"] = _xz_pick({v: x for v, x in tab.items() if v != 1}, 117450, ref, XZ_TEMPO_A, ept)
            res["selB"] = _xz_pick({v: x for v, x in tab.items() if v != 1}, 117450, ref, XZ_TEMPO_B, ept)
    else:
        tab = _xz_table("XZ5", XZ_V5K + (65,))
        res = {"slot": slot, "gpu": XZ_GPU, "sel": None, "tabela": {str(v): x for v, x in sorted(tab.items())}}
        if 65 in tab:
            res["sel"] = _xz_pick({v: x for v, x in tab.items() if v != 65}, 5250, tab[65]["val"], None, tab[65]["ept"])
    try:
        out = RESULTS / "public" / f"xz_selecao_{slot}_{XZ_GPU}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass
    return res


def stage_XZ1(a, st):
    """XZ1 (README 30.93): triagem 117 mil (CIFAR-10, R0, 25 epocas, seeds 0, 1, 2): 36 desenhos amostrados (2001 a 2036) + v1 de referencia. 111 run. Selecao SO por validacao (_xz_select('117'))."""
    return [_xz_cfg("XZ1", f"pls{v}_E{XZ_SCREEN_EP}", "cifar10", "pls", v, None, seed, XZ_SCREEN_EP) for seed in (0, 1, 2) for v in (1,) + XZ_V117]


def stage_XZ2(a, st):
    """XZ2 (README 30.93): confirmacao das selecoes A e B (as distintas) em 117 mil, seeds NOVAS 3, 4, 5, 200 epocas (ate 6 run); sem selecao, nenhuma run."""
    s = _xz_select("117")
    out = []
    for v in sorted({x for x in (s["selA"], s["selB"]) if x is not None}):
        out += [_xz_cfg("XZ2", f"pls{v}_E200", "cifar10", "pls", v, None, seed, 200) for seed in XZ_SEEDS_CONF]
    return out


def stage_XZ3(a, st):
    """XZ3 (README 30.93): controles no MESMO estado da maquina que XZ2, 200 epocas, seeds 3, 4, 5: v1 (nas duas maquinas); ResNet-tiny e RepNet so na 5060 (na GTX os controles de G1/QB/XF seeds 0 a 2 ja existem). 3 ou 9 run."""
    out = [_xz_cfg("XZ3", "pls1_E200", "cifar10", "pls", 1, None, seed, 200) for seed in XZ_SEEDS_CONF]
    if XZ_GPU != "1650":
        for seed in XZ_SEEDS_CONF:
            for tag, model, blocks in XT_FAMS[:2]:
                out.append(_xz_cfg("XZ3", f"{tag}_c117450_E200", "cifar10", model, xt_size(model, blocks), blocks, seed, 200))
    return out


def stage_XZ5(a, st):
    """XZ5 (README 30.93): triagem 5 mil (CIFAR-10, R0, 25 epocas, seeds 0, 1, 2): 20 desenhos amostrados (2101 a 2120) + v65 (selecionada em XU1) de referencia. 63 run."""
    return [_xz_cfg("XZ5", f"pls{v}_E{XZ_SCREEN_EP}", "cifar10", "pls", v, None, seed, XZ_SCREEN_EP) for seed in (0, 1, 2) for v in (65,) + XZ_V5K]


def stage_XZ6(a, st):
    """XZ6 (README 30.93): confirmacao em 5 mil, 200 epocas: v65 e a selecionada por _xz_select('5k') (se houver) com seeds NOVAS 3, 4, 5; e, so na GTX, ResNet-tiny e RepNet do slot S5 (seeds 0, 1, 2; na 5060 vem de XU3). Ate 15 run."""
    s = _xz_select("5k")["sel"]
    out = [_xz_cfg("XZ6", f"pls{v}_E200", "cifar10", "pls", v, None, seed, 200) for v in sorted({65} | ({s} if s is not None else set())) for seed in XZ_SEEDS_CONF]
    if XZ_GPU == "1650":
        for seed in (0, 1, 2):
            for fam in ("resnettiny", "repnet"):
                model, blocks, _ = Q_FAM[fam]
                out.append(_xz_cfg("XZ6", f"{fam}_S5_E200", "cifar10", model, q_size(fam, "S5"), blocks, seed, 200))
    return out


def stage_XZ7(a, st):
    """XZ7 (README 30.93; so GTX 1650): replicacao dos vencedores do XV (selecionados em 13/11 so por validacao na 5060: v1015 em 10 mil, v1114 em 15 mil) contra as densas da classe, 200 epocas, seeds 0, 1, 2:
    10 mil: PLS v1015, ResNet-tiny (7.900), RepNet (7.390), ResNet-tiny maior (11.266), RepNet maior (10.540); 15 mil: PLS v1114, ResNet-tiny (15.228), RepNet (14.248). 24 run."""
    out = []
    for seed in (0, 1, 2):
        out.append(_xz_cfg("XZ7", "pls1015_S10_E200", "cifar10", "pls", 1015, None, seed, 200))
        for fam in ("resnettiny", "repnet"):
            model, blocks, _ = Q_FAM[fam]
            out.append(_xz_cfg("XZ7", f"{fam}_S10_E200", "cifar10", model, q_size(fam, "S10"), blocks, seed, 200))
            out.append(_xz_cfg("XZ7", f"{fam}_S10up_E200", "cifar10", model, q_size(fam, "S10") + 1, blocks, seed, 200))
        out.append(_xz_cfg("XZ7", "pls1114_S15_E200", "cifar10", "pls", 1114, None, seed, 200))
        for fam in ("resnettiny", "repnet"):
            model, blocks, _ = Q_FAM[fam]
            out.append(_xz_cfg("XZ7", f"{fam}_S15_E200", "cifar10", model, q_size(fam, "S15"), blocks, seed, 200))
    return out


def stage_XZ8(a, st):
    """XZ8 (README 30.95): controles de 25 epocas no MESMO protocolo da triagem XZ1 (R0, CIFAR-10, seeds 0, 1, 2): os sete modelos de XT (ResNet-tiny, RepNet, ResNet-8, MobileNetV3-small, MobileNetV2, ShuffleNetV2, GhostNet; tamanho de XT, <= 117.450 par.) = 21 run, mais ECN b5 32/7/8 (seed 0, 1 run). 22 run.
    Servem para comparar candidatos e rivais na MESMA escala (validacao e tempo por epoca) na analise de dominancia (analyze_xz_pareto.py)."""
    out = []
    for seed in (0, 1, 2):
        for tag, model, blocks in XT_FAMS:
            out.append(_xz_cfg("XZ8", f"{tag}_c117450_E25", "cifar10", model, xt_size(model, blocks), blocks, seed, 25))
    out.append(_xz_cfg("XZ8", "ecn_b5_32_78_c117450_E25", "cifar10", "ecn", 32, (5, 7, 8), 0, 25))
    return out


def stage_XZ9(a, st):
    """XZ9 (README 30.95): confirmacao (seeds NOVAS 3, 4, 5; 200 epocas) dos candidatos 117 mil PROMOVIDOS pela regra de Pareto (results/public/xz_pareto_1650.json, calculada no laptop pela analise e copiada ao PC), exceto os ja confirmados em XZ2."""
    f = RESULTS / "public" / f"xz_pareto_{XZ_GPU}.json"
    if not f.exists():
        return []
    ids = json.loads(f.read_text(encoding="utf-8")).get("promovidas", [])
    done = {int(r["size"]) for r in _xi_rows("XZ2")}
    out = []
    for v in ids:
        if int(v) not in done:
            out += [_xz_cfg("XZ9", f"pls{int(v)}_E200", "cifar10", "pls", int(v), None, seed, 200) for seed in XZ_SEEDS_CONF]
    return out


def stage_XW6(a, st):
    """XW6 (README 30.97): seeds ADICIONAIS 3 a 9 (7 novos; total n = 10 por celula com as seeds 0 a 2 de XW5) de PLS-Net v1 e ResNet-tiny, 50 epocas, R0, nos 9 datasets do benchmark (CIFAR-10 + os 8 de XW) = 126 run.
    Seed por seed (resultados parciais equilibrados). Mesma regra K1/K2 de 30.46; numero de seeds FIXADO antes dos dados (sem parada opcional)."""
    out = []
    for seed in range(3, 10):
        for ds in ("cifar10",) + XW_DATASETS:
            for tag, model, size, blocks in XW_CORE:
                if tag not in ("pls1", "resnettiny"):
                    continue
                if ds == "cifar10":
                    out.append(_pub("XW6", f"{tag}_E50", "cifar10", model, size if size is not None else xt_size(model, blocks), blocks, seed, **{**PROTO_B, **Q_RECIPE, "epochs": 50}))
                else:
                    out.append(xw_cfg("XW6", ds, tag, model, size, blocks, seed, 50))
    return out


Q_STAGES["XW6"] = stage_XW6


# ------------------------------------------------------------------------------------------------ XE2 e XW7: PLS-Net contra ECN em varios datasets (README 30.101; protocolo, regra e previsoes E1 a E5 gravados ANTES dos dados)
XW7_ARMS = (2028, 2030)      # 2028 = selecao A do XZ1 na RTX 5060 (regra 30.93); 2030 = melhor validacao do XZ1 na RTX 5060 (sem limite de tempo); ambos fixados ANTES de XW7


def stage_XE2(a, st):
    """XE2 (README 30.101): ECN b5 32/7/8 seeds 1 e 2 (a seed 0 ja existe em XW1E e XT), 50 epocas, R0, nos 9 datasets (CIFAR-10 + 8 de XW) = 18 run. Mesma configuracao de XW1E/XT. Estimativa 5,1 h na RTX 5060."""
    out = []
    for seed in (1, 2):
        for ds in ("cifar10",) + XW_DATASETS:
            if ds == "cifar10":
                out.append(_pub("XE2", "ecn_E50", "cifar10", "ecn", 32, (5, 7, 8), seed, **{**PROTO_B, **Q_RECIPE, "epochs": 50}))
            else:
                out.append(xw_cfg("XE2", ds, "ecn", "ecn", 32, (5, 7, 8), seed, 50))
    return out


def stage_XW7(a, st):
    """XW7 (README 30.101): PLS-Net v2028 e v2030 (fixados antes), seeds 0 a 2, 50 epocas, R0, nos 9 datasets = 51 run (v2030 excluida em GTSRB por exceder o teto; seed por seed)."""
    out = []
    for seed in (0, 1, 2):
        for ds in ("cifar10",) + XW_DATASETS:
            for v in XW7_ARMS:
                if v == 2030 and ds == "gtsrb":
                    continue          # v2030 tem 118.211 par. com 43 classes (> teto 117.450): excluido neste dataset (README 30.101)
                if ds == "cifar10":
                    out.append(_pub("XW7", f"pls{v}_E50", "cifar10", "pls", v, None, seed, **{**PROTO_B, **Q_RECIPE, "epochs": 50}))
                else:
                    out.append(xw_cfg("XW7", ds, f"pls{v}", "pls", v, None, seed, 50))
    return out


Q_STAGES["XE2"] = stage_XE2
Q_STAGES["XW7"] = stage_XW7


# ------------------------------------------------------------------------------------------------ XY: PLS-Net "Rapido" e "Forte" (README 30.102; protocolo e previsoes Y1 a Y6 gravados ANTES dos dados)
def stage_XY1(a, st):
    """XY1 (README 30.102): PLS-Net v2028 com a receita final (KD do ResNet-18 de 150 epocas + CutMix + 50.000 imagens, 200 epocas, modo eager), CIFAR-10, seeds 0, 1, 2 = 3 run. Comparacao: v1 com a receita (XK, seeds 0 a 2: 91,66) e ECN R0 (91,84; XT) e ECN com receita (XV7)."""
    return [_c10_pipeline("XY1", "pls2028_KD150_cutmix_50k", "pls", 2028, None, seed, save=False) for seed in (0, 1, 2)]


def stage_XY2(a, st):
    """XY2 (README 30.102): variante 'Rapido' v2002 (v1 sem o bloco do estagio 1; escolhida POST HOC na triagem XZ1 por tempo por epoca) e ResNet-8 no MESMO estado da maquina, CIFAR-10, R0, 200 epocas, seeds NOVAS 3, 4, 5 = 6 run."""
    out = [_xz_cfg("XY2", "pls2002_E200", "cifar10", "pls", 2002, None, seed, 200) for seed in XZ_SEEDS_CONF]
    out += [_xz_cfg("XY2", "resnet8_c117450_E200", "cifar10", "cifarresnet", 8, None, seed, 200) for seed in XZ_SEEDS_CONF]
    return out


def stage_XY4(a, st):
    """XY4 (README 30.102): ECN b5 32/7/8 seeds 1 e 2, 200 epocas, R0, CIFAR-10 (RTX 5060; seed 0 = XT, 91,84) = 2 run (cerca de 2,8 h): torna a comparacao 'Forte' contra o ECN estatistica (n = 3)."""
    return [_pub("XY4", "ecn_b5_32_78_c117450_E200", "cifar10", "ecn", 32, (5, 7, 8), seed, **{**PROTO_B, **Q_RECIPE, "epochs": 200}) for seed in (1, 2)]


Q_STAGES["XY1"] = stage_XY1
Q_STAGES["XY2"] = stage_XY2
Q_STAGES["XY4"] = stage_XY4


# ------------------------------------------------------------------------------------------------ XH: configuracoes de treino e de arquitetura que podem reforcar o PLS-Net (README 30.104; protocolo e previsoes H1 a H8 gravados ANTES dos dados)
XH_ARQ = tuple(range(2201, 2225))
XH_TEACHER = str(RESULTS / "teachers" / "cifar10_e150.pt")
_XH_EAGER = dict(cuda_graph=False, resume_every=10)
_XH_KD = dict(kd=True, kd_alpha=0.7, kd_T=4.0, teacher=XH_TEACHER)
XH_CFG = {                                        # nome: (epocas, parametros extras sobre PROTO_B + Q_RECIPE); R0E200 (a referencia) nao tem extras
    "R0E200": (200, {}),
    "R0E400": (400, {}),                          # R0 com o dobro de epocas (CUDA graph)
    "ls01": (200, dict(ls=0.1)),                  # suavizacao de rotulos 0,1 (CUDA graph)
    "ema": (200, dict(ema=True, cuda_graph=False, resume_every=0)),    # media movel exponencial dos pesos, decay 0,999 (eager; train.py nao suporta resume_every com EMA: correcao 30.114)
    "cutmix": (200, dict(aug="cutmix", **_XH_EAGER)),
    "kd": (200, dict(**_XH_KD, **_XH_EAGER)),
    "kdcutmix": (200, dict(aug="cutmix", **_XH_KD, **_XH_EAGER)),
}
XH_LIVRES = ("R0E400", "ls01", "ema", "cutmix")   # sem professor
XH_TODOS = XH_LIVRES + ("kd", "kdcutmix")
XH_SEEDS_TRIAGEM, XH_SEEDS_CONF, XH_SEEDS_COMB = (3, 4, 5), (6, 7, 8), (9, 10, 11)
XH_TEMPO_ARQ = 1.5                                # arquitetura selecionada: tempo por epoca <= 1,5 x o da v2028


def _xh_cfg(stage, v, nome, seed):
    ep, extra = XH_CFG[nome]
    return _xz_cfg(stage, f"pls{v}_{nome}", "cifar10", "pls", v, None, seed, ep, **extra)


def _xh_rows(stage, tag, seeds):
    return [r for r in _xi_rows(stage) if r["tag"] == tag and r["seed"] in seeds and r["dataset"] == "cifar10"]


def _xh_select_cfg():
    """Selecao de CONFIGURACAO de treino do XH, SO validacao. Referencia = v2028 R0 200 epocas (XZ2, seeds 3-5; validacao ja registrada). Elegivel: validacao media (3 seeds) >= referencia + 0,30; selecao
    'livre' entre R0E400, ls01, ema, cutmix (sem professor) e selecao 'qualquer' entre as seis; maior validacao, empate (< 0,10) = menor tempo por epoca. Escreve results/public/xh_selecao_cfg.json."""
    import statistics as stt
    base = _xh_rows("XZ2", "pls2028_E200", XH_SEEDS_TRIAGEM)
    res = {"gpu": XZ_GPU, "ref": None, "livre": None, "qualquer": None, "tabela": {}}
    if len(base) >= 3:
        res["ref"] = dict(val=stt.mean(r["val_acc"] for r in base), ept=stt.mean(r["epoch_time_median_s"] for r in base), n=len(base))
    for nome in XH_TODOS:
        rs = _xh_rows("XH1", f"pls2028_{nome}", XH_SEEDS_TRIAGEM)
        if len(rs) >= 3:
            res["tabela"][nome] = dict(val=stt.mean(r["val_acc"] for r in rs), ept=stt.mean(r["epoch_time_median_s"] for r in rs), n=len(rs))
    if res["ref"]:
        def pick(names):
            elig = {n: x for n, x in res["tabela"].items() if n in names and x["val"] >= res["ref"]["val"] + XZ_GATE}
            if not elig:
                return None
            top = max(x["val"] for x in elig.values())
            return sorted((x["ept"], n) for n, x in elig.items() if top - x["val"] < XZ_EMPATE)[0][1]
        if all(n in res["tabela"] for n in XH_TODOS):
            res["livre"], res["qualquer"] = pick(XH_LIVRES), pick(XH_TODOS)
    try:
        out = RESULTS / "public" / "xh_selecao_cfg.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass
    return res


def _xh_select_arq():
    """Selecao de ARQUITETURA do XH, SO validacao: entre os desenhos 2201-2224 com 3 seeds, parametros <= 117.450, tempo por epoca <= 1,5 x o da v2028 (mesmo estagio) e validacao >= v2028 + 0,30;
    maior validacao, empate (< 0,10) = menor tempo por epoca. Escreve results/public/xh_selecao_arq.json."""
    tab = _xz_table("XH3", XH_ARQ + (2028,))
    res = {"gpu": XZ_GPU, "sel": None, "tabela": {str(v): x for v, x in sorted(tab.items())}}
    if 2028 in tab and all(v in tab for v in XH_ARQ):
        res["sel"] = _xz_pick({v: x for v, x in tab.items() if v != 2028}, 117450, tab[2028]["val"], XH_TEMPO_ARQ, tab[2028]["ept"])
    try:
        out = RESULTS / "public" / "xh_selecao_arq.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass
    return res


def stage_XH1(a, st):
    """XH1 (README 30.104): triagem de CONFIGURACOES de treino na v2028 (CIFAR-10, 45.000/5.000, seeds 3, 4, 5): R0E400, ls01, ema, cutmix, kd, kdcutmix = 18 run. A referencia (R0 200 epocas) e o XZ2 (mesmas seeds)."""
    return [_xh_cfg("XH1", 2028, nome, seed) for seed in XH_SEEDS_TRIAGEM for nome in XH_TODOS]


def stage_XH2(a, st):
    """XH2 (README 30.104): confirmacao das configuracoes selecionadas (livre e qualquer; as distintas) + referencia R0E200, seeds NOVAS 6, 7, 8; sem selecao, nenhuma run."""
    s = _xh_select_cfg()
    nomes = sorted({x for x in (s["livre"], s["qualquer"]) if x is not None})
    if not nomes:
        return []
    return [_xh_cfg("XH2", 2028, nome, seed) for seed in XH_SEEDS_CONF for nome in ["R0E200"] + nomes]


def stage_XH3(a, st):
    """XH3 (README 30.104): triagem de ARQUITETURA, 24 desenhos 'ir' (ids 2201-2224) + v2028 de referencia, CIFAR-10, R0, 25 epocas, seeds 0, 1, 2 = 75 run. Selecao SO por validacao (_xh_select_arq)."""
    return [_xz_cfg("XH3", f"pls{v}_E{XZ_SCREEN_EP}", "cifar10", "pls", v, None, seed, XZ_SCREEN_EP) for seed in (0, 1, 2) for v in (2028,) + XH_ARQ]


def stage_XH4(a, st):
    """XH4 (README 30.104): confirmacao da arquitetura selecionada + v2028, R0 200 epocas, seeds NOVAS 6, 7, 8; sem selecao, nenhuma run."""
    s = _xh_select_arq()
    if s["sel"] is None:
        return []
    return [_xh_cfg("XH4", v, "R0E200", seed) for seed in XH_SEEDS_CONF for v in (2028, s["sel"])]


def stage_XH5(a, st):
    """XH5 (README 30.104): combinacao, so se houver arquitetura E configuracao selecionadas (configuracao = a selecao 'qualquer' de XH1; se so existir a 'livre', essa): v2028 R0E200, v2028 + configuracao e
    arquitetura + configuracao, seeds NOVAS 9, 10, 11 = 9 run; do contrario nenhuma run."""
    a_, c_ = _xh_select_arq(), _xh_select_cfg()
    cfg = c_["qualquer"] or c_["livre"]
    if a_["sel"] is None or cfg is None:
        return []
    return [_xh_cfg("XH5", v, nome, seed) for seed in XH_SEEDS_COMB for v, nome in ((2028, "R0E200"), (2028, cfg), (a_["sel"], cfg))]


for _n, _f in (("XH1", stage_XH1), ("XH2", stage_XH2), ("XH3", stage_XH3), ("XH4", stage_XH4), ("XH5", stage_XH5)):
    Q_STAGES[_n] = _f


# ------------------------------------------------------------------------------------------------ XM: PLS-Net "Lite" dentro da caixa de custo do ResNet-8 (README 30.105; protocolo e previsoes M1 a M8 gravados ANTES dos dados)
XM_ARQ = tuple(range(2301, 2341))
XM_GATE = 0.30            # validacao >= ResNet-8 + 0,30 (mesmo estagio XM1)
XM_NPROM = 3              # candidatos promovidos ao XM2


def _xm_table():
    import statistics as stt
    by = {}
    for r in _xi_rows("XM1"):
        by.setdefault(r["tag"], []).append(r)
    tab = {}
    for tag, rs in by.items():
        if len({r["seed"] for r in rs}) >= 3:
            tab[tag] = dict(val=stt.mean(r["val_acc"] for r in rs), ept=stt.mean(r["epoch_time_median_s"] for r in rs), params=rs[0]["params_deploy"], macs=rs[0]["macs"], n=len(rs))
    return tab


def _xm_select():
    """Selecao do XM, SO validacao (25 epocas, 3 seeds, estagio XM1): elegivel = candidato 2301-2340 com validacao >= ResNet-8 + 0,30 e tempo por epoca <= ResNet-8 (todos no MESMO estagio); promove os XM_NPROM
    de maior validacao (empate < 0,10: menor tempo por epoca). Escreve results/public/xm_selecao.json."""
    tab = _xm_table()
    ref = tab.get("resnet8_c117450_E25")
    cand = {v: tab[f"pls{v}_E25"] for v in XM_ARQ if f"pls{v}_E25" in tab}
    res = {"gpu": XZ_GPU, "ref_resnet8": ref, "n_cand": len(cand), "elegiveis": [], "promovidas": [], "tabela": {str(v): x for v, x in sorted(cand.items())}}
    if ref and len(cand) == len(XM_ARQ):
        elig = {v: x for v, x in cand.items() if x["val"] >= ref["val"] + XM_GATE and x["ept"] <= ref["ept"]}
        res["elegiveis"] = sorted(elig)
        ordem = sorted(elig.items(), key=lambda kv: -kv[1]["val"])
        prom = []
        while ordem and len(prom) < XM_NPROM:
            top = ordem[0][1]["val"]
            grupo = sorted([(x["ept"], v) for v, x in ordem if top - x["val"] < XZ_EMPATE])
            v = grupo[0][1]
            prom.append(v)
            ordem = [(u, x) for u, x in ordem if u != v]
        res["promovidas"] = prom
    try:
        out = RESULTS / "public" / "xm_selecao.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass
    return res


def stage_XM1(a, st):
    """XM1 (README 30.105): triagem de 40 desenhos 'Lite' (ids 2301-2340; 62.000-75.050 par. e <= 12.239.488 MACs) no MESMO estagio dos rivais: os sete modelos de XT (como em XZ8) e as referencias v1 e v2002, CIFAR-10, R0,
    25 epocas, seeds 0, 1, 2 = 3 x (40 + 7 + 2) = 147 run. Selecao SO por validacao (_xm_select)."""
    out = []
    for seed in (0, 1, 2):
        out += [_xz_cfg("XM1", f"pls{v}_E{XZ_SCREEN_EP}", "cifar10", "pls", v, None, seed, XZ_SCREEN_EP) for v in (1, 2002) + XM_ARQ]
        out += [_xz_cfg("XM1", f"{tag}_c117450_E25", "cifar10", model, xt_size(model, blocks), blocks, seed, 25) for tag, model, blocks in XT_FAMS]
    return out


def stage_XM3(a, st):
    """XM3 (README 30.105 e correcao 30.108; era chamada XM2, nome ja usado pelo pseudo-tahap de mecanismo de 30.18): confirmacao dos promovidos (ate 3) e do ResNet-8 (MESMO estado), R0, 200 epocas, seeds NOVAS 3, 4, 5; sem promovido, nenhuma run."""
    s = _xm_select()
    if not s["promovidas"]:
        return []
    out = []
    for seed in XZ_SEEDS_CONF:
        out += [_xz_cfg("XM3", f"pls{v}_E200", "cifar10", "pls", v, None, seed, 200) for v in s["promovidas"]]
        out.append(_xz_cfg("XM3", "resnet8_c117450_E200", "cifar10", "cifarresnet", 8, None, seed, 200))
    return out


Q_STAGES["XM1"] = stage_XM1
Q_STAGES["XM3"] = stage_XM3
Q_STAGES["XM2"] = lambda a, st: []      # restaura o pseudo-tahap de mecanismo (README 30.18/30.19); a linha acima de XM nao deve sobrescrever


# ------------------------------------------------------------------------------------------------ XL: PLS-Net 'rapido' (BN compartilhada dobravel + addcmul) na caixa do ResNet-8 (README 30.109; protocolo e previsoes L1 a L8 gravados ANTES dos dados)
XL_ARQ = tuple(range(2401, 2425))
XL_REFS = (2316, 2304, 2309)               # os tres desenhos de XM1 mais perto de dominar o ResNet-8 (referencias para o efeito da BN compartilhada)
XL_AX7 = ("val", "ept", "lat_gpu", "lat_cpu", "mem", "macs", "params")


def _xl_table():
    import statistics as stt
    by = {}
    for r in _xi_rows("XL1"):
        by.setdefault(r["tag"], []).append(r)
    tab = {}
    for tag, rs in by.items():
        if len({r["seed"] for r in rs}) >= 3:
            tab[tag] = dict(val=stt.mean(r["val_acc"] for r in rs), ept=stt.mean(r["epoch_time_median_s"] for r in rs), mem=stt.mean(r["peak_mem_train_mib"] for r in rs), params=rs[0]["params_deploy"], macs=rs[0]["macs"], n=len(rs))
    return tab


def _xl_dominates(x, r, ta=0.20, tc=0.02):
    """x domina r nos 7 sumbus (acuracia de validacao com tolerancia ta, custos com tc): nao pior em nenhum e melhor em pelo menos um; None se faltar dado."""
    melhor = False
    for a in XL_AX7:
        if x.get(a) is None or r.get(a) is None:
            return None
        if a == "val":
            if x[a] < r[a] - ta:
                return False
            melhor = melhor or x[a] >= r[a] + ta
        else:
            if x[a] > r[a] * (1 + tc):
                return False
            melhor = melhor or x[a] <= r[a] * (1 - tc)
    return melhor


def _xl_select():
    """Selecao do XL, SO por dados de 25 epocas (XL1, 3 seeds, validacao) e latencias medidas no mesmo estado (results/latency_xl_5060.json): elegivel = desenho 2401-2424 que DOMINA o ResNet-8 do mesmo estagio nos 7 sumbus
    (tolerancia 0,20 ponto / 2 %); promove ate 3 de maior validacao (empate < 0,10: menor tempo por epoca). Escreve results/public/xl_selecao.json."""
    tab = _xl_table()
    lf = RESULTS / "latency_xl_5060.json"
    lat = json.loads(lf.read_text(encoding="utf-8")) if lf.exists() else None

    def lt(tag):
        e = lat["entradas"].get(f"cifar10|{tag}") if lat else None
        return (e["gpu"]["fp32|NCHW|eager"]["median_ms"], e["cpu"]["threads1"]["median_ms"]) if e else (None, None)

    def full(tag, ltag):
        x = tab.get(tag)
        if not x:
            return None
        g_, c_ = lt(ltag)
        return {**x, "lat_gpu": g_, "lat_cpu": c_}
    ref = full("resnet8_c117450_E25", "resnet8_c117450")
    cand = {v: full(f"pls{v}_E25", f"pls{v}") for v in XL_ARQ}
    cand = {v: x for v, x in cand.items() if x}
    res = {"gpu": XZ_GPU, "latencia": bool(lat), "n_cand": len(cand), "elegiveis": [], "promovidas": [], "tabela": {str(v): x for v, x in sorted(cand.items())}}
    if ref and lat and len(cand) == len(XL_ARQ):
        elig = {v: x for v, x in cand.items() if _xl_dominates(x, ref)}
        res["elegiveis"] = sorted(elig)
        ordem = sorted(elig.items(), key=lambda kv: -kv[1]["val"])
        prom = []
        while ordem and len(prom) < XM_NPROM:
            top = ordem[0][1]["val"]
            v = sorted([(x["ept"], u) for u, x in ordem if top - x["val"] < XZ_EMPATE])[0][1]
            prom.append(v)
            ordem = [(u, x) for u, x in ordem if u != v]
        res["promovidas"] = prom
    try:
        out = RESULTS / "public" / "xl_selecao.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass
    return res


def stage_XL1(a, st):
    """XL1 (README 30.109): triagem de 24 desenhos RAPIDOS (ids 2401-2424) + tres referencias de XM1 (2316, 2304, 2309) + os sete modelos de XT, CIFAR-10, R0, 25 epocas, seeds 0, 1, 2 no MESMO estagio = 3 x (24 + 3 + 7) = 102 run."""
    out = []
    for seed in (0, 1, 2):
        out += [_xz_cfg("XL1", f"pls{v}_E{XZ_SCREEN_EP}", "cifar10", "pls", v, None, seed, XZ_SCREEN_EP) for v in XL_REFS + XL_ARQ]
        out += [_xz_cfg("XL1", f"{tag}_c117450_E25", "cifar10", model, xt_size(model, blocks), blocks, seed, 25) for tag, model, blocks in XT_FAMS]
    return out


def stage_XL2(a, st):
    """XL2 (README 30.109): confirmacao dos desenhos promovidos (ate 3) e do ResNet-8 (mesmo estado), R0, 200 epocas, seeds NOVAS 3, 4, 5; sem promovido, nenhuma run."""
    s = _xl_select()
    if not s["promovidas"]:
        return []
    out = []
    for seed in XZ_SEEDS_CONF:
        out += [_xz_cfg("XL2", f"pls{v}_E200", "cifar10", "pls", v, None, seed, 200) for v in s["promovidas"]]
        out.append(_xz_cfg("XL2", "resnet8_c117450_E200", "cifar10", "cifarresnet", 8, None, seed, 200))
    return out


Q_STAGES["XL1"] = stage_XL1
Q_STAGES["XL2"] = stage_XL2


# ------------------------------------------------------------------------------------------------ XO: escala da receita final com o numero de epocas (README 30.117; protocolo e previsoes O1 a O5 gravados ANTES dos dados)
def stage_XO1(a, st):
    """XO1 (README 30.117): v2028 + receita final (KD ResNet-18 150 epocas, alfa 0,7, T 4 + CutMix + 50.000 imagens, eager) com 400 epocas (XY1 usa 200), CIFAR-10, seeds 0, 1, 2 (as MESMAS de XY1) = 3 run (cerca de 1,5 h)."""
    out = []
    for seed in (0, 1, 2):
        c = _c10_pipeline("XO1", "pls2028_KD150_cutmix_50k_E400", "pls", 2028, None, seed, save=False)
        c.epochs = 400
        c.run_id = f"XO1|pls2028_KD150_cutmix_50k_E400|cifar10|pls2028|e400|s{seed}"
        out.append(c)
    return out


Q_STAGES["XO1"] = stage_XO1


# ------------------------------------------------------------------------------------------------ XG: PLS-Net v2002 e v2006 nos 9 datasets (README 30.122; protocolo, regra e previsoes G1 a G5 gravados ANTES dos dados)
XG_ARMS = (2002, 2006)


def stage_XG1(a, st):
    """XG1 (README 30.122): PLS-Net v2002 ('Cepat', fixada em 30.102) e v2006 (selecao B da GTX; ponto intermediario do front), seeds 0 a 2, 50 epocas, R0, nos 9 datasets (mesmo protocolo de XW7) = 54 run."""
    out = []
    for seed in (0, 1, 2):
        for ds in ("cifar10",) + XW_DATASETS:
            for v in XG_ARMS:
                if ds == "cifar10":
                    out.append(_pub("XG1", f"pls{v}_E50", "cifar10", "pls", v, None, seed, **{**PROTO_B, **Q_RECIPE, "epochs": 50}))
                else:
                    out.append(xw_cfg("XG1", ds, f"pls{v}", "pls", v, None, seed, 50))
    return out


Q_STAGES["XG1"] = stage_XG1


# ------------------------------------------------------------------------------------------------ XA: PLS-Net de profundidade variavel (anytime) e sinergia com a receita (README 30.124; protocolo e previsoes A1 a A8 gravados ANTES dos dados)
def stage_XA1(a, st):
    """XA1 (README 30.124; GTX 1650, fp32; HARNESS_GPU=1650): seeds NOVOS 3, 4, 5, 200 epocas, R0, modo eager (a profundidade aleatoria nao cabe em CUDA graph): v2501 (anytime, 6 iteracoes), v2503 (Lite anytime, 6),
    v2502 (CONTROLE: mesmo desenho que 2501 com 6 iteracoes fixas) e ResNet-8 (R0 padrao com graph; referencia de acuracia) = 12 run. A acuracia por profundidade k = 1..6 do mesmo modelo e gravada em 'depth_acc'."""
    out = []
    eager = dict(cuda_graph=False, resume_every=0)
    for seed in XZ_SEEDS_CONF:
        for v in (2501, 2503, 2502):
            out.append(_xz_cfg("XA1", f"pls{v}_E200", "cifar10", "pls", v, None, seed, 200, **eager))
        out.append(_xz_cfg("XA1", "resnet8_c117450_E200", "cifar10", "cifarresnet", 8, None, seed, 200))
    return out


def stage_XA2(a, st):
    """XA2 (README 30.124; laptop): a receita final (KD ResNet-18 150 epocas + CutMix + 50.000 imagens, 200 epocas, eager) em ResNet-8 e nos desenhos Lite v2309 e v2308, CIFAR-10, seeds 0, 1, 2 = 9 run."""
    out = []
    for seed in (0, 1, 2):
        out.append(_c10_pipeline("XA2", "resnet8_KD150_cutmix_50k", "cifarresnet", 8, None, seed, save=False))
        for v in (2309, 2308):
            out.append(_c10_pipeline("XA2", f"pls{v}_KD150_cutmix_50k", "pls", v, None, seed, save=False))
    return out


Q_STAGES["XA1"] = stage_XA1
Q_STAGES["XA2"] = stage_XA2


# ------------------------------------------------------------------------------------------------ XX: sete datasets MedMNIST NAO saturados (README 30.133; protocolo, regras e previsoes N1 a N9 gravados ANTES dos dados)
# Mesmo protocolo de XW (R0, 50 epocas, bf16, CUDA graph, sem ajuste por dataset). aug 'crop' (sem flip) para Organ*MNIST (a lateralidade anatomica muda o sentido); 'cropflip' nos demais. Pequenos primeiro.
XX_DATASETS = ("retinamnist", "dermamnist", "organcmnist", "organsmnist", "octmnist", "pathmnist", "tissuemnist")
XX_SMALL = ("retinamnist", "dermamnist", "organcmnist", "organsmnist")      # ECN com 3 seeds so nestes; seed 0 nos demais (custo)
XX_MODELS = (("pls1", "pls", 1, None), ("pls2002", "pls", 2002, None), ("pls2006", "pls", 2006, None), ("pls2028", "pls", 2028, None), ("resnettiny", "resnettiny", None, (1, 1, 1)), ("repnet", "repnet", None, None),
             ("resnet8", "cifarresnet", 8, None), ("mbv3small", "mbv3small", 0.2, None), ("mbv2", "mbv2", None, None), ("shufflenetv2", "shufflenetv2", None, None), ("ghostnet", "ghostnet", None, None))


def stage_XX1(a, st):
    """XX1 (README 30.133): 11 modelos (PLS-Net v1, v2002, v2006, v2028; ResNet-tiny, RepNet, ResNet-8, MobileNetV3-small, MobileNetV2, ShuffleNetV2, GhostNet) x seeds 0, 1, 2 x 50 epocas x 7 datasets = 231 run.
    Dataset por dataset (pequenos primeiro), seed por seed dentro do dataset."""
    return [xw_cfg("XX1", ds, tag, model, size, blocks, seed, 50) for ds in XX_DATASETS for seed in (0, 1, 2) for tag, model, size, blocks in XX_MODELS]


def stage_XX2(a, st):
    """XX2 (README 30.133): ECN b5 32/7/8 (108.762 par. a 10 classes), 50 epocas, R0: seeds 0, 1, 2 nos 4 datasets pequenos e seed 0 nos 3 grandes (OCT, Path, Tissue) = 15 run."""
    out = []
    for ds in XX_DATASETS:
        for seed in ((0, 1, 2) if ds in XX_SMALL else (0,)):
            out.append(xw_cfg("XX2", ds, "ecn", "ecn", 32, (5, 7, 8), seed, 50))
    return out


Q_STAGES["XX1"] = stage_XX1
Q_STAGES["XX2"] = stage_XX2


# XX onda B (README 30.134; protocolo e previsoes gravados ANTES dos dados): 4 datasets de imagens naturais nao saturados (Oxford-IIIT Pets 37 classes, STL-10, Imagenette, Tiny-ImageNet 32x32 com 200 classes).
# Teto de parametros: 117.450 (Pets, STL-10, Imagenette; todos os PLS-Net <= 116.285); Tiny-ImageNet 133.272 = o ECN a 200 classes (mesmo criterio de CIFAR-100: teto = ECN); todos os PLS-Net fixos cabem (<= 129.488).
XX_B_DATASETS = ("pets", "stl10", "imagenette", "tin32")
XX_B_SMALL = ("pets", "stl10", "imagenette")


def stage_XX3(a, st):
    """XX3 (README 30.134): os mesmos 11 modelos de XX1 x seeds 0, 1, 2 x 50 epocas x 4 datasets da onda B = 132 run (pequenos primeiro)."""
    return [xw_cfg("XX3", ds, tag, model, size, blocks, seed, 50) for ds in XX_B_DATASETS for seed in (0, 1, 2) for tag, model, size, blocks in XX_MODELS]


def stage_XX4(a, st):
    """XX4 (README 30.134): ECN b5 32/7/8, 50 epocas, R0: seeds 0, 1, 2 nos 3 datasets pequenos e seed 0 em Tiny-ImageNet = 10 run."""
    out = []
    for ds in XX_B_DATASETS:
        for seed in ((0, 1, 2) if ds in XX_B_SMALL else (0,)):
            out.append(xw_cfg("XX4", ds, "ecn", "ecn", 32, (5, 7, 8), seed, 50))
    return out


Q_STAGES["XX3"] = stage_XX3
Q_STAGES["XX4"] = stage_XX4

for _n, _f in (("XZ1", stage_XZ1), ("XZ2", stage_XZ2), ("XZ3", stage_XZ3), ("XZ5", stage_XZ5), ("XZ6", stage_XZ6), ("XZ7", stage_XZ7), ("XZ8", stage_XZ8), ("XZ9", stage_XZ9)):
    Q_STAGES[_n] = _f

# ------------------------------------------------------------------------------------------------ XW5: akurasi pada WAKTU SETARA em todos os datasets (README 30.60; dikunci SEBELUM data)
def stage_XW5(a, st):
    """XW5 (README 30.60 e emenda 30.63, ANTES dos dados): curva acuracia-tempo em todos os datasets XW: ResNet-tiny, ResNet denso alinhado (16, 32, 80; 'alres' 1) e PLS-Net v1 x seeds 0, 1, 2 x 25 E 50 epocas
    x 8 datasets = 144 run (25 e 50 epocas no MESMO estado da GPU; emenda: depois do reinicio do Windows das 03:34 o ResNet-tiny ficou cerca de 19 % mais lento enquanto as redes alinhadas nao mudaram, entao os tempos
    de XW1 e XW4 nao podem ser misturados com os de XW5). O CIFAR-10 vem de XT e XN (todos antes do reinicio). Permite comparar a acuracia no MESMO tempo de treino por interpolacao em log do tempo (analyze_xw5.py)."""
    return [xw_cfg("XW5", ds, tag, model, size, blocks, seed, ep) for ds in XW_DATASETS for seed in (0, 1, 2) for ep in (25, 50)
            for tag, model, size, blocks in (("resnettiny", "resnettiny", None, (1, 1, 1)), ("alres1", "alres", 1, None), ("pls1", "pls", 1, None))]


Q_STAGES["XW5"] = stage_XW5

# ------------------------------------------------------------------------------------------------ REVISAO MAJOR (README 30.173; protocolo, regras e previsoes gravados ANTES dos dados; desenho em docs/11_RANCANGAN_MAJOR_REVISION.md)
# RVE1/RVE2: avaliacao final dos modelos com hiperparametros ajustados (selecao so por VALIDACAO, feita por optuna_baselines.py -> results/public/rv_selected_hp.json); modelo cujo vencedor e o proprio R0 nao e reexecutado.
# RV4: Tiny-ImageNet 64x64, seeds 1 e 2 dos seis bracos de XS64A (seed 0 ja existe) e dois bracos densos novos com stem de passo 2 (3 seeds). RV5: CIFAR-10, 5 divisoes treino/validacao x 3 seeds x 5 modelos, resep R0.
RV_SELECTED = RESULTS / "public" / "rv_selected_hp.json"
RV_ALL20 = ("retinamnist", "dermamnist", "bloodmnist", "eurosat", "gtsrb", "pets", "stl10", "organcmnist", "organsmnist", "imagenette", "fmnist", "mnist", "kmnist", "svhn",
            "octmnist", "pathmnist", "cifar10", "cifar100", "tissuemnist", "tin32")          # pequenos primeiro (como nas ondas XW e XX)
RV_NON_ECN = ("resnettiny", "repnet", "resnet8", "mbv3small", "mbv2", "shufflenetv2", "ghostnet", "pls2002", "pls2006", "pls2028")
RV_MODELS = {tag: (model, size, blocks) for tag, model, size, blocks in XX_MODELS}
RV_MODELS["ecn"] = ("ecn", 32, (5, 7, 8))
RV4_NEW = (("resnettiny_s2c", "resnettiny_s2c", None, (1, 1, 1)), ("resnet8_s2c", "cifarresnet_s2c", 8, None))
RV5_MODELS = (("pls2028", "pls", 2028, None), ("pls2002", "pls", 2002, None), ("resnettiny", "resnettiny", None, (1, 1, 1)), ("repnet", "repnet", None, None), ("ecn", "ecn", 32, (5, 7, 8)))


def rv_cfg(stage, ds, tag, model, size, blocks, seed, ep, hp, split_seed=0) -> Cfg:
    """Mesma configuracao de xw_cfg (R0, bf16, CUDA graph; aug 'crop' sem flip nos datasets XW_NOFLIP) com hiperparametros `hp` sobrepostos; CIFAR-10 usa xt_size (como XW6). Sem checkpoint."""
    sz = size if size is not None else (xt_size(model, blocks) if ds == "cifar10" else xw_fit(model, blocks, ds))
    kw = {**PROTO_B, **Q_RECIPE, "epochs": ep, "aug": "crop" if ds in XW_NOFLIP else "cropflip", "save_ckpt": False, **hp}
    t = f"{tag}_E{ep}"
    if split_seed:
        kw["split_seed"] = split_seed
        t += f"_ss{split_seed}"
    return _pub(stage, t, ds, model, sz, blocks, seed, **kw)


def _rv_selected() -> dict:
    return json.loads(RV_SELECTED.read_text(encoding="utf-8")) if RV_SELECTED.exists() else {}


def _rve(stage, tags):
    sel, out = _rv_selected(), []
    for ds in RV_ALL20:
        for seed in (0, 1, 2):
            for tag in tags:
                s = sel.get(tag)
                if s is None or s.get("is_r0"):
                    continue
                model, size, blocks = RV_MODELS[tag]
                out.append(rv_cfg(stage, ds, f"{tag}_tuned", model, size, blocks, seed, 50, s["hp"]))
    return out


def stage_RVE1(a, st):
    """RVE1 (README 30.173): nove modelos nao-ECN (sete baselines, PLS-Net v2002 e v2006; v2028 idem) com hp selecionados por validacao; 20 datasets x seeds 0, 1, 2 x 50 epocas; so os modelos cujo vencedor nao e R0."""
    return _rve("RVE1", RV_NON_ECN)


def stage_RVE2(a, st):
    """RVE2 (README 30.173): ECN com hp selecionados por validacao (10 tentativas); 20 datasets x seeds 0, 1, 2 x 50 epocas."""
    return _rve("RVE2", ("ecn",))


def stage_RV4(a, st):
    """RV4 (README 30.173): Tiny-ImageNet 64x64 (tin64), 50 epocas, R0; seeds 1 e 2 dos 6 bracos de XS64A (seed 0 em XS64A) + 2 bracos densos com stem de passo 2 nas 3 seeds = 18 run."""
    out = []
    for seed in (0, 1, 2):
        for arm in XS64_ARMS + RV4_NEW:
            if seed == 0 and arm in XS64_ARMS:
                continue
            tag, model, size, blocks = arm
            out.append(rv_cfg("RV4", "tin64", tag, model, size, blocks, seed, 50, {}))
    return out


def stage_RV5(a, st):
    """RV5 (README 30.173): CIFAR-10, 50 epocas, R0, divisoes treino/validacao 0 a 4 x seeds 0, 1, 2 x 5 modelos (PLS-Net v2028 e v2002, ResNet-tiny, RepNet, ECN) = 75 run; divisao por divisao."""
    return [rv_cfg("RV5", "cifar10", tag, model, size, blocks, seed, 50, {}, split_seed=ss) for ss in range(5) for seed in (0, 1, 2) for tag, model, size, blocks in RV5_MODELS]


for _n, _f in (("RVE1", stage_RVE1), ("RVE2", stage_RVE2), ("RV4", stage_RV4), ("RV5", stage_RV5)):
    Q_STAGES[_n] = _f


STAGES = {"T": stage_T, "S1": stage_S1, "S2a": stage_S2a, "S2": stage_S2, "S2b": stage_S2b, "S3": stage_S3, "S4": stage_S4, "S6": stage_S6, "S7": stage_S7, "S8": stage_S8, "S9": stage_S9, "S10": stage_S10,
          "S11": stage_S11, "S11b": stage_S11b, "S12": stage_S12, "S13": stage_S13, "T2": stage_T2, "S14": stage_S14, "S14b": stage_S14b, "S15": stage_S15, "S16": stage_S16, "S11c": stage_S11c, "T3": stage_T3, "S17": stage_S17, "S17b": stage_S17b, "S18": stage_S18, "S18b": stage_S18b, "T4": stage_T4, "S19": stage_S19, "S20a": stage_S20a, "S20b": stage_S20b, "S15a": stage_S15a, "S15b": stage_S15b,
          "P1a": stage_P1a, "P1b": stage_P1b, "P1c": stage_P1c, "P2a": stage_P2a, "P2b": stage_P2b, "P2c": stage_P2c, "P2d": stage_P2d, "P3a": stage_P3a, "P3b": stage_P3b, **Q_STAGES}
PHASE2 = {"P1a", "P1b", "P1c", "P2a", "P2b", "P2c", "P2d", "P3a", "P3b", "S15a", "S15b","S7", "S8", "S9", "S10", "S11", "S11b", "S12", "S13", "T2", "S14", "S14b", "S15", "S16", "S11c", "T3", "S17", "S17b", "S18", "S18b", "T4", "S19", "S20a", "S20b"} | set(Q_STAGES)  # tahap Fase 2: berkas keluaran dan kegagalan TERPISAH agar tidak mengganggu pipeline utama (run_all.sh memeriksa failures.jsonl)

PHASE2 |= {"RVE1", "RVE2", "RV4", "RV5"}


def out_files(stage: str, worker: int):
    if stage in PHASE2:
        return RESULTS / f"runs_{stage}_w{worker}.jsonl", RESULTS / f"failures_{stage}.jsonl"
    return RESULTS / f"runs_w{worker}.jsonl", RESULTS / "failures.jsonl"


# ------------------------------------------------------------------------------------------------ keputusan (hanya memakai VALIDASI)
def decide(name: str, a) -> None:
    rows, st = read_runs(), settings()
    if name == "S2a":
        s2a = [r for r in rows if r["stage"] == "S2a" and r["epochs"] == a.epochs]
        best = max(s2a, key=lambda r: r["val_acc"])
        st["r0"] = {"lr": best["lr"], "wd": best["wd"], "val_acc": best["val_acc"], "dari": "S2a, 1 seed, akurasi validasi"}
        print("R0 =", st["r0"])
    elif name == "S2":
        cand = {t: mean_val([r for r in rows if r["stage"] == "S2" and r["epochs"] == a.epochs], tag=t) for t in ("R2", "R3a", "R3b", "R3c")}
        aug = {"R2": "cropflip", "R3a": "cutout", "R3b": "mixup", "R3c": "cutmix"}[max(cand, key=lambda t: cand[t])]
        st["best_aug"] = aug
        print("val rata-rata:", {k: round(v, 3) for k, v in cand.items()}, "-> augmentasi terbaik untuk R5:", aug)
    elif name in ("S2b", "recipe"):
        pool = [r for r in rows if r["stage"] in ("S2", "S2b") and r["tag"] in ("R0", "R1", "R2", "R3a", "R3b", "R3c", "R4", "R5") and r["epochs"] == a.epochs]
        means = {t: mean_val(pool, tag=t) for t in ("R0", "R1", "R2", "R3a", "R3b", "R3c", "R4", "R5")}
        means = {k: v for k, v in means.items() if v == v}
        best = max(means, key=lambda t: means[t])
        st["best_recipe"] = best
        print("val rata-rata R0-R5:", {k: round(v, 3) for k, v in means.items()}, "-> resep terbaik:", best, "(R6 dikecualikan: epoch 2x)")
    elif name in ("S3", "S4"):
        ds, stg = ("cifar10", "S3") if name == "S3" else ("cifar100", "S4")
        pool = [r for r in rows if r["stage"] == stg and r["epochs"] == a.epochs and r["budget"] is not None]
        tags = sorted({r["tag"] for r in pool})
        means = {t: mean_val(pool, tag=t) for t in tags}
        best = max(means, key=lambda t: means[t])
        model, rec = best.split("|")
        st[f"best_arch_{ds}"] = {"model": model, "recipe": rec, "val_acc": round(means[best], 3)}
        print(f"val rata-rata {stg} (anggaran):", {k: round(v, 3) for k, v in means.items()}, "->", st[f"best_arch_{ds}"])
    else:
        raise SystemExit("keputusan tidak dikenal")
    save_settings(st)


# ------------------------------------------------------------------------------------------------ eksekusi
def run_worker(a):
    if a.stage == "XM2":
        import measure_mechanism
        measure_mechanism.main(["--parts", "B", "--bs-b", "64", "--out-suffix", "_b64"])
        return
    if a.stage == "XQ":      # pseudo-tahap (README 30.48): varredura de alinhamento de largura; idempoten
        import measure_alignment
        measure_alignment.main([])
        return
    if a.stage == "XM":      # pseudo-tahap pengukuran (README 30.8): bukan pelatihan; idempoten (berkas keluaran yang sudah ada tidak diukur ulang)
        import measure_mechanism
        measure_mechanism.main([])      # argumen kosong: jangan biarkan argparse membaca --stage dan --workers milik run_experiments
        return
    st = settings()
    cfgs = STAGES[a.stage](a, st)
    out, fail_path = out_files(a.stage, a.worker)
    RESULTS.mkdir(parents=True, exist_ok=True)
    for i, cfg in enumerate(cfgs):
        if i % a.nworkers != a.worker:
            continue
        if cfg.run_id in {r["run_id"] for r in read_runs()}:
            continue
        if n_incidents(cfg.run_id) >= 2 and cfg.run_id not in INCIDENT_EXEMPT:     # galat CUDA yang sama dua kali pada run ini = kegagalan deterministik: catat sekali, lewati, jangan menyeret run lain
            if not (fail_path.exists() and f"berulang|{cfg.run_id}" in fail_path.read_text(encoding="utf-8")):
                with open(fail_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"run_id": cfg.run_id, "error": f"berulang|{cfg.run_id}: galat CUDA/cuDNN yang sama pada 2 percobaan (lihat results/cuda_incidents.jsonl); run dilewati"}, ensure_ascii=False) + "\n")
            print(f"[w{a.worker}] DILEWATI (galat CUDA berulang) {cfg.run_id}", flush=True)
            continue
        t0 = time.time()
        try:
            rec = train_one(cfg)
        except Exception:  # noqa: BLE001
            tb = traceback.format_exc()
            if any(m in tb for m in CUDA_MARKERS):
                # Galat CUDA (mis. kehabisan memori saat tiga proses berebut GPU) membuat konteks CUDA proses ini rusak permanen (galat "lengket"):
                # semua run berikutnya di proses yang sama pasti ikut gagal. Catat sebagai insiden, JANGAN dihitung sebagai run gagal, lalu keluar;
                # peluncur memulai ulang pekerja ini dan run yang sama diulang dengan konfigurasi dan benih yang sama (README 12.5).
                with open(RESULTS / "cuda_incidents.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps({"waktu": time.strftime("%Y-%m-%d %H:%M:%S"), "worker": a.worker, "run_id": cfg.run_id, "error": tb[-900:]}, ensure_ascii=False) + "\n")
                print(f"[w{a.worker}] GALAT CUDA pada {cfg.run_id}; pekerja keluar (kode {CUDA_EXIT}) untuk dimulai ulang", flush=True)
                sys.exit(CUDA_EXIT)
            with open(fail_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"run_id": cfg.run_id, "error": tb[-1500:]}, ensure_ascii=False) + "\n")
            print(f"[w{a.worker}] GAGAL {cfg.run_id}", flush=True)
            continue
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[w{a.worker}] {cfg.run_id}: val {rec['val_acc']:.2f} test {rec['test_acc']:.2f} (tta {rec['test_acc_tta']:.2f}) params {rec['params_deploy']:,} {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=list(STAGES))
    ap.add_argument("--decide", default=None)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--long-epochs", type=int, default=200)
    ap.add_argument("--teacher-epochs", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seeds4", type=int, default=3)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.decide:
        decide(a.decide, a)
        return
    if a.dry_run:
        for c in STAGES[a.stage](a, settings()):
            print(c.run_id, "| lr", c.lr, "wd", c.wd, "ls", c.ls, "ema", c.ema, "aug", c.aug, "kd", c.kd, "bs", c.bs)
        return
    if a.workers > 1 and a.nworkers == 1:
        def spawn(k):
            cmd = [sys.executable, __file__, "--stage", a.stage, "--epochs", str(a.epochs), "--long-epochs", str(a.long_epochs), "--teacher-epochs", str(a.teacher_epochs),
                   "--seeds", str(a.seeds), "--seeds4", str(a.seeds4), "--worker", str(k), "--nworkers", str(a.workers)]
            log = open(ROOT / "logs" / f"{a.stage}_w{k}.log", "a", encoding="utf-8")
            return subprocess.Popen(cmd, cwd=str(Path(__file__).parent), stdout=log, stderr=subprocess.STDOUT)

        procs, restarts = {}, {k: 0 for k in range(a.workers)}
        for k in range(a.workers):
            procs[k] = spawn(k)
            time.sleep(START_STAGGER_S)
        while procs:
            for k, p in list(procs.items()):
                rc = p.poll()
                if rc is None:
                    continue
                if rc == CUDA_EXIT and restarts[k] < MAX_RESTART:
                    restarts[k] += 1
                    print(f"pekerja {k} keluar karena galat CUDA; mulai ulang ke-{restarts[k]}", flush=True)
                    time.sleep(30)
                    procs[k] = spawn(k)
                else:
                    if rc != 0:     # keluar tidak normal (termasuk jatah restart habis): catat agar check_failures menghentikan pipeline, bukan meninggalkan lubang data diam-diam
                        with open(out_files(a.stage, k)[1], "a", encoding="utf-8") as f:
                            f.write(json.dumps({"run_id": f"{a.stage}|pekerja{k}", "error": f"pekerja keluar dengan kode {rc} setelah {restarts[k]} restart"}, ensure_ascii=False) + "\n")
                    del procs[k]
            time.sleep(5)
        print(f"tahap {a.stage} selesai ({a.workers} pekerja)")
        return
    run_worker(a)


if __name__ == "__main__":
    main()
