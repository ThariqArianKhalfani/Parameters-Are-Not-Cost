# -*- coding: utf-8 -*-
"""Pelatihan satu run (README bagian 6-7). Mendukung: label smoothing, EMA, Cutout/MixUp/CutMix, distilasi dari guru, bf16, channels_last,
data di GPU atau CPU, optimizer SGD Nesterov (fused bila ada), jadwal satu-siklus per langkah. Set uji dievaluasi SEKALI di akhir."""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import os
import statistics
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from common import (IN_CH, NUM_CLASSES, RESULTS, SIZE, cutmix, cutout, evaluate, load_dataset, mixup, normalize, random_crop_flip, set_seed)
from infer import load_ckpt, macs
from models import make_model, to_deploy


@dataclass
class Cfg:
    dataset: str = "cifar10"
    model: str = "resnettiny"
    budget: Optional[int] = 40_000
    size: Optional[float] = None
    blocks: Optional[tuple] = None
    epochs: int = 60
    bs: int = 256
    lr: float = 0.2
    wd: float = 5e-4
    momentum: float = 0.9
    warmup_frac: float = 0.15
    ls: float = 0.0
    ema: bool = False
    ema_decay: float = 0.999
    aug: str = "cropflip"          # cropflip | crop (tanpa flip; README 30.46) | cutout | mixup | cutmix
    kd: bool = False
    kd_alpha: float = 0.7
    kd_T: float = 4.0
    teacher: Optional[str] = None  # jalur checkpoint guru
    amp: str = "bf16"              # bf16 | none
    channels_last: bool = True
    data_mode: str = "gpu"         # gpu | cpu
    seed: int = 0
    eval_every: int = 5
    save_ckpt: bool = False
    ckpt_path: Optional[str] = None
    trainval: bool = False         # latih pada latih+validasi (50.000 gambar); lihat README 20
    exit_w: float = 0.0            # bobot pengawasan-dalam untuk titik keluar dini ThriftyRes (README 16); 0 = tidak dipakai (perilaku lama)
    cuda_graph: bool = False       # seluruh langkah latih (data, augmentasi, maju, mundur, SGD, jadwal LR) dalam SATU CUDA graph; hanya resep R0 (README 15.3)
    sched: str = "cos"             # cos (bawaan, perilaku lama) | step: lr dibagi 10 pada tiap fraksi di `milestones` (protokol makalah publik, README 21)
    milestones: tuple = (0.5, 0.75)  # fraksi dari total langkah latih untuk sched=step
    nesterov: bool = True          # False = SGD momentum biasa (protokol He et al. dan ThriftyNets)
    eval_bs: int = 0               # ukuran batch EVALUASI; 0 = bawaan (1000). Nilai kecil hanya mengurangi puncak memori saat evaluasi (GTX 1650 4 GB dengan CUDA graph, README 27); hasil sama (BN mode eval), hanya beda derau float
    resume_every: int = 0          # >0: simpan checkpoint pemulihan tiap N epoch di results/resume/ dan lanjutkan dari sana bila ada (run panjang tahan laptop mati); 0 = perilaku lama
    split_seed: int = 0            # README 30.173 (R5): 0 = pembagian latih/validasi lama (benih 2026); > 0 = permutasi lain; uji tidak berubah
    stage: str = ""
    tag: str = ""
    run_id: str = ""


class EMA:
    def __init__(self, model, decay: float):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay, self.n = decay, 0

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1.0 + self.n) / (10.0 + self.n))
        ep, mp = list(self.ema.parameters()), list(model.parameters())
        torch._foreach_mul_(ep, d)
        torch._foreach_add_(ep, mp, alpha=1.0 - d)
        for be, bm in zip(self.ema.buffers(), model.buffers()):
            be.copy_(bm)


def _optimizer(model, cfg: Cfg):
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    groups = [{"params": decay, "weight_decay": cfg.wd}, {"params": no_decay, "weight_decay": 0.0}]
    try:
        return torch.optim.SGD(groups, lr=cfg.lr, momentum=cfg.momentum, nesterov=cfg.nesterov, fused=True)
    except (TypeError, RuntimeError, ValueError):
        return torch.optim.SGD(groups, lr=cfg.lr, momentum=cfg.momentum, nesterov=cfg.nesterov)


def _lr_at(step: int, total: int, warm: int, peak: float) -> float:
    if step < warm:
        return peak * (step + 1) / warm
    return peak * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, total - warm)))


def _lr_step(step: int, total: int, peak: float, milestones) -> float:
    """lr bertahap: dibagi 10 pada setiap fraksi total langkah di `milestones` (tanpa pemanasan, seperti He et al. dan ThriftyNets)."""
    return peak * (0.1 ** sum(1 for m in milestones if step >= m * total))


_AA = {}


def _autoaug(xb_u8: torch.Tensor, dataset: str, chunk: int = 8) -> torch.Tensor:
    """AutoAugment (kebijakan torchvision untuk CIFAR-10; dipakai juga untuk CIFAR-100) pada gambar uint8. torchvision menerapkan SATU operasi acak ke seluruh tensor yang diberikan,
    jadi batch dipecah per 8 gambar agar tiap kelompok mendapat operasi sendiri (keragaman mendekati per-gambar)."""
    from torchvision import transforms as TT
    if "aa" not in _AA:
        _AA["aa"] = TT.AutoAugment(TT.AutoAugmentPolicy.CIFAR10)
    return torch.cat([_AA["aa"](c) for c in xb_u8.split(chunk)])


def _forward_loss(model, x, y, cfg: "Cfg"):
    """(logit akhir, loss). exit_w=0: CE biasa. exit_w>0 (README 16): loss = CE(akhir) + exit_w * rata-rata CE(keluaran dini), pengawasan-dalam pada model dengan titik keluar."""
    if cfg.exit_w > 0:
        outs = model.forward_all(x)
        loss = F.cross_entropy(outs[-1].float(), y, label_smoothing=cfg.ls)
        if len(outs) > 1:
            loss = loss + cfg.exit_w * sum(F.cross_entropy(o.float(), y, label_smoothing=cfg.ls) for o in outs[:-1]) / (len(outs) - 1)
        return outs[-1], loss
    logits = model(x)
    return logits, F.cross_entropy(logits.float(), y, label_smoothing=cfg.ls)


class GraphSGD:
    """SGD Nesterov (momentum, weight decay hanya pada parameter ndim>1) yang dapat ditangkap CUDA graph: LR berupa tensor GPU. Setara torch.optim.SGD(nesterov=True, dampening=0)."""

    def __init__(self, model, wd: float, momentum: float):
        ps = list(model.parameters())
        self.groups = [([p for p in ps if p.ndim > 1], wd), ([p for p in ps if p.ndim <= 1], 0.0)]
        self.mom = momentum
        self.bufs = [[torch.zeros_like(p) for p in g] for g, _ in self.groups]

    def reset(self) -> None:
        for bl in self.bufs:
            if bl:
                torch._foreach_zero_(bl)

    @torch.no_grad()
    def step(self, lr_t: torch.Tensor) -> None:
        for (ps, wd), bufs in zip(self.groups, self.bufs):
            if not ps:
                continue
            grads = [p.grad for p in ps]
            if wd != 0.0:
                grads = torch._foreach_add(grads, ps, alpha=wd)
            torch._foreach_mul_(bufs, self.mom)
            torch._foreach_add_(bufs, grads)
            upd = torch._foreach_add(grads, bufs, alpha=self.mom)   # Nesterov: g + momentum * buf
            torch._foreach_mul_(upd, lr_t)
            torch._foreach_sub_(ps, upd)


def _build_graph(model, cfg: Cfg, data: dict, mean, std, steps: int, total: int, warm: int, use_amp: bool, dev) -> dict:
    """Tangkap satu langkah latih penuh ke CUDA graph. Pemanasan (3 langkah, termasuk autotune cudnn.benchmark) dijalankan di stream samping lalu bobot, buffer BN,
    momentum, penghitung langkah dikembalikan seperti semula, sehingga pelatihan dimulai dari inisialisasi yang sama dengan jalur eager."""
    bs, ntr = cfg.bs, len(data["ytr"])
    sgd = GraphSGD(model, cfg.wd, cfg.momentum)
    params = list(model.parameters())
    perm = torch.arange(steps * bs, device=dev)
    pos = torch.zeros((), dtype=torch.long, device=dev)
    step_t = torch.zeros((), dtype=torch.float32, device=dev)
    loss_acc = torch.zeros((), dtype=torch.float32, device=dev)
    ar = torch.arange(bs, device=dev)
    peak = cfg.lr

    def one_step() -> None:
        idx = perm[pos * bs + ar]
        x = random_crop_flip(normalize(data["xtr"][idx], mean, std), flip=(cfg.aug != "crop"))
        y = data["ytr"][idx]
        if cfg.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        for p in params:
            p.grad = None
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp, cache_enabled=False):
            _, loss = _forward_loss(model, x, y, cfg)
        loss.backward()
        lr_w = peak * (step_t + 1.0) / warm
        lr_c = peak * 0.5 * (1.0 + torch.cos(math.pi * (step_t - warm) / max(1, total - warm)))
        sgd.step(torch.where(step_t < warm, lr_w, lr_c))
        loss_acc.add_(loss.detach())
        step_t.add_(1.0)
        pos.add_(1)

    sd0 = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.train()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            one_step()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize(dev)
    for p in params:
        p.grad = None
    torch.cuda.empty_cache()             # lepas memori pemanasan: tanpa ini puncak memori mode graph sekitar 2x mode eager (OOM saat GPU dibagi)
    g = torch.cuda.CUDAGraph()
    for p in params:
        p.grad = None
    with torch.cuda.graph(g):
        one_step()
    model.load_state_dict(sd0)           # salin di tempat: penunjuk memori yang ditangkap graph tetap valid
    sgd.reset()
    step_t.zero_(); pos.zero_(); loss_acc.zero_()
    torch.cuda.synchronize(dev)
    # PENTING: graph menulis/membaca alamat memori tensor-tensor ini. Bila rujukan Python-nya dibuang (mis. step_t, ar, buffer momentum di dalam sgd), alokator memakai ulang
    # memori itu untuk evaluasi eager dan graph merusaknya (loss naik setelah evaluasi pertama; assertion "index out of bounds"). Simpan SEMUA di sini.
    return {"g": g, "perm": perm, "pos": pos, "loss": loss_acc, "n": steps * bs, "ntr": ntr, "keep": (sgd, step_t, ar, one_step, params)}


def train_one(cfg: Cfg, verbose: bool = False) -> dict:
    dev = torch.device("cuda")
    set_seed(cfg.seed)
    torch.backends.cudnn.benchmark = True
    data_dev = dev if cfg.data_mode == "gpu" else torch.device("cpu")
    data = load_dataset(cfg.dataset, data_dev, cfg.split_seed)
    if cfg.trainval:     # latih pada 50.000 gambar (latih + validasi); akurasi 'val' menjadi akurasi-latih dan TIDAK bermakna; hanya untuk tahap konfirmatori yang diumumkan (README 20)
        data["xtr"] = torch.cat([data["xtr"], data["xva"]]); data["ytr"] = torch.cat([data["ytr"], data["yva"]])
    nc, in_ch, size = NUM_CLASSES[cfg.dataset], IN_CH[cfg.dataset], SIZE[cfg.dataset]
    model, info = make_model(cfg.model, in_ch, nc, budget=cfg.budget, size=cfg.size, blocks=cfg.blocks)
    model = model.to(dev)
    if cfg.channels_last:
        model = model.to(memory_format=torch.channels_last)
    info["macs"] = macs(to_deploy(model), (in_ch, size, size), dev)
    opt = _optimizer(model, cfg)
    if getattr(getattr(model, 'shared', None), 'anytime', False):      # XA: grad inicial zero em TODOS os parametros (profundidade aleatoria deixaria alguns sem gradiente no 1o passo e o SGD fundido exige buffers consistentes)
        for _p in model.parameters():
            _p.grad = torch.zeros_like(_p)
    ema = EMA(model, cfg.ema_decay) if cfg.ema else None
    teacher = None
    if cfg.kd:
        teacher, _, _ = load_ckpt(cfg.teacher, dev)
        if cfg.channels_last:
            teacher = teacher.to(memory_format=torch.channels_last)
        for p in teacher.parameters():
            p.requires_grad_(False)
    ntr = len(data["ytr"])
    steps = ntr // cfg.bs
    total = steps * cfg.epochs
    warm = max(1, int(cfg.warmup_frac * total))
    mean, std = data["mean"], data["std"]
    use_amp = cfg.amp == "bf16"
    gs = None
    if cfg.cuda_graph:
        if cfg.aug not in ("cropflip", "crop") or cfg.kd or cfg.ema or data_dev.type != "cuda" or cfg.sched != "cos" or not cfg.nesterov:
            raise ValueError("cuda_graph hanya untuk resep R0 (cropflip atau crop, tanpa KD/EMA, data di GPU, jadwal kosinus, Nesterov)")
        gs = _build_graph(model, cfg, data, mean, std, steps, total, warm, use_amp, dev)
    torch.cuda.reset_peak_memory_stats(dev)
    epoch_times, val_curve, step = [], [], 0
    safe = (cfg.run_id.replace("|", "_") if cfg.run_id else f"{cfg.stage}_{cfg.tag}_{cfg.seed}").replace("/", "x")
    resume_path, start_ep, prior_time, resumed_from = None, 0, 0.0, None
    if cfg.resume_every > 0:
        if cfg.ema or cfg.cuda_graph:
            raise ValueError("resume_every belum mendukung EMA atau CUDA graph")
        resume_path = RESULTS / "resume" / f"{safe}.pt"
        if resume_path.exists():
            ck = torch.load(resume_path, map_location=dev, weights_only=True)
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            start_ep, step, prior_time = int(ck["ep"]), int(ck["step"]), float(ck["train_time"])
            epoch_times, val_curve = list(ck["epoch_times"]), [tuple(v) for v in ck["val_curve"]]
            resumed_from = start_ep
            torch.manual_seed(cfg.seed * 100003 + start_ep)      # urutan data setelah pemulihan berbeda dari run tanpa putus, tetapi setara secara statistik
            print(f"  pemulihan dari checkpoint: lanjut dari epoch {start_ep}/{cfg.epochs}", flush=True)
    t_start = time.perf_counter()
    t_wall0 = time.time()      # README 29: waktu dinding awal sesi latih ini (untuk energi per run dari log daya; pada run yang dipulihkan hanya sesi terakhir)
    for ep in range(start_ep, cfg.epochs):
        model.train()
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        perm = torch.randperm(ntr, device=data_dev)
        run_loss = torch.zeros((), device=dev)
        if gs is not None:
            gs["perm"].copy_(perm[:gs["n"]])
            gs["pos"].zero_()
            gs["loss"].zero_()
            for _ in range(steps):
                gs["g"].replay()
            run_loss = gs["loss"]
            step += steps
        for i in range(0 if gs is None else steps, steps):
            idx = perm[i * cfg.bs:(i + 1) * cfg.bs]
            xb = data["xtr"][idx]
            if cfg.aug.startswith("autoaug"):
                xb = _autoaug(xb, cfg.dataset)
            x = random_crop_flip(normalize(xb, mean, std), flip=(cfg.aug != "crop"))
            y = data["ytr"][idx]
            if cfg.aug == "cutout":
                x = cutout(x)
            ya, yb2, lam = y, None, 1.0
            if cfg.aug == "mixup":
                x, ya, yb2, lam = mixup(x, y, 0.2)
            elif cfg.aug.endswith("cutmix"):
                x, ya, yb2, lam = cutmix(x, y, 1.0)
            if data_dev.type != "cuda":
                x, ya = x.to(dev), ya.to(dev)
                yb2 = None if yb2 is None else yb2.to(dev)
            if cfg.channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
            lr = _lr_at(step, total, warm, cfg.lr) if cfg.sched == "cos" else _lr_step(step, total, cfg.lr, cfg.milestones)
            for g in opt.param_groups:
                g["lr"] = lr
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits, loss = _forward_loss(model, x, ya, cfg)
                if yb2 is not None:
                    loss = lam * loss + (1.0 - lam) * F.cross_entropy(logits.float(), yb2, label_smoothing=cfg.ls)
                if teacher is not None:
                    with torch.no_grad():
                        tl = teacher(x).float()
                    kd = F.kl_div(F.log_softmax(logits.float() / cfg.kd_T, 1), F.softmax(tl / cfg.kd_T, 1), reduction="batchmean") * cfg.kd_T ** 2
                    loss = (1.0 - cfg.kd_alpha) * loss + cfg.kd_alpha * kd
            opt.zero_grad(set_to_none=not getattr(getattr(model, "shared", None), "anytime", False))      # XA: com profundidade aleatoria alguns parametros ficam sem gradiente num passo; zeros (nao None) mantem as listas do SGD fundido consistentes
            loss.backward()
            opt.step()
            if ema is not None:
                ema.update(model)
            run_loss += loss.detach()
            step += 1
        torch.cuda.synchronize(dev)
        epoch_times.append(time.perf_counter() - t0)
        if (ep + 1) % cfg.eval_every == 0 or ep + 1 == cfg.epochs:
            ev = ema.ema if ema is not None else model
            va, _ = evaluate(ev, data["xva"], data["yva"], mean, std, bs=(cfg.eval_bs or 1000), channels_last=cfg.channels_last, amp=cfg.amp)
            val_curve.append((ep + 1, round(va, 3)))
            if verbose:
                print(f"  ep {ep + 1:3d}/{cfg.epochs} loss {float(run_loss) / steps:.4f} val {va:.2f} ({epoch_times[-1]:.2f}s)", flush=True)
        if not math.isfinite(float(run_loss)):
            raise RuntimeError("loss tidak hingga: pelatihan diverged")
        if resume_path is not None and (ep + 1) % cfg.resume_every == 0 and ep + 1 < cfg.epochs:
            resume_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = resume_path.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "ep": ep + 1, "step": step, "epoch_times": epoch_times, "val_curve": val_curve,
                        "train_time": prior_time + (time.perf_counter() - t_start)}, tmp)
            os.replace(tmp, resume_path)
    train_time = prior_time + (time.perf_counter() - t_start)
    ev = ema.ema if ema is not None else model
    val_acc, _ = evaluate(ev, data["xva"], data["yva"], mean, std, bs=(cfg.eval_bs or 1000), channels_last=cfg.channels_last, amp=cfg.amp)
    test_acc, preds = evaluate(ev, data["xte"], data["yte"], mean, std, bs=(cfg.eval_bs or 1000), channels_last=cfg.channels_last, amp=cfg.amp)
    test_tta, _ = evaluate(ev, data["xte"], data["yte"], mean, std, bs=(cfg.eval_bs or 1000), tta=True, channels_last=cfg.channels_last, amp=cfg.amp)
    depth_acc = None
    if getattr(getattr(ev, "shared", None), "anytime", False):      # XA (README 30.124): acuracia em CADA profundidade k = 1..n do MESMO modelo treinado (validacao e teste; todas reportadas, nenhuma escolhida)
        depth_acc, n_it = {}, ev.shared.n
        for k_ in range(1, n_it + 1):
            ev.shared.k_eval = k_
            v_, _ = evaluate(ev, data["xva"], data["yva"], mean, std, bs=(cfg.eval_bs or 1000), channels_last=cfg.channels_last, amp=cfg.amp)
            t_, _ = evaluate(ev, data["xte"], data["yte"], mean, std, bs=(cfg.eval_bs or 1000), channels_last=cfg.channels_last, amp=cfg.amp)
            depth_acc[str(k_)] = {"val": round(v_, 3), "test": round(t_, 3)}
        ev.shared.k_eval = n_it
    (RESULTS / "preds").mkdir(parents=True, exist_ok=True)
    np.save(RESULTS / "preds" / f"{safe}.npy", preds)
    if cfg.save_ckpt:
        path = cfg.ckpt_path or str(RESULTS / "ckpt" / f"{safe}.pt")
        (RESULTS / "ckpt").mkdir(parents=True, exist_ok=True)
        torch.save({"state": {k: v.detach().cpu() for k, v in ev.state_dict().items()}, "info": info, "cfg": json.loads(json.dumps(dataclasses.asdict(cfg), default=list))}, path)
    med = statistics.median(epoch_times[1:]) if len(epoch_times) > 1 else epoch_times[0]
    rec = {**json.loads(json.dumps(dataclasses.asdict(cfg), default=list)), "params_train": info["params_train"], "params_deploy": info["params_deploy"], "macs": info["macs"],
           "model_size": info["size"], "model_blocks": info["blocks"], "val_acc": round(val_acc, 3), "test_acc": round(test_acc, 3), "test_acc_tta": round(test_tta, 3),
           "val_curve": val_curve, "train_time_s": round(train_time, 2), "epoch_time_median_s": round(med, 3), "imgs_per_s": round(steps * cfg.bs / med, 1),
           "peak_mem_train_mib": round(torch.cuda.max_memory_allocated(dev) / 2**20, 1), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "resumed_from_ep": resumed_from,
           "wall_start": round(t_wall0, 3), "wall_end": round(time.time(), 3), "depth_acc": depth_acc}
    if resume_path is not None and resume_path.exists():
        resume_path.unlink()
    return rec


def main():
    ap = argparse.ArgumentParser(description="Latih satu model (uji alur atau run tunggal)")
    ap.add_argument("--dataset", default="fmnist")
    ap.add_argument("--model", default="resnettiny")
    ap.add_argument("--budget", type=int, default=40_000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=0.2)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--ls", type=float, default=0.0)
    ap.add_argument("--ema", action="store_true")
    ap.add_argument("--aug", default="cropflip")
    ap.add_argument("--amp", default="bf16")
    ap.add_argument("--data-mode", default="gpu")
    ap.add_argument("--no-cl", action="store_true")
    ap.add_argument("--cuda-graph", action="store_true")
    a = ap.parse_args()
    cfg = Cfg(dataset=a.dataset, model=a.model, budget=a.budget, epochs=a.epochs, bs=a.bs, seed=a.seed, lr=a.lr, wd=a.wd, ls=a.ls, ema=a.ema, aug=a.aug, amp=a.amp,
              data_mode=a.data_mode, channels_last=not a.no_cl, cuda_graph=a.cuda_graph, eval_every=1, stage="manual", tag="manual")
    rec = train_one(cfg, verbose=True)
    print(json.dumps({k: rec[k] for k in ("model", "model_size", "params_train", "params_deploy", "macs", "val_acc", "test_acc", "test_acc_tta", "epoch_time_median_s", "imgs_per_s", "train_time_s", "peak_mem_train_mib")}, indent=1))


if __name__ == "__main__":
    main()
