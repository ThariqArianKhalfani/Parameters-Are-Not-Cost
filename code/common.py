# -*- coding: utf-8 -*-
"""Utilitas umum: data, pembagian, augmentasi di GPU, evaluasi (README bagian 3 dan 6).

Data dimuat sekali ke tensor uint8; seluruh pipeline (normalisasi, crop, flip, Cutout, MixUp, CutMix) berjalan di perangkat tempat data berada,
sehingga pada mode 'gpu' tidak ada DataLoader dan tidak ada transfer per batch (gagasan dari arXiv 2404.00498).
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import sys

import numpy as np

try:
    import torch
    import torch.nn.functional as F
except OSError as _e:      # README 30.78: o Smart App Control do Windows bloqueou a DLL do torch (nao assinada); analises estatisticas e geracao de documentos nao precisam do torch. Treino e medicoes de GPU continuam exigindo-o e falharao de forma explicita.
    torch = None
    F = None
    print(f"[common] AVISO: torch indisponivel ({str(_e)[:90]}...); somente analises sem GPU funcionam", file=sys.stderr, flush=True)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
SPLIT_SEED = 2026
N_VAL = {"cifar10": 5000, "cifar100": 5000, "fmnist": 6000, "tin32": 10000, "mnist": 6000, "kmnist": 6000, "svhn": 7000, "eurosat": 2160, "gtsrb": 2664, "bloodmnist": 1712, "retinamnist": 120, "dermamnist": 1003, "organcmnist": 2392, "organsmnist": 2452, "octmnist": 10832, "pathmnist": 10004, "tissuemnist": 23640, "imagenette": 947, "pets": 368, "stl10": 500}
NUM_CLASSES = {"cifar10": 10, "cifar100": 100, "fmnist": 10, "tin32": 200, "mnist": 10, "kmnist": 10, "svhn": 10, "eurosat": 10, "gtsrb": 43, "bloodmnist": 8, "retinamnist": 5, "dermamnist": 7, "organcmnist": 11, "organsmnist": 11, "octmnist": 4, "pathmnist": 9, "tissuemnist": 8, "imagenette": 10, "pets": 37, "stl10": 10}
IN_CH = {"cifar10": 3, "cifar100": 3, "fmnist": 1, "tin32": 3, "mnist": 1, "kmnist": 1, "svhn": 3, "eurosat": 3, "gtsrb": 3, "bloodmnist": 3, "retinamnist": 3, "dermamnist": 3, "organcmnist": 1, "organsmnist": 1, "octmnist": 1, "pathmnist": 3, "tissuemnist": 1, "imagenette": 3, "pets": 3, "stl10": 3}
SIZE = {"cifar10": 32, "cifar100": 32, "fmnist": 28, "tin32": 32, "mnist": 28, "kmnist": 28, "svhn": 32, "eurosat": 32, "gtsrb": 32, "bloodmnist": 28, "retinamnist": 28, "dermamnist": 28, "organcmnist": 28, "organsmnist": 28, "octmnist": 28, "pathmnist": 28, "tissuemnist": 28, "imagenette": 32, "pets": 32, "stl10": 32}      # tin32 = Tiny-ImageNet 32x32 (README 30.2; prepare_tin32.py)
# dataset tambahan (README 30.45): data/<nama>_png.npz dibuat oleh prepare_datasets.py (eurosat 64->32 px; gtsrb dipotong ROI lalu 32 px; bloodmnist 28 px RGB)
NEW_NPZ = ("mnist", "kmnist", "svhn", "eurosat", "gtsrb", "bloodmnist", "retinamnist", "dermamnist", "organcmnist", "organsmnist", "octmnist", "pathmnist", "tissuemnist", "imagenette", "pets", "stl10")
# XS64 (README 30.165): Tiny-ImageNet em resolucao NATIVA 64x64 ("tin64"; data/tin64_png.npz criado por prepare_tin64.py); mesma divisao de tin32 (10.000 de validacao, benih 2026); os registros antigos nao mudam
N_VAL["tin64"], NUM_CLASSES["tin64"], IN_CH["tin64"], SIZE["tin64"] = 10000, 200, 3, 64


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ------------------------------------------------------------------------------------------------ data
def _raw(name: str):
    """Muat data mentah lewat torchvision dengan download=False: torchvision memeriksa md5 berkas CIFAR sebelum memuat."""
    if name == "tin32" and not (DATA / "tin32_png.npz").exists():
        raise FileNotFoundError("data/tin32_png.npz tidak ada; jalankan prepare_tin32.py")
    if name == "tin64" and not (DATA / "tin64_png.npz").exists():
        raise FileNotFoundError("data/tin64_png.npz tidak ada; jalankan prepare_tin64.py")
    if name in NEW_NPZ and not (DATA / f"{name}_png.npz").exists():
        raise FileNotFoundError(f"data/{name}_png.npz tidak ada; jalankan prepare_datasets.py")
    if name in ("cifar10", "cifar100", "tin32", "tin64") + NEW_NPZ and (DATA / f"{name}_png.npz").exists():
        z = np.load(DATA / f"{name}_png.npz")          # mirror fast.ai (PNG lossless); lihat prepare_data.py dan README 12.2
        return (torch.from_numpy(z["xtr"]).permute(0, 3, 1, 2).contiguous(), torch.from_numpy(z["ytr"]).long(),
                torch.from_numpy(z["xte"]).permute(0, 3, 1, 2).contiguous(), torch.from_numpy(z["yte"]).long())
    from torchvision import datasets

    if name == "fmnist":
        tr = datasets.FashionMNIST(str(DATA), train=True, download=False)
        te = datasets.FashionMNIST(str(DATA), train=False, download=False)
        return tr.data.unsqueeze(1).contiguous(), tr.targets.clone().long(), te.data.unsqueeze(1).contiguous(), te.targets.clone().long()
    cls = datasets.CIFAR10 if name == "cifar10" else datasets.CIFAR100
    tr, te = cls(str(DATA), train=True, download=False), cls(str(DATA), train=False, download=False)
    xtr = torch.from_numpy(tr.data).permute(0, 3, 1, 2).contiguous()
    xte = torch.from_numpy(te.data).permute(0, 3, 1, 2).contiguous()
    return xtr, torch.tensor(tr.targets, dtype=torch.long), xte, torch.tensor(te.targets, dtype=torch.long)


def split_indices(name: str, n: int, split_seed: int = 0):
    """Permutasi tetap (benih 2026); n_val pertama = validasi, sisanya = latih. Disimpan agar identik antar proses.
    split_seed > 0 (README 30.173, revisi R5): permutasi lain (benih 2026 + 1000 * split_seed), arsip terpisah; split_seed = 0 tidak berubah."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    f = RESULTS / (f"split_{name}.npz" if split_seed == 0 else f"split_{name}_ss{split_seed}.npz")
    if f.exists():
        z = np.load(f)
        return z["train"], z["val"]
    perm = np.random.RandomState(SPLIT_SEED + 1000 * split_seed).permutation(n)
    nv = N_VAL[name]
    np.savez(f, train=perm[nv:], val=perm[:nv])
    return perm[nv:], perm[:nv]


def load_dataset(name: str, device, split_seed: int = 0) -> dict:
    xtr, ytr, xte, yte = _raw(name)
    itr, iva = split_indices(name, len(xtr), split_seed)
    itr, iva = torch.from_numpy(itr), torch.from_numpy(iva)
    x_train, y_train, x_val, y_val = xtr[itr], ytr[itr], xtr[iva], ytr[iva]
    xf = x_train.float() / 255.0
    mean, std = xf.mean((0, 2, 3)), xf.std((0, 2, 3))
    d = {"xtr": x_train, "ytr": y_train, "xva": x_val, "yva": y_val, "xte": xte, "yte": yte, "mean": mean, "std": std}
    return {k: v.to(device) for k, v in d.items()}


def test_labels(name: str) -> np.ndarray:
    """Rotulos do conjunto de teste SEM torch (README 30.78: o Smart App Control bloqueou o torch; a acuracia balanceada das analises so precisa dos rotulos). Mesmos valores de antes: o mesmo arquivo _png.npz (campo yte) ou o IDX do Fashion-MNIST."""
    f = DATA / f"{name}_png.npz"
    if f.exists():
        return np.load(f)["yte"].astype(np.int64)
    if name == "fmnist":
        return np.frombuffer((DATA / "FashionMNIST" / "raw" / "t10k-labels-idx1-ubyte").read_bytes(), dtype=np.uint8, offset=8).astype(np.int64)
    return _raw(name)[3].numpy()


def normalize(xb_u8: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (xb_u8.float().div_(255.0) - mean.view(1, -1, 1, 1)) / std.view(1, -1, 1, 1)


# ------------------------------------------------------------------------------------------------ augmentasi (device-agnostik)
def random_crop_flip(x: torch.Tensor, pad: int = 4, flip: bool = True) -> torch.Tensor:
    """Crop acak (padding refleksi) dan flip horizontal acak, per sampel, tanpa loop. flip=False (aug "crop", README 30.46): hanya crop, untuk angka, huruf dan rambu yang maknanya berubah bila dicerminkan; jalur flip=True tidak berubah sedikit pun (urutan angka acak sama)."""
    b, c, h, w = x.shape
    dev = x.device
    xp = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    i = torch.randint(0, 2 * pad + 1, (b,), device=dev)
    j = torch.randint(0, 2 * pad + 1, (b,), device=dev)
    rows = (i[:, None] + torch.arange(h, device=dev)[None, :])[:, None, :, None]
    cols = (j[:, None] + torch.arange(w, device=dev)[None, :])[:, None, None, :]
    out = xp[torch.arange(b, device=dev)[:, None, None, None], torch.arange(c, device=dev)[None, :, None, None], rows, cols]
    if not flip:
        return out
    do_flip = torch.rand(b, device=dev) < 0.5
    return torch.where(do_flip[:, None, None, None], out.flip(3), out)


def cutout(x: torch.Tensor, size: int = 8) -> torch.Tensor:
    b, c, h, w = x.shape
    dev = x.device
    cy = torch.randint(0, h, (b,), device=dev)[:, None, None]
    cx = torch.randint(0, w, (b,), device=dev)[:, None, None]
    ys = torch.arange(h, device=dev)[None, :, None]
    xs = torch.arange(w, device=dev)[None, None, :]
    half = size // 2
    m = (ys >= cy - half) & (ys < cy + half) & (xs >= cx - half) & (xs < cx + half)
    return x.masked_fill(m[:, None], 0.0)


def mixup(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.2):
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1.0 - lam) * x[idx], y, y[idx], lam


def cutmix(x: torch.Tensor, y: torch.Tensor, alpha: float = 1.0):
    b, c, h, w = x.shape
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(b, device=x.device)
    r = math.sqrt(1.0 - lam)
    ch, cw = int(h * r), int(w * r)
    cy, cx = np.random.randint(h), np.random.randint(w)
    y1, y2, x1, x2 = max(cy - ch // 2, 0), min(cy + ch // 2, h), max(cx - cw // 2, 0), min(cx + cw // 2, w)
    x = x.clone()
    x[:, :, y1:y2, x1:x2] = x[idx][:, :, y1:y2, x1:x2]
    lam = 1.0 - ((y2 - y1) * (x2 - x1)) / float(h * w)
    return x, y, y[idx], lam


# ------------------------------------------------------------------------------------------------ evaluasi
@(torch.no_grad() if torch is not None else (lambda f: f))      # README 30.78: sem torch (bloqueio do Smart App Control) o modulo ainda importa; evaluate() so roda com torch
def evaluate(model, x_u8, y, mean, std, bs: int = 1000, tta: bool = False, channels_last: bool = False, amp: str = "bf16"):
    """Akurasi top-1 (persen) dan prediksi (uint8). TTA = rata-rata logit gambar asli dan cerminan horizontalnya."""
    model.eval()
    dev = next(model.parameters()).device
    mean, std = mean.to(dev), std.to(dev)
    preds = []
    for i in range(0, len(x_u8), bs):
        x = normalize(x_u8[i:i + bs].to(dev), mean, std)
        if channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(amp == "bf16")):
            lo = model(x).float()
            if tta:
                lo = lo + model(x.flip(3)).float()
        preds.append(lo.argmax(1))
    p = torch.cat(preds)
    acc = (p == y.to(dev)).float().mean().item() * 100.0
    return acc, p.to(torch.uint8).cpu().numpy()
