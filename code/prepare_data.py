# -*- coding: utf-8 -*-
"""Siapkan CIFAR-10/100 dari mirror fast.ai (S3; PNG lossless dari data asli) menjadi array uint8 di data/<nama>_png.npz.

Server asli (Toronto) menolak atau menahan koneksi pada 2026-11-04, jadi sumber ini dipakai; md5 torchvision TIDAK dapat dipakai untuk PNG.
Penggantinya (dicatat di README): jumlah gambar per kelas, bentuk, dan statistik piksel per kanal yang dibandingkan dengan nilai baku CIFAR.
Urutan label = urutan alfabetis nama kelas, yang identik dengan urutan label asli CIFAR-10 dan CIFAR-100.
"""
from __future__ import annotations

import hashlib
import io
import tarfile
import time
import urllib.request
from collections import Counter

import numpy as np
from PIL import Image

from common import DATA

SRC = {"cifar10": ("cifar10_fastai.tgz", "https://s3.amazonaws.com/fast-ai-imageclas/cifar10.tgz", 10, 5000, 1000, 1),
       "cifar100": ("cifar100_fastai.tgz", "https://s3.amazonaws.com/fast-ai-imageclas/cifar100.tgz", 100, 500, 100, 2)}   # offset 2: cifar100/<split>/<superkelas>/<kelas halus>/gambar.png
# Statistik baku yang lazim dipakai untuk CIFAR (rata-rata, simpangan baku per kanal RGB); hanya pemeriksaan kewajaran.
STD_REF = {"cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)), "cifar100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762))}


def expected_size(url: str) -> int:
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
        return int(r.headers["Content-Length"])


def convert(name: str) -> None:
    fname, url, ncls, n_tr, n_te, off = SRC[name]
    f = DATA / fname
    want = expected_size(url)
    while (f.stat().st_size if f.exists() else 0) < want:
        print(f"menunggu {fname}: {(f.stat().st_size if f.exists() else 0) / 2**20:.1f} / {want / 2**20:.1f} MiB", flush=True)
        time.sleep(20)
    assert f.stat().st_size == want, f"ukuran {fname} tidak cocok"
    md5 = hashlib.md5(f.read_bytes()).hexdigest()
    items = {"train": [], "test": []}
    with tarfile.open(f) as tar:
        for m in tar:
            if not m.isfile() or not m.name.lower().endswith(".png"):
                continue
            parts = m.name.replace("\\", "/").split("/")
            split = next((p for p in parts if p in ("train", "test")), None)
            if split is None:
                continue
            items[split].append((parts[parts.index(split) + off], parts[-1], tar.extractfile(m).read()))
    classes = sorted({c for c, _, _ in items["train"]})
    assert len(classes) == ncls, f"jumlah kelas {len(classes)} != {ncls}"
    cid = {c: i for i, c in enumerate(classes)}

    def arrays(lst):
        lst = sorted(lst, key=lambda t: (cid[t[0]], t[1]))
        x = np.stack([np.array(Image.open(io.BytesIO(b)).convert("RGB")) for _, _, b in lst]).astype(np.uint8)
        return x, np.array([cid[c] for c, _, _ in lst], dtype=np.int64)

    xtr, ytr = arrays(items["train"])
    xte, yte = arrays(items["test"])
    ctr, cte = Counter(ytr.tolist()), Counter(yte.tolist())
    assert xtr.shape == (ncls * n_tr, 32, 32, 3) and xte.shape == (ncls * n_te, 32, 32, 3), (xtr.shape, xte.shape)
    assert set(ctr.values()) == {n_tr} and set(cte.values()) == {n_te}, "jumlah per kelas tidak seimbang"
    xf = xtr.astype("float64") / 255.0
    mean, std = xf.mean((0, 1, 2)), xf.std((0, 1, 2))
    ref_m, ref_s = STD_REF[name]
    dm, ds = float(np.abs(mean - ref_m).max()), float(np.abs(std - ref_s).max())
    np.savez(DATA / f"{name}_png.npz", xtr=xtr, ytr=ytr, xte=xte, yte=yte, classes=np.array(classes))
    print(f"{name}: arsip md5 {md5} ({want:,} byte) | latih {len(xtr)}, uji {len(xte)}, kelas {ncls}, per kelas {n_tr}/{n_te} | rata-rata {mean.round(4).tolist()}, simpangan {std.round(4).tolist()} | "
          f"selisih maks terhadap nilai baku: rata-rata {dm:.4f}, simpangan {ds:.4f} | kelas pertama/terakhir: {classes[0]}/{classes[-1]}", flush=True)
    assert dm < 0.002 and ds < 0.002, "statistik piksel menyimpang dari nilai baku CIFAR"


def main():
    for name in SRC:
        if not (DATA / f"{name}_png.npz").exists():
            convert(name)
        else:
            print(f"{name}: sudah ada", flush=True)
    (DATA / ".cifar_ready").write_text("ok", encoding="utf-8")


if __name__ == "__main__":
    main()
