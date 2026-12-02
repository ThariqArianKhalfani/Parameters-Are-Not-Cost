# -*- coding: utf-8 -*-
"""Menyiapkan Tiny-ImageNet 32x32 ("tin32", README 30.2) dari berkas lokal data/tiny-imagenet-200.zip -> data/tin32_png.npz.

Tiny-ImageNet: 200 kelas, 500 gambar latih per kelas (100.000), 50 gambar validasi resmi per kelas (10.000; berlabel). Set 'test' resmi tidak berlabel
dan TIDAK dipakai. Konvensi kami (sama dengan CIFAR): 'latih' resmi = sumber latih+validasi internal kami (pembagian tetap seed 2026, 10.000 validasi
internal), dan 'validasi resmi' dipakai sebagai set UJI (dibaca sekali per run).
Pengecilan 64x64 -> 32x32: rata-rata 2x2 (filter BOX, Pillow), tanpa penajaman; urutan berkas diurutkan secara leksikografis (deterministik).
Format keluaran sama dengan data CIFAR kami: xtr, ytr, xte, yte (NHWC uint8, label int64), classes (wnid terurut).
Dijalankan SATU proses, prioritas rendah; aman diulang (menimpa keluaran dengan isi yang sama).
"""
from __future__ import annotations

import hashlib
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

DATA = Path(__file__).resolve().parent.parent / "data"
ZIP = DATA / "tiny-imagenet-200.zip"
OUT = DATA / "tin32_png.npz"
P = "tiny-imagenet-200/"


def load_img(zf: zipfile.ZipFile, name: str) -> np.ndarray:
    im = Image.open(io.BytesIO(zf.read(name))).convert("RGB")
    assert im.size == (64, 64), (name, im.size)
    return np.asarray(im.resize((32, 32), Image.BOX), dtype=np.uint8)


def main() -> None:
    zf = zipfile.ZipFile(ZIP)
    names = zf.namelist()
    wnids = sorted(zf.read(P + "wnids.txt").decode().split())
    assert len(wnids) == 200
    cid = {w: i for i, w in enumerate(wnids)}
    tr = sorted(n for n in names if "/train/" in n and n.endswith(".JPEG"))
    assert len(tr) == 100_000, len(tr)
    xtr = np.empty((len(tr), 32, 32, 3), np.uint8)
    ytr = np.empty(len(tr), np.int64)
    for i, n in enumerate(tr):
        xtr[i] = load_img(zf, n)
        ytr[i] = cid[n.split("/")[-3]]
        if i % 20000 == 0:
            print(f"latih {i}/{len(tr)}", flush=True)
    ann = [ln.split("\t") for ln in zf.read(P + "val/val_annotations.txt").decode().strip().splitlines()]
    ann.sort(key=lambda a: a[0])
    xte = np.empty((len(ann), 32, 32, 3), np.uint8)
    yte = np.empty(len(ann), np.int64)
    for i, a in enumerate(ann):
        xte[i] = load_img(zf, P + "val/images/" + a[0])
        yte[i] = cid[a[1]]
    assert len(ann) == 10_000
    assert np.bincount(ytr, minlength=200).min() == 500 and np.bincount(yte, minlength=200).min() == 50
    np.savez_compressed(OUT, xtr=xtr, ytr=ytr, xte=xte, yte=yte, classes=np.array(wnids))
    h = hashlib.sha256()
    for a in (xtr, ytr, xte, yte):
        h.update(a.tobytes())
    print("tersimpan", OUT, "xtr", xtr.shape, "xte", xte.shape, "sha256(isi)", h.hexdigest(), flush=True)


if __name__ == "__main__":
    sys.exit(main())
