# -*- coding: utf-8 -*-
"""Menyiapkan Tiny-ImageNet em resolucao NATIVA 64x64 ("tin64", README 30.165) de data/tiny-imagenet-200.zip -> data/tin64_png.npz.

Identica a prepare_tin32.py em tudo, exceto que NAO reduz as imagens: mesmas listas ordenadas, mesmos rotulos, mesmo conjunto de teste (as 10.000 imagens rotuladas da validacao oficial; o conjunto 'test' oficial nao tem rotulos).
A divisao treino/validacao (10.000 de validacao interna, benih 2026) e feita por common.split_indices, igual a tin32. Formato: xtr, ytr, xte, yte (NHWC uint8, rotulos int64), classes (wnid ordenados).
Aprox. 1,2 GB em memoria; roda em uma unica CPU, seguro de repetir (reescreve com o mesmo conteudo). Uso (em code/): python prepare_tin64.py"""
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
OUT = DATA / "tin64_png.npz"
P = "tiny-imagenet-200/"


def load_img(zf: zipfile.ZipFile, name: str) -> np.ndarray:
    im = Image.open(io.BytesIO(zf.read(name))).convert("RGB")
    assert im.size == (64, 64), (name, im.size)
    return np.asarray(im, dtype=np.uint8)


def main() -> None:
    zf = zipfile.ZipFile(ZIP)
    names = zf.namelist()
    wnids = sorted(zf.read(P + "wnids.txt").decode().split())
    assert len(wnids) == 200
    cid = {w: i for i, w in enumerate(wnids)}
    tr = sorted(n for n in names if "/train/" in n and n.endswith(".JPEG"))
    assert len(tr) == 100_000, len(tr)
    xtr = np.empty((len(tr), 64, 64, 3), np.uint8)
    ytr = np.empty(len(tr), np.int64)
    for i, n in enumerate(tr):
        xtr[i] = load_img(zf, n)
        ytr[i] = cid[n.split("/")[-3]]
        if i % 20000 == 0:
            print(f"treino {i}/{len(tr)}", flush=True)
    ann = [ln.split("\t") for ln in zf.read(P + "val/val_annotations.txt").decode().strip().splitlines()]
    ann.sort(key=lambda a: a[0])
    xte = np.empty((len(ann), 64, 64, 3), np.uint8)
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
