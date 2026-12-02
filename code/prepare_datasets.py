# -*- coding: utf-8 -*-
"""Ubah dataset tambahan di data/_novos/<nama>/ menjadi data/<nama>_png.npz (kunci xtr, ytr, xte, yte; uint8 NHWC; dibaca oleh common._raw) (README 30.45).
Dataset: mnist, kmnist, svhn (resmi), eurosat (tanpa pembagian resmi: 80/20 berstrata, benih 2026, 64x64 diperkecil ke 32x32 dengan rata-rata 2x2),
gtsrb (potong ROI dari berkas CSV resmi lalu ubah ke 32x32), bloodmnist (latih+validasi resmi digabung; uji resmi). Berkas unduhan dibaca dengan python -I (tidak dipercaya).
Menulis data/_novos/preparo.json (jumlah, bentuk, histogram kelas). Pemakaian: python -I prepare_datasets.py [nama ...]"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision import datasets  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data" / "_novos"
OUT = ROOT / "data"
SEED = 2026


def mnist_like(cls, name):
    r = str(D / name)
    tr, te = cls(r, train=True, download=False), cls(r, train=False, download=False)
    return tr.data.numpy()[..., None], tr.targets.numpy(), te.data.numpy()[..., None], te.targets.numpy()


def svhn():
    r = str(D / "svhn")
    tr, te = datasets.SVHN(r, split="train", download=False), datasets.SVHN(r, split="test", download=False)
    return tr.data.transpose(0, 2, 3, 1), np.asarray(tr.labels), te.data.transpose(0, 2, 3, 1), np.asarray(te.labels)


def eurosat():
    ds = datasets.EuroSAT(str(D / "eurosat"), download=False)
    xs, ys = [], []
    for path, lab in ds.samples:
        im = Image.open(path).convert("RGB")
        if im.size != (64, 64):
            raise ValueError(f"tamanho inesperado {im.size} em {path}")
        xs.append(np.asarray(im.resize((32, 32), Image.BOX), dtype=np.uint8))
        ys.append(lab)
    x, y = np.stack(xs), np.asarray(ys, dtype=np.int64)
    rs = np.random.RandomState(SEED + 1)
    te_idx = np.concatenate([rs.permutation(np.where(y == c)[0])[: int(round(0.2 * (y == c).sum()))] for c in range(int(y.max()) + 1)])
    mask = np.zeros(len(y), bool)
    mask[te_idx] = True
    return x[~mask], y[~mask], x[mask], y[mask]


def _read_gtsrb_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter=";"))


def _crop32(img_path, row):
    im = Image.open(img_path).convert("RGB")
    x1, y1, x2, y2 = int(row["Roi.X1"]), int(row["Roi.Y1"]), int(row["Roi.X2"]), int(row["Roi.Y2"])
    im = im.crop((max(0, x1), max(0, y1), min(im.size[0], x2 + 1), min(im.size[1], y2 + 1)))
    return np.asarray(im.resize((32, 32), Image.LANCZOS), dtype=np.uint8)


def gtsrb():
    root = D / "gtsrb"
    train_dir = next(p for p in root.rglob("Training") if p.is_dir())
    xs, ys = [], []
    for cdir in sorted(p for p in train_dir.iterdir() if p.is_dir()):
        csv_f = next(cdir.glob("GT-*.csv"))
        for row in _read_gtsrb_csv(csv_f):
            xs.append(_crop32(cdir / row["Filename"], row))
            ys.append(int(row["ClassId"]))
    gt = next(root.rglob("GT-final_test.csv"))
    img_dir = next(p for p in root.rglob("Images") if p.is_dir() and "Final_Test" in str(p))
    xt, yt = [], []
    for row in _read_gtsrb_csv(gt):
        xt.append(_crop32(img_dir / row["Filename"], row))
        yt.append(int(row["ClassId"]))
    return np.stack(xs), np.asarray(ys, dtype=np.int64), np.stack(xt), np.asarray(yt, dtype=np.int64)


def bloodmnist():
    z = np.load(D / "bloodmnist" / "bloodmnist.npz", allow_pickle=False)
    xtr = np.concatenate([z["train_images"], z["val_images"]])
    ytr = np.concatenate([z["train_labels"].reshape(-1), z["val_labels"].reshape(-1)])
    return xtr, ytr, z["test_images"], z["test_labels"].reshape(-1)


def medmnist(name):
    """MedMNIST 28x28 (Zenodo 10519652): latih + validasi resmi digabung (como bloodmnist; a validacao interna de N_VAL = tamanho da validacao oficial); uji resmi. Gambar abu-abu (N, 28, 28) ganha eixo de canal."""
    z = np.load(D / name / f"{name}.npz", allow_pickle=False)
    fix = lambda x: x[..., None] if x.ndim == 3 else x  # noqa: E731
    xtr = np.concatenate([fix(z["train_images"]), fix(z["val_images"])])
    ytr = np.concatenate([z["train_labels"].reshape(-1), z["val_labels"].reshape(-1)])
    print(f"  {name}: validacao oficial = {len(z['val_images'])} (N_VAL)", flush=True)
    return xtr, ytr, fix(z["test_images"]), z["test_labels"].reshape(-1)


B = D / "ondaB"


def _extrair(arq, destino):
    """Extrai um .tar.gz de dentro de data/_novos/ondaB com verificacao de caminhos (arquivos baixados nao sao confiaveis)."""
    import tarfile
    destino.mkdir(parents=True, exist_ok=True)
    with tarfile.open(B / arq) as t:
        for m in t.getmembers():
            alvo = (destino / m.name).resolve()
            if not str(alvo).startswith(str(destino.resolve())) or m.issym() or m.islnk():
                raise ValueError(f"membro suspeito no tar: {m.name}")
        t.extractall(destino)


def _quadrado32(path):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    l = min(w, h)
    im = im.crop(((w - l) // 2, (h - l) // 2, (w - l) // 2 + l, (h - l) // 2 + l))
    return np.asarray(im.resize((32, 32), Image.LANCZOS), dtype=np.uint8)


def imagenette():
    """Imagenette 160 px (fast.ai): 10 classes de ImageNet; latih oficial = pool; validacao oficial = uji; corte quadrado central e 32x32 (LANCZOS)."""
    raiz = B / "imagenette" / "imagenette2-160"
    if not raiz.exists():
        _extrair("imagenette2-160.tgz", B / "imagenette")
    cls = sorted(p.name for p in (raiz / "train").iterdir() if p.is_dir())
    out = []
    for split in ("train", "val"):
        xs, ys = [], []
        for i, c in enumerate(cls):
            for f in sorted((raiz / split / c).glob("*.JPEG")):
                xs.append(_quadrado32(f))
                ys.append(i)
        out += [np.stack(xs), np.asarray(ys, dtype=np.int64)]
    return out[0], out[1], out[2], out[3]


def pets():
    """Oxford-IIIT Pet (37 racas): trainval.txt oficial = pool; test.txt oficial = uji; corte quadrado central e 32x32 (LANCZOS)."""
    raiz = B / "pets"
    if not (raiz / "images").exists():
        _extrair("images.tar.gz", raiz)
    if not (raiz / "annotations").exists():
        _extrair("annotations.tar.gz", raiz)
    out = []
    for lista in ("trainval.txt", "test.txt"):
        xs, ys = [], []
        for linha in open(raiz / "annotations" / lista, encoding="utf-8"):
            if not linha.strip() or linha.startswith("#"):
                continue
            nome, cid = linha.split()[:2]
            xs.append(_quadrado32(raiz / "images" / f"{nome}.jpg"))
            ys.append(int(cid) - 1)
        out += [np.stack(xs), np.asarray(ys, dtype=np.int64)]
    return out[0], out[1], out[2], out[3]


def stl10():
    """STL-10 (96x96 -> 32x32 LANCZOS): split 'train' oficial (5.000) = pool; split 'test' oficial (8.000) = uji; as 100.000 imagens sem rotulo nao sao usadas."""
    raiz = B / "stl10"
    if not (raiz / "stl10_binary").exists():
        _extrair("stl10_binary.tar.gz", raiz)
    out = []
    for split in ("train", "test"):
        ds = datasets.STL10(str(raiz), split=split, download=False)
        xs = [np.asarray(Image.fromarray(np.transpose(a, (1, 2, 0))).resize((32, 32), Image.LANCZOS), dtype=np.uint8) for a in ds.data]
        out += [np.stack(xs), np.asarray(ds.labels, dtype=np.int64)]
    return out[0], out[1], out[2], out[3]


MEDMNIST_XX = ("retinamnist", "dermamnist", "organcmnist", "organsmnist", "octmnist", "pathmnist", "tissuemnist")


LOADERS = {"mnist": lambda: mnist_like(datasets.MNIST, "mnist"), "kmnist": lambda: mnist_like(datasets.KMNIST, "kmnist"), "svhn": svhn, "eurosat": eurosat, "gtsrb": gtsrb, "bloodmnist": bloodmnist, **{n: (lambda n=n: medmnist(n)) for n in MEDMNIST_XX}, "imagenette": imagenette, "pets": pets, "stl10": stl10}


def main():
    want = sys.argv[1:] or list(LOADERS)
    f = D / "preparo.json"
    info = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    for name in want:
        xtr, ytr, xte, yte = LOADERS[name]()
        assert xtr.dtype == np.uint8 and xte.dtype == np.uint8 and xtr.ndim == 4 and xte.ndim == 4, (name, xtr.dtype, xtr.shape)
        ytr, yte = np.asarray(ytr).astype(np.int64), np.asarray(yte).astype(np.int64)
        k = int(max(ytr.max(), yte.max())) + 1
        assert ytr.min() >= 0 and yte.min() >= 0, name
        np.savez(OUT / f"{name}_png.npz", xtr=xtr, ytr=ytr, xte=xte, yte=yte)
        info[name] = {"n_latih": int(len(xtr)), "n_uji": int(len(xte)), "bentuk": list(xtr.shape[1:]), "kelas": k, "hist_latih": np.bincount(ytr, minlength=k).tolist(), "hist_uji": np.bincount(yte, minlength=k).tolist(),
                      "piksel_rata2": float(xtr.mean()), "arquivo": f"data/{name}_png.npz"}
        print(f"{name}: latih {len(xtr)} uji {len(xte)} bentuk {xtr.shape[1:]} kelas {k}", flush=True)
        f.write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
