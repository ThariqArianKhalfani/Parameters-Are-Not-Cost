# -*- coding: utf-8 -*-
"""Unduh dataset publik tambahan untuk benchmark (README 30.45): MNIST, KMNIST, SVHN, EuroSAT, GTSRB (lewat torchvision, md5 diperiksa torchvision) dan BloodMNIST (MedMNIST v3, Zenodo).
Setiap dataset di folder SENDIRI di data/_novos/<nama>/ (berkas unduhan tidak dipercaya: dibaca hanya oleh prepare_datasets.py dengan python -I). Idempoten: yang sudah ada dilewati.
Menulis data/_novos/inventario.json (ukuran dan md5 berkas yang diunduh). Pemakaian (python penandatangan dasar):  python -I download_datasets.py"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

from torchvision import datasets  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data" / "_novos"
BLOOD_URL = "https://zenodo.org/records/10519652/files/bloodmnist.npz"


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def files_of(d: Path):
    return [p for p in sorted(d.rglob("*")) if p.is_file()]


def main():
    D.mkdir(parents=True, exist_ok=True)
    inv_f = D / "inventario.json"
    inv = json.loads(inv_f.read_text(encoding="utf-8")) if inv_f.exists() else {}
    jobs = {
        "mnist": lambda r: (datasets.MNIST(str(r), train=True, download=True), datasets.MNIST(str(r), train=False, download=True)),
        "kmnist": lambda r: (datasets.KMNIST(str(r), train=True, download=True), datasets.KMNIST(str(r), train=False, download=True)),
        "svhn": lambda r: (datasets.SVHN(str(r), split="train", download=True), datasets.SVHN(str(r), split="test", download=True)),
        "eurosat": lambda r: datasets.EuroSAT(str(r), download=True),
        "gtsrb": lambda r: (datasets.GTSRB(str(r), split="train", download=True), datasets.GTSRB(str(r), split="test", download=True)),
    }
    for name, fn in jobs.items():
        r = D / name
        if inv.get(name, {}).get("ok"):
            print(f"{name}: sudah ada; lewati", flush=True)
            continue
        r.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        try:
            fn(r)
            fs = files_of(r)
            inv[name] = {"ok": True, "detik": round(time.time() - t0, 1), "n_berkas": len(fs), "MB": round(sum(p.stat().st_size for p in fs) / 1e6, 1), "fonte": "torchvision (md5 diperiksa oleh torchvision)"}
            print(f"{name}: OK {inv[name]['MB']} MB, {inv[name]['n_berkas']} berkas, {inv[name]['detik']} s", flush=True)
        except Exception as e:  # noqa: BLE001
            inv[name] = {"ok": False, "erro": f"{type(e).__name__}: {str(e)[:200]}"}
            print(f"{name}: GAGAL {inv[name]['erro']}", flush=True)
        inv_f.write_text(json.dumps(inv, indent=1, ensure_ascii=False), encoding="utf-8")
    # BloodMNIST (npz tunggal; md5 dicatat, tidak ada md5 resmi yang dapat diperiksa dari sini)
    r = D / "bloodmnist"
    f = r / "bloodmnist.npz"
    if not inv.get("bloodmnist", {}).get("ok"):
        r.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        try:
            urllib.request.urlretrieve(BLOOD_URL, f)
            inv["bloodmnist"] = {"ok": True, "detik": round(time.time() - t0, 1), "MB": round(f.stat().st_size / 1e6, 1), "md5": md5(f), "fonte": BLOOD_URL}
            print(f"bloodmnist: OK {inv['bloodmnist']['MB']} MB md5 {inv['bloodmnist']['md5']}", flush=True)
        except Exception as e:  # noqa: BLE001
            inv["bloodmnist"] = {"ok": False, "erro": f"{type(e).__name__}: {str(e)[:200]}"}
            print(f"bloodmnist: GAGAL {inv['bloodmnist']['erro']}", flush=True)
        inv_f.write_text(json.dumps(inv, indent=1, ensure_ascii=False), encoding="utf-8")
    print("selesai:", {k: v.get("ok") for k, v in inv.items()}, flush=True)


if __name__ == "__main__":
    main()
