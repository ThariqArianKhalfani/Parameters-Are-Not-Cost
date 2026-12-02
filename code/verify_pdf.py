# -*- coding: utf-8 -*-
"""Pemeriksaan cepat PDF naskah: jumlah halaman, nama penulis di halaman 1, sisa [TBD, halaman hampir kosong tanpa gambar, dan halaman tempat tabel/gambar jatuh.
Pemakaian: uv run --with pymupdf python -X utf8 verify_pdf.py naskah.pdf [--png folder]   (opsional: simpan PNG 70 dpi tiap halaman untuk dilihat)
"""
import os
import re
import sys
import warnings

warnings.filterwarnings("ignore")
import pymupdf  # noqa: E402

pdf = sys.argv[1]
png = sys.argv[sys.argv.index("--png") + 1] if "--png" in sys.argv else None
doc = pymupdf.open(pdf)
n = len(doc)
tot_tbd = 0
print(f"halaman: {n}")
for i, p in enumerate(doc):
    t = " ".join(p.get_text().split())
    imgs = len(p.get_images())
    tbd = len(re.findall(r"\[TBD", t))
    tot_tbd += tbd
    marks = [m for m in re.findall(r"(?:Table \d+\.|Fig\. \d+\.)", t)]
    flag = ""
    if len(t) < 600 and imgs == 0 and i != n - 1:
        flag = "  <-- HAMPIR KOSONG"
    print(f"  h{i + 1:02d}: {len(t):5d} karakter, {imgs} gambar, [TBD {tbd}, {marks}{flag}")
    if png:
        os.makedirs(png, exist_ok=True)
        p.get_pixmap(dpi=70).save(os.path.join(png, f"p{i + 1:02d}.png"))
first = " ".join(doc[0].get_text().split())
print("penulis 'Thariq Arian Khalfani' di halaman 1:", "Thariq Arian Khalfani" in first)
print("sisa [TBD terlihat di PDF:", tot_tbd)
