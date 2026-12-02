# -*- coding: utf-8 -*-
"""Surgical-training, langkah 1: DIAGNOSIS dengan membaca bobot checkpoint langsung (README 18). Hanya membaca; tidak mengubah apa pun.
Semua statistik aktivasi/keluaran dihitung pada VALIDASI (5.000 gambar) atau gambar latih; set uji TIDAK disentuh di skrip ini. CPU saja (agar tidak mengganggu pelatihan di GPU).
Penggunaan: python surgery_diag.py <nama_ckpt.pt>"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
torch.set_num_threads(3)

from common import RESULTS, load_dataset, normalize  # noqa: E402
from infer import load_ckpt  # noqa: E402


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def logits_of(model, x_u8, mean, std, bs=250):
    outs = []
    for i in range(0, len(x_u8), bs):
        outs.append(model(normalize(x_u8[i:i + bs], mean, std)).float())
    return torch.cat(outs)


def main(name: str) -> None:
    path = RESULTS / "ckpt" / name
    print("berkas:", path.name, "| sha256:", sha256(path)[:16], "...")
    model, cfg, info = load_ckpt(str(path), "cpu")
    data = load_dataset(cfg["dataset"], torch.device("cpu"))
    mean, std = data["mean"], data["std"]
    nc = info["num_classes"]
    sd = model.state_dict()
    print(f"model {info['name']} ukuran {info['size']} blok {info['blocks']} | {info['params_deploy']:,} parameter | latih {cfg['epochs']} epoch, lr {cfg['lr']}, wd {cfg['wd']}")

    # ---- A. bobot: filter konvolusi yang hampir mati
    print("\n[A] FILTER KONVOLUSI (norma L2 per filter keluaran; 'mati' = norma < 5% median)")
    for k, v in sd.items():
        if v.ndim == 4:
            n = v.flatten(1).norm(dim=1)
            alive = n[n > 0.1]                      # median dihitung dari filter yang HIDUP: median seluruh filter tercemar bila banyak filter mati (bug pertama: 27, seharusnya 35)
            med = alive.median() if len(alive) else n.median()
            dead = int((n < 0.05 * med).sum())
            print(f"  {k:<34} {str(tuple(v.shape)):<18} norma median {float(med):.3f} min {float(n.min()):.3f} maks {float(n.max()):.3f}  filter mati: {dead}/{len(n)}")

    # ---- B. BN: gamma kecil, running var
    print("\n[B] BATCHNORM (gamma = skala; 'kecil' = |gamma| < 0.05)")
    n_small = tot = 0
    for k, v in sd.items():
        if k.endswith(".weight") and v.ndim == 1 and (k.replace(".weight", ".running_var") in sd):
            small = int((v.abs() < 0.05).sum()); n_small += small; tot += len(v)
    print(f"  total kanal BN {tot}, gamma kecil: {n_small} ({100 * n_small / max(1, tot):.1f}%)")

    # ---- C. aktivasi: kanal yang tidak pernah menyala (pasca-BN->ReLU) dan selisih statistik BN (running vs data bersih)
    print("\n[C] STATISTIK BN: running (hasil latih dengan augmentasi) vs statistik data BERSIH latih (500 gambar tanpa augmentasi)")
    bns = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.BatchNorm2d)]
    stats: dict = {}

    def hook(name):
        def f(mod, inp, out):
            x = inp[0]
            stats.setdefault(name, []).append((x.mean((0, 2, 3)), x.var((0, 2, 3), unbiased=False)))
        return f

    hs = [m.register_forward_hook(hook(n)) for n, m in bns]
    xs = normalize(data["xtr"][:500], mean, std)
    model.eval()
    with torch.no_grad():
        model(xs)
    for h in hs: h.remove()
    rel_m, rel_v = [], []
    for n, m in bns:
        bm, bv = stats[n][0]
        rel_m.append(float(((m.running_mean - bm).abs() / (bv.sqrt() + 1e-5)).mean()))
        rel_v.append(float((m.running_var / (bv + 1e-8)).log().abs().mean()))
    import statistics as st
    print(f"  {len(bns)} lapisan BN | selisih rata-rata |mean_running - mean_bersih|/std: median {st.median(rel_m):.3f}, maks {max(rel_m):.3f} | rata-rata |ln(var_running/var_bersih)|: median {st.median(rel_v):.3f}, maks {max(rel_v):.3f}")
    worst = sorted(zip(rel_v, [n for n, _ in bns]), reverse=True)[:3]
    print("  BN dengan selisih varians terbesar:", [(n, round(v, 3)) for v, n in worst])

    # ---- D. keluaran pada VALIDASI
    print("\n[D] KELUARAN pada VALIDASI (5.000 gambar)")
    lg = logits_of(model, data["xva"], mean, std)
    yv = data["yva"]
    pred = lg.argmax(1)
    acc = float((pred == yv).float().mean()) * 100
    print(f"  akurasi validasi (CPU fp32): {acc:.2f}% | catatan latih (GPU bf16): lihat runs_*.jsonl")
    cnt_true = torch.bincount(yv, minlength=nc).float()
    cnt_pred = torch.bincount(pred, minlength=nc).float()
    over = (cnt_pred / cnt_true)
    top_over = torch.topk(over, 3); top_under = torch.topk(-over, 3)
    print(f"  rasio jumlah prediksi/jumlah benar per kelas: min {float(over.min()):.2f} maks {float(over.max()):.2f}")
    print("  kelas paling BERLEBIH diprediksi:", [(int(i), round(float(v), 2)) for v, i in zip(top_over.values, top_over.indices)], "| paling KURANG:", [(int(i), round(float(-v), 2)) for v, i in zip(top_under.values, top_under.indices)])
    pc = torch.stack([((pred == c) & (yv == c)).sum() / max(1, (yv == c).sum()) for c in range(nc)]) * 100
    w = torch.topk(-pc, min(5, nc))
    print("  akurasi per kelas terendah:", [(int(i), round(float(-v), 1)) for v, i in zip(w.values, w.indices)], "| tertinggi:", round(float(pc.max()), 1))
    p = lg.softmax(1)
    conf = p.max(1).values
    ece = 0.0
    for lo in torch.linspace(0, 0.9, 10):
        m = (conf > lo) & (conf <= lo + 0.1)
        if m.any():
            ece += float(m.float().mean()) * abs(float((pred[m] == yv[m]).float().mean()) - float(conf[m].mean()))
    print(f"  ECE (kalibrasi): {ece * 100:.2f} poin | keyakinan rata-rata {float(conf.mean()) * 100:.1f}% vs akurasi {acc:.1f}%")
    cm = torch.zeros(nc, nc, dtype=torch.long)
    for t, q in zip(yv, pred): cm[t, q] += 1
    off = cm.clone(); off.fill_diagonal_(0)
    top = torch.topk(off.flatten(), 5)
    print("  pasangan paling sering tertukar (benar->prediksi: jumlah):", [(int(i // nc), int(i % nc), int(v)) for v, i in zip(top.values, top.indices)])

    # ---- E. lapisan terakhir (FC)
    fc = [(k, v) for k, v in sd.items() if v.ndim == 2]
    if fc:
        k, w2 = fc[-1]
        b = sd.get(k.replace("weight", "bias"))
        print(f"\n[E] LAPISAN KLASIFIKASI {k} {tuple(w2.shape)}: norma baris median {float(w2.norm(dim=1).median()):.3f} (min {float(w2.norm(dim=1).min()):.3f}, maks {float(w2.norm(dim=1).max()):.3f})"
              + (f" | bias: rentang [{float(b.min()):.3f}, {float(b.max()):.3f}], simpangan baku {float(b.std()):.3f}" if b is not None else ""))
    # tensor khusus (mis. alpha ThriftyRes / shortcut)
    for k, v in sd.items():
        if v.ndim == 1 and "alpha" in k.lower():
            print(f"  {k}: {tuple(v.shape)} min {float(v.min()):.3f} maks {float(v.max()):.3f}")
    out = RESULTS / "surgery" / f"diag_{name.replace('.pt', '')}.json"
    out.write_text(json.dumps({"ckpt": name, "sha256": sha256(path), "val_acc_cpu_fp32": acc, "ece_pts": ece * 100, "bn_var_gap_median": st.median(rel_v), "bn_mean_gap_median": st.median(rel_m)}, indent=1), encoding="utf-8")
    print("\ndiagnosis disimpan:", out)


if __name__ == "__main__":
    main(sys.argv[1])
