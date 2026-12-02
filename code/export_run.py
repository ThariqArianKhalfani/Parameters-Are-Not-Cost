# -*- coding: utf-8 -*-
"""Ekspor checkpoint ke format TERBUKA dan jalankan dalam bentuk paling efisien (README 19).
(1) weights.npz (float32, kunci = nama tensor) + manifest.json (bentuk, statistik, sha256) + MODEL_CARD.txt: terbaca tanpa torch (numpy saja).
(2) uji bolak-balik: bangun ulang model dari npz, keluaran harus sama persis dengan checkpoint.
(3) khusus 'thrifty': forward MURNI NUMPY (tanpa torch) dicocokkan dengan torch pada gambar validasi.
(4) bentuk efisien (GPU): BN difusikan, FP16, channels_last, CUDA graph batch tetap; akurasi uji dibandingkan dengan jalur FP32 eager; throughput dan latensi batch-1 (INDIKATIF bila GPU dibagi).
Set uji hanya dibaca untuk mengevaluasi ulang model yang SUDAH ada (bukan untuk memilih apa pun).
Penggunaan: python export_run.py <path ckpt> [<path ckpt> ...]"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import RESULTS, load_dataset, normalize  # noqa: E402
from infer import latency, load_ckpt, macs  # noqa: E402
from models import build, to_deploy  # noqa: E402


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


CARD_THRIFTY = """ARSITEKTUR thrifty (satu konvolusi 3x3 dipakai berulang) -- cara menjalankan dengan numpy saja:
  x = relu( BN_stem( conv3x3_pad1( x_norm, stem_conv.weight ) ) )
  untuk t = 0..14:
      x = relu( BN_t( conv3x3_pad1( x, shared.weight ) ) + x )         # shared.weight dipakai ULANG di semua t; BN_t = bns.{t}
      jika t di {3, 7, 11}: x = maxpool2x2(x)
  logit = fc.weight @ mean_spasial(x) + fc.bias
  BN (mode eval): (x - running_mean) / sqrt(running_var + 1e-5) * weight + bias
  x_norm = (piksel/255 - mean_kanal) / std_kanal  (mean/std dari 45.000 gambar latih; ada di manifest.json)
"""


def conv3(x, w):
    """Konvolusi 3x3, padding 1, stride 1, murni numpy. x: [B,C,H,W], w: [O,C,3,3]."""
    b, c, h, wd = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    out = np.zeros((b, w.shape[0], h, wd), dtype=np.float32)
    for dy in range(3):
        for dx in range(3):
            out += np.einsum("bchw,oc->bohw", xp[:, :, dy:dy + h, dx:dx + wd], w[:, :, dy, dx], optimize=True)
    return out


def bn(x, p, pre):
    g, be, m, v = p[pre + ".weight"], p[pre + ".bias"], p[pre + ".running_mean"], p[pre + ".running_var"]
    return (x - m[None, :, None, None]) / np.sqrt(v[None, :, None, None] + 1e-5) * g[None, :, None, None] + be[None, :, None, None]


def numpy_forward_thrifty(p, x, iters=15, pool_after=(3, 7, 11)):
    x = np.maximum(bn(conv3(x, p["stem_conv.weight"]), p, "stem_bn"), 0)
    for t in range(iters):
        x = np.maximum(bn(conv3(x, p["shared.weight"]), p, f"bns.{t}") + x, 0)
        if t in pool_after:
            b, c, h, w = x.shape
            x = x.reshape(b, c, h // 2, 2, w // 2, 2).max((3, 5))
    return x.mean((2, 3)) @ p["fc.weight"].T + p["fc.bias"]


def run_graph(m, x_all, bs):
    """Evaluasi seluruh x_all dengan satu CUDA graph batch tetap bs. Kembalikan (logit [N,C], detik replay)."""
    dev = x_all.device
    static = x_all[:bs].clone()
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            m(static)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = m(static)
    outs = []
    torch.cuda.synchronize(dev); t0 = time.perf_counter()
    for i in range(0, len(x_all), bs):
        static.copy_(x_all[i:i + bs]); g.replay(); outs.append(out.clone())
    torch.cuda.synchronize(dev)
    return torch.cat(outs).float(), time.perf_counter() - t0


def process(path: Path) -> dict:
    stem = path.stem
    outdir = RESULTS / "export" / stem
    outdir.mkdir(parents=True, exist_ok=True)
    res = {"model": stem}
    model, cfg, info = load_ckpt(str(path), "cpu")
    sd = {k: v.detach().cpu().numpy().astype(np.float32) if v.dtype.is_floating_point else v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    data = load_dataset(cfg["dataset"], torch.device("cpu"))
    mean, std = data["mean"], data["std"]

    # (1) ekspor
    np.savez(outdir / "weights.npz", **sd)
    man = {"sumber_ckpt_sha256": sha256(path), "weights_npz_sha256": sha256(outdir / "weights.npz"), "info": info,
           "cfg": {k: cfg[k] for k in ("dataset", "model", "epochs", "lr", "wd", "seed", "bs") if k in cfg},
           "normalisasi": {"mean": [float(v) for v in mean], "std": [float(v) for v in std]},
           "tensor": {k: {"bentuk": list(v.shape), "dtype": str(v.dtype), "min": float(v.min()), "maks": float(v.max()), "rata2": float(v.astype(np.float64).mean())} for k, v in sd.items()}}
    (outdir / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
    card = f"Model: {info['name']} ukuran {info['size']} blok {info['blocks']}, {info['params_deploy']:,} parameter inferensi, kelas {info['num_classes']}.\nMuat: w = numpy.load('weights.npz'); w['nama_tensor'].\n"
    if info["name"] == "thrifty":
        card += "\n" + CARD_THRIFTY
    (outdir / "MODEL_CARD.txt").write_text(card, encoding="utf-8")
    res["berkas"] = {"weights.npz": (outdir / "weights.npz").stat().st_size, "jumlah_tensor": len(sd)}

    # (2) uji bolak-balik npz -> model baru
    z = np.load(outdir / "weights.npz")
    m2 = build(info["name"], info["in_ch"], info["num_classes"], info["size"], info["blocks"])
    m2.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files}); m2.eval(); model.eval()
    xv = normalize(data["xva"][:200], mean, std)
    with torch.no_grad():
        d = float((model(xv) - m2(xv)).abs().max())
    res["bolak_balik_selisih_maks"] = d

    # (3) forward murni numpy (thrifty)
    if info["name"] == "thrifty":
        xs = normalize(data["xva"][:24], mean, std).numpy()
        t0 = time.time(); ln = numpy_forward_thrifty({k: z[k] for k in z.files}, xs); tn = time.time() - t0
        with torch.no_grad():
            lt = model(torch.from_numpy(xs)).numpy()
        res["numpy_murni"] = {"gambar": 24, "selisih_logit_maks": float(np.abs(ln - lt).max()), "argmax_sama": bool((ln.argmax(1) == lt.argmax(1)).all()), "detik": round(tn, 1)}

    # (4) bentuk efisien di GPU
    dev = torch.device("cuda")
    xte = normalize(data["xte"].to(dev), mean.to(dev), std.to(dev))
    yte = data["yte"].to(dev)
    dm = to_deploy(model).to(dev).eval()
    res["param_deploy"] = info["params_deploy"]; res["mac_juta"] = round(macs(dm, (info["in_ch"], 32, 32), dev) / 1e6, 1)
    eff = dm.half().to(memory_format=torch.channels_last)
    x16 = xte.half().contiguous(memory_format=torch.channels_last)
    with torch.no_grad():
        lg16, sec16 = run_graph(eff, x16, 250)
    acc16 = float((lg16.argmax(1) == yte).float().mean()) * 100
    ref = to_deploy(model).to(dev).eval()
    with torch.no_grad():
        outs = []; torch.cuda.synchronize(); t0 = time.perf_counter()
        for i in range(0, len(xte), 250):
            outs.append(ref(xte[i:i + 250]))
        torch.cuda.synchronize(); sec32 = time.perf_counter() - t0
    lg32 = torch.cat(outs).float()
    acc32 = float((lg32.argmax(1) == yte).float().mean()) * 100
    x1_16 = x16[:1].contiguous(memory_format=torch.channels_last)
    with torch.no_grad():
        lat16 = latency(eff, x1_16, graph=True)
        lat32 = latency(ref, xte[:1].contiguous(), graph=False)
    res["efisien"] = {"bentuk": "BN difusi + FP16 + channels_last + CUDA graph, batch 250",
                      "uji_acc": round(acc16, 2), "throughput_img_s_INDIKATIF": round(10000 / sec16), "latensi_b1_ms_INDIKATIF": round(lat16["median_ms"], 3)}
    res["referensi_fp32_eager"] = {"uji_acc": round(acc32, 2), "throughput_img_s_INDIKATIF": round(10000 / sec32), "latensi_b1_ms_INDIKATIF": round(lat32["median_ms"], 3)}
    res["prediksi_sama_persen"] = round(float((lg16.argmax(1) == lg32.argmax(1)).float().mean()) * 100, 2)
    return res


if __name__ == "__main__":
    allres = []
    for a in sys.argv[1:]:
        r = process(Path(a))
        allres.append(r)
        print(json.dumps(r, indent=1, ensure_ascii=False), flush=True)
    (RESULTS / "export" / "ringkasan_export_run.json").write_text(json.dumps(allres, indent=1, ensure_ascii=False), encoding="utf-8")
