# -*- coding: utf-8 -*-
"""Surgical-training, langkah 2: SUNTING bobot lalu UJI (README 18). Model asli tidak pernah ditimpa: semua varian ditulis ke results/surgery/ dan sha256 asli dicek sebelum/sesudah.
Urutan yang dikunci: (1) semua suntingan ditala/diterima hanya dengan VALIDASI (A = 2.500 pertama, B = 2.500 kedua) dan data latih; (2) set UJI dibaca SEKALI di akhir untuk semua varian.
Varian: asli | E1 (kalibrasi, ditala dari model asli) | E2 (bias kelas, ditala dari model asli) | E3 (reanimasi stem) | SEMUA = E3 lalu E2 lalu E1 (tiap tahap ditala dari tahap sebelumnya).
CPU saja, 3 thread. Penggunaan: python surgery_edit.py"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
torch.set_num_threads(3)
torch.manual_seed(0)

from common import RESULTS, load_dataset, normalize, random_crop_flip  # noqa: E402
from infer import load_ckpt  # noqa: E402
from surgery_diag import sha256  # noqa: E402

NAME = "S6_thrifty_R0_cifar10_thrifty_e200_s0.pt"
SRC = RESULTS / "ckpt" / NAME
OUT = RESULTS / "surgery"
T0 = time.time()
iA, iB = slice(0, 2500), slice(2500, 5000)


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


@torch.no_grad()
def logits_of(model, x_u8, mean, std, bs=250):
    model.eval()
    return torch.cat([model(normalize(x_u8[i:i + bs], mean, std)).float() for i in range(0, len(x_u8), bs)])


def acc_of(lg, y):
    return float((lg.argmax(1) == y).float().mean()) * 100.0


def ece_of(lg, y):
    p = lg.softmax(1); conf, pred = p.max(1); e = 0.0
    for lo in torch.linspace(0, 0.9, 10):
        m = (conf > lo) & (conf <= lo + 0.1)
        if m.any():
            e += float(m.float().mean()) * abs(float((pred[m] == y[m]).float().mean()) - float(conf[m].mean()))
    return e * 100.0


def fit_bias(L, y):
    """Pencarian koordinat: untuk tiap kelas pilih pergeseran bias (kisi -1,5..1,5) yang menaikkan akurasi L dengan paling tegas; 3 putaran."""
    bias = torch.zeros(L.shape[1])
    grid = torch.arange(-1.5, 1.5001, 0.05)
    for _ in range(3):
        for c in range(L.shape[1]):
            cur = acc_of(L + bias, y); best, bd = cur, None
            for d in grid:
                b2 = bias.clone(); b2[c] = d
                a = acc_of(L + b2, y)
                if a > best + 1e-9:
                    best, bd = a, float(d)
            if bd is not None:
                bias[c] = bd
    return bias


def fit_T(L, y):
    Ts = torch.arange(0.5, 4.0001, 0.05)
    nll = torch.tensor([float(F.cross_entropy(L / T, y)) for T in Ts])
    return float(Ts[int(nll.argmin())])


def with_bias(model, bias):
    m = copy.deepcopy(model); m.fc.bias.data = m.fc.bias.data + bias; return m


def with_T(model, T):
    m = copy.deepcopy(model); m.fc.weight.data /= T; m.fc.bias.data /= T; return m


def save_variant(model, info, cfg, tag):
    path = OUT / f"{NAME.replace('.pt', '')}__{tag}.pt"
    torch.save({"state": {k: v.detach().clone() for k, v in model.state_dict().items()}, "info": info, "cfg": cfg}, path)
    return path


def diff_report(a, b):
    rows = []
    for k in a:
        d = (a[k].float() - b[k].float()).abs()
        if float(d.max()) > 0:
            rows.append({"tensor": k, "elemen_berubah": int((d > 0).sum()), "dari": a[k].numel(), "perubahan_maks": round(float(d.max()), 4)})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    h_before = sha256(SRC)
    log("sha256 asli sebelum:", h_before[:20])
    model, cfg, info = load_ckpt(str(SRC), "cpu")
    data = load_dataset(cfg["dataset"], torch.device("cpu"))
    mean, std = data["mean"], data["std"]
    xva, yva = data["xva"], data["yva"]
    base_sd = {k: v.clone() for k, v in model.state_dict().items()}
    lg0 = logits_of(model, xva, mean, std)
    log(f"ASLI  val penuh {acc_of(lg0, yva):.2f} | A {acc_of(lg0[iA], yva[iA]):.2f} | B {acc_of(lg0[iB], yva[iB]):.2f} | ECE(B) {ece_of(lg0[iB], yva[iB]):.2f}")
    keputusan = {}

    # ------------- E1 dan E2 pada model ASLI (varian tunggal)
    T1 = fit_T(lg0[iA], yva[iA]); only1 = with_T(model, T1)
    log(f"E1 (dari asli): T={T1:.2f} | ECE(B) {ece_of(lg0[iB], yva[iB]):.2f} -> {ece_of(lg0[iB] / T1, yva[iB]):.2f} | akurasi tak berubah")
    b_o = fit_bias(lg0[iA], yva[iA])
    ok2o = acc_of(lg0[iB] + b_o, yva[iB]) >= acc_of(lg0[iB], yva[iB])
    log(f"E2 (dari asli): A {acc_of(lg0[iA], yva[iA]):.2f} -> {acc_of(lg0[iA] + b_o, yva[iA]):.2f} (ditala) | B {acc_of(lg0[iB], yva[iB]):.2f} -> {acc_of(lg0[iB] + b_o, yva[iB]):.2f} -> {'DITERIMA' if ok2o else 'DITOLAK'} | bias {[round(float(v), 2) for v in b_o]}")
    only2 = with_bias(model, b_o) if ok2o else None
    keputusan["E1_T_dari_asli"] = T1; keputusan["E2_diterima_dari_asli"] = bool(ok2o)

    # ------------- E3: reanimasi filter stem yang mati (surgical-training: hanya filter itu yang dilatih)
    m3 = copy.deepcopy(model)
    w = m3.stem_conv.weight.data
    norms = w.flatten(1).norm(dim=1)
    alive_med = float(norms[norms > 0.1].median())
    dead = (norms < 0.05 * alive_med).nonzero().flatten()
    log(f"E3: {len(dead)} filter stem mati dari {len(norms)} (norma median filter hidup {alive_med:.3f})")
    g = torch.Generator().manual_seed(0)
    new = torch.randn(len(dead), *w.shape[1:], generator=g)
    w[dead] = new / new.flatten(1).norm(dim=1).view(-1, 1, 1, 1) * alive_med
    m3.stem_bn.weight.data[dead] = 1.0; m3.stem_bn.bias.data[dead] = 0.0
    xs = normalize(data["xtr"][:2000], mean, std)

    def refresh_stem_bn_stats():
        with torch.no_grad():
            z = m3.stem_conv(xs)
            m3.stem_bn.running_mean.data[dead] = z.mean((0, 2, 3))[dead]
            m3.stem_bn.running_var.data[dead] = z.var((0, 2, 3), unbiased=False)[dead]

    refresh_stem_bn_stats()
    log(f"E3 setelah reinisialisasi (sebelum dilatih): val penuh {acc_of(logits_of(m3, xva, mean, std), yva):.2f}")
    for p in m3.parameters():
        p.requires_grad_(False)
    for p in (m3.stem_conv.weight, m3.stem_bn.weight, m3.stem_bn.bias):
        p.requires_grad_(True)
    mask_w = torch.zeros_like(w); mask_w[dead] = 1.0
    mask_v = torch.zeros(len(norms)); mask_v[dead] = 1.0
    opt = torch.optim.SGD([m3.stem_conv.weight, m3.stem_bn.weight, m3.stem_bn.bias], lr=0.02, momentum=0.9, weight_decay=0.0)
    m3.eval()
    perm = torch.randperm(len(data["ytr"]), generator=g)[:10000]
    steps, bs = 100, 100
    t1 = time.time()
    for s in range(steps):
        idx = perm[s * bs:(s + 1) * bs]
        x = random_crop_flip(normalize(data["xtr"][idx], mean, std)); y = data["ytr"][idx]
        loss = F.cross_entropy(m3(x), y)
        opt.zero_grad(); loss.backward()
        m3.stem_conv.weight.grad *= mask_w; m3.stem_bn.weight.grad *= mask_v; m3.stem_bn.bias.grad *= mask_v
        opt.step()
        if s % 25 == 0 or s == steps - 1:
            log(f"  E3 langkah {s + 1:3d}/{steps} loss {float(loss):.3f} ({(time.time() - t1) / (s + 1):.1f} dtk/langkah)")
    refresh_stem_bn_stats()
    lg3 = logits_of(m3, xva, mean, std)
    ok3 = acc_of(lg3, yva) >= acc_of(lg0, yva)
    log(f"E3 hasil: val penuh {acc_of(lg3, yva):.2f} (asli {acc_of(lg0, yva):.2f}) -> {'DITERIMA' if ok3 else 'DITOLAK (turun)'}")
    keputusan["E3_diterima"] = bool(ok3); keputusan["filter_stem_dihidupkan"] = int(len(dead))

    # ------------- SEMUA = (E3 bila diterima) -> E2 -> E1, tiap tahap ditala dari tahap sebelumnya
    cur_m, cur_lg = (m3, lg3) if ok3 else (model, lg0)
    b_c = fit_bias(cur_lg[iA], yva[iA])
    ok2c = acc_of(cur_lg[iB] + b_c, yva[iB]) >= acc_of(cur_lg[iB], yva[iB])
    log(f"E2 (kaskade): B {acc_of(cur_lg[iB], yva[iB]):.2f} -> {acc_of(cur_lg[iB] + b_c, yva[iB]):.2f} -> {'DITERIMA' if ok2c else 'DITOLAK'}")
    if ok2c:
        cur_m = with_bias(cur_m, b_c); cur_lg = cur_lg + b_c
    Tc = fit_T(cur_lg[iA], yva[iA]); cur_m = with_T(cur_m, Tc)
    keputusan["E2_diterima_kaskade"] = bool(ok2c); keputusan["E1_T_kaskade"] = Tc
    log(f"E1 (kaskade): T={Tc:.2f}")

    import os
    only_rej = bool(os.environ.get("ONLY_REJECTED"))
    variants = {"asli_dibaca_ulang": model, "E1_kalibrasi": only1, "E2_bias": only2, "E3_stem": m3 if ok3 else None, "SEMUA_E3_E2_E1": cur_m}
    if not ok2o:
        variants["E2_bias_DITOLAK"] = with_bias(model, b_o)       # ditolak oleh validasi-B; dibaca ke uji HANYA sebagai pengungkapan
    if not ok3:
        variants["E3_stem_DITOLAK"] = m3                           # ditolak oleh validasi penuh; dibaca ke uji HANYA sebagai pengungkapan
    rep = {"sha256_asli": h_before, "keputusan": keputusan, "variants": {}}
    for tag, m in variants.items():
        if m is not None and tag != "asli_dibaca_ulang":
            p = save_variant(m, info, cfg, tag)
            rep["variants"][tag] = {"berkas": p.name, "perubahan_tensor": diff_report(base_sd, m.state_dict())}
    # kesehatan simpanan: muat ulang berkas SEMUA dan bandingkan keluaran dengan model di memori
    chk, _, _ = load_ckpt(str(OUT / f"{NAME.replace('.pt', '')}__SEMUA_E3_E2_E1.pt"), "cpu")
    dmax = float((logits_of(chk, xva[:300], mean, std) - logits_of(cur_m, xva[:300], mean, std)).abs().max())
    log(f"cek simpanan: selisih keluaran berkas vs memori = {dmax:.2e}")
    h_after = sha256(SRC)
    rep["sha256_asli_sesudah"] = h_after; rep["asli_utuh"] = (h_after == h_before)
    log("sha256 asli sesudah:", h_after[:20], "| asli utuh:", h_after == h_before)

    # ------------- UJI: dibaca SEKALI, semua varian
    log("== SET UJI dibaca sekarang (sekali per varian) ==")
    xte, yte = data["xte"], data["yte"]
    res = {}
    for tag, m in variants.items():
        if m is None:
            continue
        if only_rej and not tag.endswith("DITOLAK"):
            continue                                               # varian yang diterima sudah dibaca pada run 1
        lg = logits_of(m, xte, mean, std)
        lv = logits_of(m, xva, mean, std)
        res[tag] = {"uji_acc": round(acc_of(lg, yte), 2), "uji_ece": round(ece_of(lg, yte), 2), "val_acc": round(acc_of(lv, yva), 2)}
        log(f"  {tag:<20} uji {res[tag]['uji_acc']:.2f} | ECE uji {res[tag]['uji_ece']:.2f} | val {res[tag]['val_acc']:.2f}")
    rep["hasil"] = res
    (OUT / ("hasil_surgery_thrifty_ditolak.json" if only_rej else "hasil_surgery_thrifty.json")).write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    log("selesai; ringkasan di hasil_surgery_thrifty.json")


if __name__ == "__main__":
    main()
