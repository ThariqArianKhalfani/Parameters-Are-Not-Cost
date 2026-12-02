# -*- coding: utf-8 -*-
"""Pemeriksaan sebelum data (README 30.46), CPU saja: untuk tiap dataset XW dan tiap model benchmark, bangun model dengan saluran masukan dan jumlah kelas dataset itu, hitung parameter inferensi,
bandingkan dengan anggaran dataset (117.450; CIFAR-100 129.060) dan jalankan satu lintasan maju dan mundur pada batch kecil. Tulis results/public/xw_modelos.json (parameter per dataset dan model)."""
from __future__ import annotations

import json

import torch

import common as C
import run_experiments as RE
from models import build, deploy_params

torch.set_num_threads(2)
FAMS = list(RE.XW_CORE) + list(RE.XW_DWISE) + [("ecn", "ecn", 32, (5, 7, 8))]


def main():
    out, bad = {}, []
    names = ["cifar10"] + list(RE.XW_DATASETS)
    print(f"{'dataset':11s} {'cap':>8s} | " + " ".join(f"{t:>12s}" for t, *_ in FAMS))
    for ds in names:
        cap = RE.xw_cap(ds)
        ch, nc, sz = C.IN_CH[ds], C.NUM_CLASSES[ds], C.SIZE[ds]
        row, rec = [], {}
        for tag, model, size, blocks in FAMS:
            s = size if size is not None else RE.xw_fit(model, blocks, ds)
            m = build(model, ch, nc, s, blocks)
            p = deploy_params(m)
            x = torch.randn(4, ch, sz, sz)
            m.train()
            y = m(x)
            assert tuple(y.shape) == (4, nc), (ds, tag, y.shape)
            y.sum().backward()
            ok = p <= cap
            if not ok:
                bad.append((ds, tag, p, cap))
            rec[tag] = {"size": s, "params": int(p), "ok": bool(ok)}
            row.append(f"{p:>10,d}{'' if ok else ' !!'}")
        out[ds] = {"cap": cap, "canais": ch, "kelas": nc, "lado": sz, "modelos": rec}
        print(f"{ds:11s} {cap:>8,d} | " + " ".join(f"{r:>12s}" for r in row))
    (C.RESULTS / "public" / "xw_modelos.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\nacima do anel:", bad if bad else "nenhum (todos os modelos <= anel de parametros de cada dataset)")


if __name__ == "__main__":
    main()
