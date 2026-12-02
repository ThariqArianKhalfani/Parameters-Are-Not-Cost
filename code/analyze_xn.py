# -*- coding: utf-8 -*-
"""Ringkasan studi desain XN (README 30.36 dan 30.37; aturan dikunci SEBELUM data): penyaringan XN1 (v1 sampai v7) dan XN3 (v8 sampai v12) pada 25 epoch seed 0 (pemilihan menurut VALIDASI),
konfirmasi XN2 (v1 dan v4; 25, 50, 100 epoch) dan XN4 (varian teratas validasi; 25, 50, 100, 200 epoch), 3 seed, dibandingkan dengan XT (GPU, resep, data sama; n=3).
Tulis results/public/analysis_xn.json dan cetak tabel, selisih terhadap ResNet-tiny dan RepNet dengan selang Welch 95%. Aman dijalankan kapan pun (hasil sebagian ditandai n)."""
from __future__ import annotations

import json
import statistics as st

import analyze_q1 as q

XT_NAMES = {"resnettiny": "ResNet-tiny", "repnet": "RepNet", "resnet8": "ResNet-8", "mbv3small": "MobileNetV3-small", "mbv2": "MobileNetV2", "shufflenetv2": "ShuffleNetV2", "ghostnet": "GhostNet"}
EPS = (25, 50, 100, 200)


def agg(rs):
    if not rs:
        return None
    a = [r["test_acc"] for r in rs]
    t = [r["train_time_s"] / 60 for r in rs]
    return {"n": len(rs), "acc": st.mean(a), "sd": st.stdev(a) if len(a) > 1 else None, "accs": a, "min": st.mean(t), "val": st.mean([r["val_acc"] for r in rs]), "params": rs[0]["params_deploy"],
            "macs_M": rs[0]["macs"] / 1e6, "seeds": sorted(r["seed"] for r in rs), "by_seed": {r["seed"]: r["test_acc"] for r in rs}}


def diff(a, b):
    """a - b (selisih rata-rata, selang Welch 95%, p) atau None."""
    if not a or not b or a["n"] < 2 or b["n"] < 2:
        return None
    w = q.welch(a["accs"], b["accs"])
    return {"d": w[0], "lo": w[1], "hi": w[2], "p": w[4]}


def main():
    rows = q.load()
    out = {"xt": {}, "xn1": {}, "xn3": {}, "xn2": {}, "xn4": {}, "veredito": {}}
    for k, name in XT_NAMES.items():
        out["xt"][name] = {str(ep): agg([r for r in rows if r["stage"] == "XT" and r["tag"] == f"{k}_c117450_E{ep}" and r["dataset"] == "cifar10" and "5060" in r["gpu"]]) for ep in EPS}
    for stage, key in (("XN1", "xn1"), ("XN3", "xn3")):
        for v in range(1, 13):
            a = agg([r for r in rows if r["stage"] == stage and r["tag"] == f"pls{v}_E25"])
            if a:
                out[key][str(v)] = a
    for stage, key in (("XN2", "xn2"), ("XN4", "xn4")):
        for v in range(1, 13):
            d = {str(ep): agg([r for r in rows if r["stage"] == stage and r["tag"] == f"pls{v}_E{ep}"]) for ep in EPS}
            if any(d.values()):
                out[key][str(v)] = d
    base = out["xt"]["ResNet-tiny"]
    scr = {**out["xn1"], **out["xn3"]}
    print("Penyaringan (25 epoch, seed 0; pilihan menurut akurasi VALIDASI)")
    print(f"  {'varian':7s} {'par.':>8s} {'MMAC':>6s} {'val%':>6s} {'uji%':>6s} {'detik':>6s}  waktu relatif ResNet-tiny (25 ep)")
    for v, a in sorted(scr.items(), key=lambda kv: int(kv[0])):
        print(f"  v{v:6s} {a['params']:8,d} {a['macs_M']:6.1f} {a['val']:6.2f} {a['acc']:6.2f} {a['min'] * 60:6.1f}  {a['min'] / base['25']['min']:.2f}x")
    print("\nXT (pembanding, n=3): akurasi uji / waktu (menit)")
    for name, d in out["xt"].items():
        print("  " + f"{name:18s} " + " | ".join(f"E{ep}: {d[str(ep)]['acc']:.2f} / {d[str(ep)]['min']:.2f}" for ep in EPS if d[str(ep)]))
    for key, titulo in (("xn2", "XN2 (v1 dan v4)"), ("xn4", "XN4 (varian teratas validasi)")):
        print(f"\n{titulo}: rata-rata ± SD atas seed / waktu (menit); selisih terhadap ResNet-tiny (selang Welch 95%)")
        for v, d in out[key].items():
            print(f"  v{v}:")
            for ep in EPS:
                x = d[str(ep)]
                if not x:
                    continue
                b = out["xt"]["ResNet-tiny"][str(ep)]
                dd = diff(x, b)
                rr = x["min"] / b["min"] if b else None
                extra = f" | vs ResNet-tiny {dd['d']:+.2f} ({dd['lo']:+.2f} s.d. {dd['hi']:+.2f}), waktu {rr:.2f}x" if dd else ""
                s12 = [a for sd, a in sorted(x["by_seed"].items()) if sd in (1, 2)]
                ind = f" | seed 1,2: {st.mean(s12):.2f}" if len(s12) == 2 else ""
                print(f"     E{ep:<3d} {x['acc']:.2f}" + (f" ± {x['sd']:.2f}" if x["sd"] is not None else "") + f" / {x['min']:.2f} min (n={x['n']}){extra}{ind}")
    print("\nAturan 'menjanjikan' (30.36) dan 'mendominasi' (30.37):")
    for key in ("xn2", "xn4"):
        for v, d in out[key].items():
            ver = {}
            b50, b100, b200 = base["50"], base["100"], out["xt"]["ResNet-tiny"]["200"]
            if d["50"] and b50:
                r50 = d["50"]["min"] / b50["min"]
                ver["i"] = {"acc_E50": d["50"]["acc"], "ref": b50["acc"], "razao_tempo": r50, "ok": bool(d["50"]["acc"] >= b50["acc"] and r50 <= 0.75)}
            if d["100"] and b100:
                r100 = d["100"]["min"] / b100["min"]
                ver["ii"] = {"dacc_E100": d["100"]["acc"] - b100["acc"], "razao_tempo": r100, "ok": bool(d["100"]["acc"] - b100["acc"] >= 0.5 and r100 <= 1.3)}
            if d.get("200") and b200:
                dd = diff(d["200"], b200)
                r200 = d["200"]["min"] / b200["min"]
                d100 = diff(d["100"], b100) if d["100"] and b100 else None
                ver["dominasi"] = {"dacc_E200": d["200"]["acc"] - b200["acc"], "lo": dd["lo"] if dd else None, "razao_tempo_E200": r200,
                                   "ok": bool(dd and d["200"]["acc"] - b200["acc"] >= 0.5 and r200 <= 1.0 and dd["lo"] > 0 and d100 and d100["d"] > 0)}
            out["veredito"][f"{key}_v{v}"] = ver
            print(f"  {key} v{v}: " + "; ".join(f"({k}) " + ", ".join(f"{a}={b:.2f}" if isinstance(b, float) else f"{a}={b}" for a, b in x.items()) for k, x in ver.items()))
    json.dump(out, open(q.RES / "public" / "analysis_xn.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("\ntersimpan results/public/analysis_xn.json")


if __name__ == "__main__":
    main()
