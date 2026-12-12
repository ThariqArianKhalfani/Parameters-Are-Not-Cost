# -*- coding: utf-8 -*-
"""Ringkasan hasil bench_idle.json menurut aturan baca README 30.188 (hanya membaca; tidak melatih apa pun).
Pakai (di code/): python summarize_bench_idle.py"""
import contextlib, io, json, math, statistics as st, sys
with contextlib.redirect_stdout(io.StringIO()):
    import analyze_20 as A
D, S = A.D, list(A.S)
ECN = "ECN b5 32/7/8"
P = str(__import__("pathlib").Path(__file__).resolve().parent.parent)
rows = [json.loads(x) for x in open(P + "/results/pilot/runs_PE200.jsonl", encoding="utf-8") if x.strip()]
bj = json.load(open(P + "/results/public/bench_idle.json", encoding="utf-8"))["B"]
cell = {}
for r in rows:
    cell.setdefault((r["tag"].rsplit("_E200", 1)[0], r["dataset"]), []).append(r["train_time_s"] / 60)
for t in ("pls2528", "pls2028"):
    orig, new = [], []
    swapped = []
    for d in S:
        m = st.mean(cell[(t, d)]); ratio = m / D[(d, ECN)]["min"]
        orig.append(ratio)
        k = f"{t}|{d}"
        if k in bj:
            ratio2 = bj[k]["rasio_ke_ECN50_ulang"]; swapped.append((d, round(ratio, 3), round(ratio2, 3)))
        else:
            ratio2 = ratio
        new.append(ratio2)
    g = lambda x: math.exp(st.mean(map(math.log, x)))
    print(t, "ASLI: geo %.3f max %.3f <1: %d | PAKAI WAKTU ULANG: geo %.3f max %.3f <1: %d" % (g(orig), max(orig), sum(x < 1 for x in orig), g(new), max(new), sum(x < 1 for x in new)))
    print("  diganti:", swapped)
    print("  semua 20 (waktu ulang):", sorted(zip([round(x, 3) for x in new], S))[-4:])
# Bagian B: ringkas
b = list(bj.values())
rr = [x["detik_ulang"] / x["detik_asli"] for x in b]
print("B: waktu ulang/asli median %.3f min %.3f max %.3f" % (st.median(rr), min(rr), max(rr)))
print("B: rasio ke ECN50 ulang: min %.3f max %.3f" % (min(x["rasio_ke_ECN50_ulang"] for x in b), max(x["rasio_ke_ECN50_ulang"] for x in b)))
print("B: selisih akurasi uji ulang-asli (poin): ", [round(x["acc_uji_ulang"] - x["acc_uji_asli"], 2) for x in b])
print("B: rata |selisih| %.2f maks %.2f" % (st.mean(abs(x["acc_uji_ulang"] - x["acc_uji_asli"]) for x in b), max(abs(x["acc_uji_ulang"] - x["acc_uji_asli"]) for x in b)))
# Bagian A
a = json.load(open(P + "/results/public/bench_idle.json", encoding="utf-8"))["A"]["res"]
for res in ("32", "64"):
    R = a[res]; e = R[ECN]
    print("res", res)
    for n, v in R.items():
        print("  %-16s med %9.2f min %9.2f max %9.2f mem %7.0f | ECN/model med %.2f | ECN min/model max %.2f | vs ResNet-tiny %.3f | mem/ECN %.3f" % (
            n, v["ms_median"], v["ms_min"], v["ms_max"], v["mem_puncak_mib"], e["ms_median"] / v["ms_median"], e["ms_min"] / v["ms_max"], v["ms_median"] / R["ResNet-tiny"]["ms_median"], v["mem_puncak_mib"] / e["mem_puncak_mib"]))
    print("  K1 (ECN/RT med>=2 & min ECN/max RT>=1.5): med %.2f, minmax %.2f -> %s" % (e["ms_median"] / R["ResNet-tiny"]["ms_median"], e["ms_min"] / R["ResNet-tiny"]["ms_max"], e["ms_median"] / R["ResNet-tiny"]["ms_median"] >= 2 and e["ms_min"] / R["ResNet-tiny"]["ms_max"] >= 1.5))
    print("  ECN mem / v2028 mem: %.2f ; ECN mem / v2528 mem: %.2f ; v2028 mem / RT mem %.2f" % (e["mem_puncak_mib"] / R["PLS-Net v2028"]["mem_puncak_mib"], e["mem_puncak_mib"] / R["PLS-Net v2528"]["mem_puncak_mib"], R["PLS-Net v2028"]["mem_puncak_mib"] / R["ResNet-tiny"]["mem_puncak_mib"]))
print("ECN/v2028 med: 32 -> %.2f ; 64 -> %.2f (min-based 64: %.2f)" % (a["32"][ECN]["ms_median"] / a["32"]["PLS-Net v2028"]["ms_median"], a["64"][ECN]["ms_median"] / a["64"]["PLS-Net v2028"]["ms_median"], a["64"][ECN]["ms_min"] / a["64"]["PLS-Net v2028"]["ms_median"]))
