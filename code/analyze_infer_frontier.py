# -*- coding: utf-8 -*-
"""Apakah ada model kami di batas terbaik INFERENSI? (README 26.19). Hanya CPU, membaca berkas hasil yang sudah ada.
Semua latensi diukur pada RTX 5060 (batch 1, FP16, channels-last, CUDA graph; median dua putaran; README 21.3). Akurasi = hasil latih kami sendiri
(protokol B, 200 epoch; seed rata-rata bila n>1), BUKAN klaim makalah, supaya perbandingan sama-resep. Model publik = ECN, ResNet He et al. (dilatih ulang oleh kami).
Pareto: titik p DIDOMINASI bila ada titik q dengan sumbu biaya <= dan akurasi >=, salah satunya benar-benar lebih baik.
Keluaran: results/public/analysis_infer_frontier.json dan cetak ringkas. Tidak menyentuh GPU."""
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
PUB = RES / "public"


def lat_of(inf_json, sid):
    d = json.loads((PUB / inf_json).read_text(encoding="utf-8"))
    g = [rnd[sid]["fp16|CL|graph"]["median_ms"] for rnd in d["putaran"] if sid in rnd]
    return st.median(g) if g else None


def jl(fn):
    p = RES / fn
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def is_ours(name):
    n = name.lower()
    return not (n.startswith("ecn") or n.startswith("resnet-2") or n.startswith("resnet-3") or n.startswith("resnet-4") or n.startswith("resnet-5") or "publik" in n)


def collect(ds):
    pts = []
    ana = json.loads((PUB / "analysis.json").read_text(encoding="utf-8"))
    for e in ana["protokolB"][ds]:
        nm = e["model"]
        if "final" in nm:
            continue       # resep berbeda (KD + CutMix); dihitung terpisah di bawah
        pts.append({"name": nm, "lat": e["b1_fp16_graph_ms"], "macs": e["mac"], "params": e["params"], "acc": e["mean"], "n": e["n"], "ours": e["fam"] == "ours", "grup": "B 5060"})
    if ds == "cifar10":
        sm = json.loads((PUB / "analysis_small.json").read_text(encoding="utf-8"))
        for slot, sd in sm["slots"].items():
            for fam, a in sd["fams"].items():
                if a.get("lat") is None:
                    continue
                pts.append({"name": f"{fam} [{slot}]", "lat": a["lat"], "macs": a["macs_juta"], "params": a["params"], "acc": a["mean"], "n": a["n"], "ours": not fam.startswith("ecn"), "grup": "Q 5060"})
    stage = "G1" if ds == "cifar10" else "G2"
    for r in jl(f"runs_{stage}_1650.jsonl"):
        sid = f"{stage}_{r['tag']}"
        lat = lat_of("inference_g_5060.json", sid)
        if lat is None:
            continue
        nm = f"{r['model']}{'' if r['model'] != 'ecn' else ' b' + str(r['model_blocks'][0]) + ' ' + str(r['model_size']) + '/' + str(r['model_blocks'][1]) + '/' + str(r['model_blocks'][2])} [{stage}]" if r["model"] == "ecn" else f"{r['model']} {r['model_size']} [{stage}]"
        pts.append({"name": nm, "lat": lat, "macs": r["macs"] / 1e6, "params": r["params_deploy"], "acc": r["test_acc"], "n": 1, "ours": r["model"] != "ecn", "grup": f"{stage} 1650-fp32"})
    return pts


def extra_pipeline(ds):
    out = []
    if ds == "cifar100":
        k2 = jl("runs_K2_w0.jsonl")
        if k2:
            lat = lat_of("inference_public.json", "pub_ecn_b6_64_34_c100")
            out.append({"name": "ECN 64/3/4 + jalur kami (K2)", "lat": lat, "macs": k2[0]["macs"] / 1e6, "params": k2[0]["params_deploy"], "acc": sum(r["test_acc"] for r in k2) / len(k2), "n": len(k2), "ours": False, "grup": "K2 jalur akhir"})
        for r in jl("runs_K3_w0.jsonl"):
            lat = lat_of("inference_g_5060.json", "K3_" + r["tag"])
            if lat is not None:
                out.append({"name": f"ECN {round(r['params_deploy'] / 1000)} rb + jalur kami (K3)", "lat": lat, "macs": r["macs"] / 1e6, "params": r["params_deploy"], "acc": r["test_acc"], "n": 1, "ours": False, "grup": "K3 jalur akhir"})
        out.append({"name": "ResNet-tiny final (KD+CutMix)", "lat": lat_of("inference_public.json", "ours_resnettiny_c100"), "macs": 86.9, "params": 582014, "acc": 74.97, "n": 3, "ours": True, "grup": "jalur akhir"})
    return out


def claim_points(ds, pts):
    """Titik 'klaim makalah' ECN (500 epoch): arsitektur yang sama (MAC dan latensi terukur oleh kami), akurasi dari makalah. Hanya untuk arsitektur yang jumlah parameternya cocok dengan klaim."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    import make_big_figs as M
    claim = dict(M.ECN10_B6 + M.ECN10_B5) if ds == "cifar10" else dict(M.ECN100_B6 + M.ECN100_B5)
    out = []
    for p in pts:
        if p["name"].lower().startswith("ecn") and p["params"] in claim:
            out.append({**p, "name": p["name"] + " (klaim)", "acc": claim[p["params"]], "n": 1, "grup": "klaim makalah"})
    return out


# Titik literatur TIDAK diverifikasi oleh kami (DeepTraverse, arXiv 2506.10084, tabel 1: 'FLOPs (G)' = 0,03 pada 0,26 jt parameter, 100 epoch).
# Dalam tabel yang sama ResNet20 = 0,08 'FLOPs' padahal MAC ResNet-20 = 40,6 jt, jadi 'FLOPs' = 2 x MAC dan 0,03 G ~ 15 jt MAC (bila 'FLOPs' = MAC: 30 jt). Latensi tidak dilaporkan.
LIT_MAC = {"cifar10": {"name": "DeepTraverse-ringan (literatur, tak terverifikasi)", "macs_lo": 15.0, "macs_hi": 30.0, "acc": 93.25, "params": 260000},
           "cifar100": {"name": "DeepTraverse-ringan (literatur, tak terverifikasi)", "macs_lo": 15.0, "macs_hi": 30.0, "acc": 73.84, "params": 260000}}


def dominated_by(p, pts, key):
    best = None
    for q in pts:
        if q is p:
            continue
        if q[key] <= p[key] and q["acc"] >= p["acc"] and (q[key] < p[key] or q["acc"] > p["acc"]):
            if best is None or q["acc"] > best["acc"]:
                best = q
    return best


def main():
    out = {}
    for ds in ("cifar10", "cifar100"):
        base = collect(ds)
        extra = extra_pipeline(ds)
        res = {}
        cl = claim_points(ds, base)
        for label, pts in (("sama_resep", base), ("dengan_jalur_akhir", base + extra), ("dengan_klaim_ECN", base + extra + cl)):
            r = {}
            for key, kn in (("lat", "latensi_ms"), ("macs", "MAC_juta"), ("params", "parameter")):
                front = sorted([p for p in pts if dominated_by(p, pts, key) is None], key=lambda p: p[key])
                ours_on = [p["name"] for p in front if p["ours"]]
                rows = []
                for p in sorted([p for p in pts if p["ours"]], key=lambda p: p[key]):
                    d = dominated_by(p, pts, key)
                    rows.append({"name": p["name"], key: p[key], "acc": p["acc"], "n": p["n"], "grup": p["grup"], "didominasi_oleh": None if d is None else {"name": d["name"], key: d[key], "acc": d["acc"], "n": d["n"]}})
                r[kn] = {"front": [{"name": p["name"], key: p[key], "acc": p["acc"], "ours": p["ours"], "n": p["n"]} for p in front], "ours_on_front": ours_on, "ours": rows}
            res[label] = r
        L = LIT_MAC[ds]
        ours_all = [q for q in base + extra if q["ours"]]
        gap = {}
        for tag, lim in (("MAC_15jt", L["macs_lo"]), ("MAC_30jt", L["macs_hi"])):
            c = [q for q in ours_all if q["macs"] <= lim * 1.02]
            best = max(c, key=lambda q: q["acc"]) if c else None
            allc = [q for q in base + extra + cl if q["macs"] <= lim * 1.02]
            besta = max(allc, key=lambda q: q["acc"]) if allc else None
            gap[tag] = {"batas_macs": lim, "terbaik_kami": None if best is None else {"name": best["name"], "macs": best["macs"], "acc": best["acc"], "n": best["n"]},
                        "terbaik_semua_terukur": None if besta is None else {"name": besta["name"], "macs": besta["macs"], "acc": besta["acc"], "n": besta["n"]},
                        "literatur": {"name": L["name"], "acc": L["acc"]},
                        "selisih_literatur_vs_kami": None if best is None else round(L["acc"] - best["acc"], 2)}
        res["literatur_MAC"] = gap
        out[ds] = res
    (PUB / "analysis_infer_frontier.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    for ds in out:
        print("\n##", ds, "selisih literatur (DeepTraverse-ringan, tak terverifikasi) vs terbaik kami pada MAC <= batas:", json.dumps(out[ds]["literatur_MAC"], ensure_ascii=False)[:900])
        for label in [k for k in out[ds] if k != "literatur_MAC"]:
            for kn, v in out[ds][label].items():
                print(f"\n== {ds} | {label} | sumbu {kn}: titik batas = {len(v['front'])}, milik kami di batas = {len(v['ours_on_front'])}")
                for p in v["front"]:
                    key = [k for k in p if k in ("lat", "macs", "params")][0]
                    print(f"   {'KAMI ' if p['ours'] else 'publik'} {p['name']:<34} {key} {p[key]:>10.3f}  acc {p['acc']:.2f} (n={p['n']})")
                nd = [o for o in v["ours"] if o["didominasi_oleh"]]
                print(f"   milik kami yang didominasi: {len(nd)} dari {len(v['ours'])}")


if __name__ == "__main__":
    main()
