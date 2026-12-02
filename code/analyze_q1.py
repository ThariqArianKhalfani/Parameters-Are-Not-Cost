# -*- coding: utf-8 -*-
"""Analisis program Q1 (README 30.9; aturan dikunci SEBELUM data): putusan kecepatan V1, ablasi V2, jalur pada tin32 V3.

Membaca semua results/runs*.jsonl (run_id unik; yang terakhir menang) dan menulis results/public/analysis_q1.json. Aman dijalankan kapan pun:
kelompok yang belum n=3 dilaporkan deskriptif ("belum n=3"), putusan hanya bila n=3 di kedua sisi. Tidak ada ambang yang disetel pada data.
Selang kepercayaan = 95%, t Welch. Waktu latih dalam menit; rasio dihitung pada log waktu (selang dikembalikan ke skala rasio).
"""
from __future__ import annotations

import glob
import json
import math
import statistics as st
from pathlib import Path

from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = RES / "public" / "analysis_q1.json"


def load():
    rows = {}
    for f in sorted(glob.glob(str(RES / "runs*.jsonl"))):
        for line in open(f, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                rows[r["run_id"]] = r
    return list(rows.values())


def welch(a, b):
    """Selisih rata-rata a - b dengan selang 95% (t Welch). Mengembalikan (selisih, bawah, atas, df, p) atau None bila n<2."""
    if len(a) < 2 or len(b) < 2:
        return None
    ma, mb = st.mean(a), st.mean(b)
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    se = math.sqrt(va + vb)
    if se == 0:
        return (ma - mb, ma - mb, ma - mb, float("inf"), 0.0 if ma != mb else 1.0)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    t = stats.t.ppf(0.975, df)
    d = ma - mb
    return (d, d - t * se, d + t * se, df, 2 * stats.t.sf(abs(d / se), df))


def contrast(groups, coefs):
    """Kontras linear sum(c_i * mean_i) dengan df Satterthwaite; groups = daftar daftar nilai."""
    if any(len(g) < 2 for g in groups):
        return None
    m = sum(c * st.mean(g) for c, g in zip(coefs, groups))
    v = [c * c * st.variance(g) / len(g) for c, g in zip(coefs, groups)]
    se = math.sqrt(sum(v))
    df = sum(v) ** 2 / sum(x * x / (len(g) - 1) for x, g in zip(v, groups)) if se > 0 else float("inf")
    t = stats.t.ppf(0.975, df)
    return (m, m - t * se, m + t * se, df, 2 * stats.t.sf(abs(m / se), df) if se > 0 else 1.0)


def holm(ps):
    idx = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(idx):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def fam_stats(rs):
    if not rs:
        return {"n": 0}
    acc = [r["test_acc"] for r in rs]
    tm = [r["train_time_s"] / 60 for r in rs]
    return {"n": len(rs), "seeds": sorted(r["seed"] for r in rs), "params": rs[0]["params_deploy"], "macs_M": rs[0]["macs"] / 1e6, "acc_mean": st.mean(acc),
            "acc_sd": st.stdev(acc) if len(acc) > 1 else None, "acc": acc, "min_mean": st.mean(tm), "min_sd": st.stdev(tm) if len(tm) > 1 else None, "min": tm,
            "s_epoch": st.mean([r["epoch_time_median_s"] for r in rs]), "imgs_s": st.mean([r["imgs_per_s"] for r in rs]), "peak_mib": st.mean([r.get("peak_mem_train_mib") or 0 for r in rs]),
            "gpu": rs[0]["gpu"]}


# ------------------------------------------------------------------------------------------------ definisi kelompok (README 30.3 sampai 30.5)
C10_1650 = {  # keluarga -> (daftar (tahap, tag)) pada CIFAR-10, anggaran 117.450, GTX 1650 fp32; seed 0 dari G1 bila ada
    "ResNet-tiny": [("G1", "resnettiny_c117450"), ("QB", "resnettiny_c117450")], "RepNet": [("G1", "repnet_c117450"), ("QB", "repnet_c117450")],
    "ResNet-8": [("QB", "resnet8")], "MobileNetV3-small": [("QB", "mbv3small_w020")], "MobileNetV2": [("XB", "mbv2_c117450")], "ShuffleNetV2": [("XB", "shufflenetv2_c117450")],
    "GhostNet": [("XB", "ghostnet_c117450")], "ECN b5 32/7/8": [("G1", "ecn_b5_32_78"), ("XE", "ecn_b5_32_78")]}
TIN_5060 = {"ResNet-tiny": [("XD", "resnettiny")], "RepNet": [("XD", "repnet")], "ResNet-8": [("XD", "resnet8")], "MobileNetV3-small": [("XD", "mbv3small")], "ECN b5 7/8": [("XD", "ecn_b5_78")]}
A_FAMS = ("ResNet-tiny", "RepNet")


def pick(rows, spec, dataset):
    keys = set(spec)
    return [r for r in rows if (r["stage"], r["tag"]) in keys and r["dataset"] == dataset and r["epochs"] == 200]


def verdicts(tab, a_fams, b_fams):
    """V1: pasangan primer A x B. Mengembalikan daftar baris dan menambah p Holm untuk selisih akurasi."""
    out = []
    for a in a_fams:
        for b in b_fams:
            if a not in tab or b not in tab or tab[a]["n"] == 0 or tab[b]["n"] == 0:
                continue
            A, B = tab[a], tab[b]
            row = {"A": a, "B": b, "nA": A["n"], "nB": B["n"], "acc_A": A["acc_mean"], "acc_B": B["acc_mean"], "min_A": A["min_mean"], "min_B": B["min_mean"],
                   "ratio_point": B["min_mean"] / A["min_mean"], "dacc_point": A["acc_mean"] - B["acc_mean"]}
            if A["n"] >= 3 and B["n"] >= 3:
                lt = welch([math.log(x) for x in B["min"]], [math.log(x) for x in A["min"]])
                da = welch(A["acc"], B["acc"])
                r, lo, hi = math.exp(lt[0]), math.exp(lt[1]), math.exp(lt[2])
                row.update({"ratio": r, "ratio_lo": lo, "ratio_hi": hi, "dacc": da[0], "dacc_lo": da[1], "dacc_hi": da[2], "p_acc": da[4]})
                c1 = r >= 2.0 and lo >= 1.5
                c2 = da[0] >= -1.0 and da[1] >= -1.5
                row["kelas"] = "A lebih cepat dan sebanding" if (c1 and c2) else ("A lebih cepat, B lebih akurat" if c1 else "A tidak lebih cepat")
                row["c1"], row["c2"] = bool(c1), bool(c2)
            else:
                row["kelas"] = f"belum n=3 (n A={A['n']}, n B={B['n']})"
            out.append(row)
    ps = [r["p_acc"] for r in out if "p_acc" in r]
    if ps:
        adj = holm(ps)
        k = 0
        for r in out:
            if "p_acc" in r:
                r["p_acc_holm"] = adj[k]
                k += 1
    return out


def table(rows, spec_map, dataset, gpu_sub):
    tab = {}
    for fam, spec in spec_map.items():
        rs = [r for r in pick(rows, spec, dataset) if gpu_sub in r["gpu"]]
        tab[fam] = fam_stats(rs)
    return tab


XA_CELLS = ("00_45k", "10_45k", "01_45k", "11_45k", "00_50k", "11_50k")


def ablation(rows):
    g = {c: [r["test_acc"] for r in rows if r["stage"] == "XA" and r["tag"] == f"resnettiny_{c}"] for c in XA_CELLS}
    res = {"n": {c: len(v) for c, v in g.items()}, "mean": {c: (st.mean(v) if v else None) for c, v in g.items()}, "sd": {c: (st.stdev(v) if len(v) > 1 else None) for c, v in g.items()}}
    base = g["00_45k"]
    con = []
    for c in XA_CELLS[1:]:
        w = welch(g[c], base)
        if w:
            con.append({"sel": c, "selisih": w[0], "lo": w[1], "hi": w[2], "p": w[4], "menolong": bool(w[0] >= 0.5 and w[1] > 0)})
    if con:
        adj = holm([c["p"] for c in con])
        for c, a in zip(con, adj):
            c["p_holm"] = a
    res["kontras_vs_00_45k"] = con
    it = contrast([g["11_45k"], g["10_45k"], g["01_45k"], g["00_45k"]], [1, -1, -1, 1])
    res["interaksi_KDxCutMix"] = None if it is None else {"nilai": it[0], "lo": it[1], "hi": it[2]}
    for a, b, nm in (("00_50k", "00_45k", "efek_50k_tanpa_jalur"), ("11_50k", "11_45k", "efek_50k_dengan_jalur"), ("11_50k", "00_45k", "jalur_penuh_vs_R0")):
        w = welch(g[a], g[b])
        res[nm] = None if w is None else {"selisih": w[0], "lo": w[1], "hi": w[2]}
    return res


def tin_recipe(rows):
    r0 = [r["test_acc"] for r in rows if r["stage"] == "XD" and r["tag"] == "resnettiny"]
    rc = [r["test_acc"] for r in rows if r["stage"] == "XR" and r["tag"] == "resnettiny_KD150_cutmix_trainval"]
    out = {"resnettiny": {"n_R0": len(r0), "n_jalur": len(rc), "R0": st.mean(r0) if r0 else None, "jalur": st.mean(rc) if rc else None}}
    w = welch(rc, r0)
    if w:
        out["resnettiny"].update({"selisih": w[0], "lo": w[1], "hi": w[2], "naik": bool(w[0] >= 0.5 and w[1] > 0)})
    e0 = [r["test_acc"] for r in rows if r["stage"] == "XD" and r["tag"] == "ecn_b5_78"]
    ec = [r["test_acc"] for r in rows if r["stage"] == "XR" and r["tag"] == "ecn_b5_78_KD150_cutmix_trainval"]
    out["ecn"] = {"n_R0": len(e0), "n_jalur": len(ec), "R0": st.mean(e0) if e0 else None, "jalur": st.mean(ec) if ec else None, "catatan": "deskriptif (jalur n=1)"}
    return out


QS_TAGS = {"ECN b5 S10": "ecn_b5_S10", "RepNet S10": "repnet_S10", "ResNet-tiny S10": "resnettiny_S10", "ThriftyRes T30 S10": "thriftyres_T30_S10"}
QS_A = ("RepNet S10", "ResNet-tiny S10")
QS_B = ("ECN b5 S10", "ThriftyRes T30 S10")


def qs_verdicts(rows):
    """Q-speed (README 27.4, dikunci sebelum data): CIFAR-10, slot S10, GTX 1650; titik utama = 200 epoch, n=3 di kedua sisi; aturan 27.4 tanpa perubahan.
    Pasangan A (RepNet, ResNet-tiny) x B (ECN, ThriftyRes). Nilai p akurasi TANPA koreksi (27.4 tidak menetapkan koreksi). Titik sekunder: akurasi pada 25, 50, 100 epoch (deskriptif)."""
    qs = [r for r in rows if r["stage"] == "QS" and r["dataset"] == "cifar10" and "1650" in r["gpu"]]
    if not qs:
        return None
    by_ep = {}
    for lab, tag in QS_TAGS.items():
        for ep in (25, 50, 100, 200):
            rs = [r for r in qs if r["tag"] == f"{tag}_E{ep}"]
            if rs:
                by_ep.setdefault(ep, {})[lab] = fam_stats(rs)
    pares = verdicts(by_ep.get(200, {}), QS_A, QS_B)
    for r in pares:
        r.pop("p_acc_holm", None)
    sec = {str(ep): {lab: {"n": s["n"], "acc_mean": s["acc_mean"], "acc_sd": s["acc_sd"], "min_mean": s["min_mean"]} for lab, s in tab.items()} for ep, tab in sorted(by_ep.items())}
    return {"n_run": len(qs), "pares_200_epoch": pares, "por_epoch": sec}


def xt_v1(rows):
    """README 30.23: semua run 200 epoch XT adalah replikasi QB pada kelompok perangkat keras kedua (RTX 5060, bf16, CIFAR-10). Aturan V1 30.9 tanpa perubahan untuk A dalam {ResNet-tiny, RepNet} dan
    B dalam {ResNet-8, MobileNetV3-small, MobileNetV2, ShuffleNetV2, GhostNet}: 10 pasangan, koreksi Holm atas 10 pasangan itu."""
    names = {"resnettiny": "ResNet-tiny", "repnet": "RepNet", "resnet8": "ResNet-8", "mbv3small": "MobileNetV3-small", "mbv2": "MobileNetV2", "shufflenetv2": "ShuffleNetV2", "ghostnet": "GhostNet"}
    by = {}
    for r in rows:
        if r["stage"] == "XT" and r["dataset"] == "cifar10" and "5060" in r["gpu"] and r["epochs"] == 200:
            by.setdefault(r["tag"].split("_c117450_E")[0], []).append(r)
    tab = {names[k]: fam_stats(v) for k, v in by.items() if k in names}
    if not tab:
        return None
    bl = [n for n in names.values() if n not in A_FAMS]
    return {"tabel": tab, "pasangan": verdicts(tab, A_FAMS, bl)}


def show(title, tab):
    print(f"\n{title}")
    print(f"{'keluarga':20s} {'n':>2s} {'par.':>8s} {'MMAC':>7s} {'akurasi uji':>16s} {'menit/run':>16s} {'dtk/ep':>7s}")
    for fam, s in tab.items():
        if s["n"] == 0:
            print(f"{fam:20s}  0  (belum ada data)")
            continue
        a = f"{s['acc_mean']:.2f}" + (f" (SD {s['acc_sd']:.2f})" if s["acc_sd"] is not None else "")
        m = f"{s['min_mean']:.1f}" + (f" (SD {s['min_sd']:.1f})" if s["min_sd"] is not None else "")
        print(f"{fam:20s} {s['n']:>2d} {s['params']:>8,} {s['macs_M']:>7.2f} {a:>16s} {m:>16s} {s['s_epoch']:>7.2f}")


def mechanism_summary():
    """Ringkasan XM (README 30.8) dan penilaian perkiraan 30.10 (6) per mesin: terpenuhi atau tidak, apa adanya (tanpa putusan statistik)."""
    out = {}
    for tag in ("5060", "1650"):
        f = RES / f"mechanism_{tag}.json"
        if not f.exists():
            continue
        m = json.loads(f.read_text(encoding="utf-8"))
        A, B, C = m.get("A_resolution_scaling", {}), m.get("B_kernel_profile", {}), m.get("C_cpu_latency", {})
        ms = lambda fam, k: (A.get(fam, {}).get(k) or {}).get("ms_step")  # noqa: E731
        fams = [x["label"] for x in m["meta"]["families"]]
        ref = "ResNet-tiny"
        rows = {}
        for fam in fams:
            r = {"eager256": ms(fam, "bs256_res32_eager"), "graph256": ms(fam, "bs256_res32_graph"), "eager64": ms(fam, "bs64_res32_eager"), "graph64": ms(fam, "bs64_res32_graph"),
                 "graph64_r48": ms(fam, "bs64_res48_graph"), "graph64_r64": ms(fam, "bs64_res64_graph")}
            r["eg_ratio256"] = r["eager256"] / r["graph256"] if r["eager256"] and r["graph256"] else None
            r["eg_ratio64"] = r["eager64"] / r["graph64"] if r["eager64"] and r["graph64"] else None
            for res, key in ((32, "graph64"), (48, "graph64_r48"), (64, "graph64_r64")):
                mac = A.get(fam, {}).get(f"macs_res{res}")
                r[f"ns_per_mac_r{res}"] = r[key] * 1e6 / (64 * mac) if r[key] and mac else None
            r["macs_M_r32"] = (A.get(fam, {}).get("macs_res32") or 0) / 1e6
            r["ops_compute"] = (B.get(fam, {}).get("ops") or {}).get("ops_compute")
            r["cpu1"] = (C.get(fam, {}).get("threads1") or {}).get("median_ms")
            r["cpu4"] = (C.get(fam, {}).get("threads4") or {}).get("median_ms")
            rows[fam] = r
        rr = rows.get(ref, {})
        for fam, r in rows.items():
            for res in (32, 48, 64):
                a, b = r.get(f"ns_per_mac_r{res}"), rr.get(f"ns_per_mac_r{res}")
                r[f"tpm_vs_ref_r{res}"] = a / b if a and b else None
            r["ops_vs_ref"] = r["ops_compute"] / rr["ops_compute"] if r["ops_compute"] and rr.get("ops_compute") else None
            r["cpu1_vs_ref"] = r["cpu1"] / rr["cpu1"] if r["cpu1"] and rr.get("cpu1") else None
        e = rows.get("ECN b5 32/7/8", {})
        pers = e["tpm_vs_ref_r64"] / e["tpm_vs_ref_r32"] if e.get("tpm_vs_ref_r64") and e.get("tpm_vs_ref_r32") else None
        checks = [
            ("CUDA graph menghilangkan < 30% waktu ECN pada batch 256 (eager/graph <= 1,3)", e.get("eg_ratio256"), None if e.get("eg_ratio256") is None else e["eg_ratio256"] <= 1.3),
            ("CUDA graph menghilangkan > 60% waktu ResNet-tiny pada batch 64 (eager/graph >= 2,5)", rr.get("eg_ratio64"), None if rr.get("eg_ratio64") is None else rr["eg_ratio64"] >= 2.5),
            ("Rasio waktu per MAC ECN/ResNet-tiny (graph, batch 64) pada resolusi 64 antara 50% dan 100% dari yang pada resolusi 32", pers, None if pers is None else 0.5 <= pers <= 1.0),
            ("Operasi per langkah ECN >= 5x ResNet-tiny", e.get("ops_vs_ref"), None if e.get("ops_vs_ref") is None else e["ops_vs_ref"] >= 5),
            ("Latensi CPU 1 utas ECN/ResNet-tiny >= 5x", e.get("cpu1_vs_ref"), None if e.get("cpu1_vs_ref") is None else e["cpu1_vs_ref"] >= 5)]
        out[tag] = {"gpu": m["meta"]["gpu"], "cpu": m["meta"]["cpu"], "baris": rows, "perkiraan": [{"teks": t, "nilai": v, "terpenuhi": ok} for t, v, ok in checks]}
    return out


def blind_predictions(tab10, tab_t):
    """Skor prediksi buta README 30.18: rasio waktu latih per run terhadap ResNet-tiny; lolos bila terukur dalam faktor 1,5 dari prediksi (0,67 sampai 1,5 kali)."""
    f = RES / "public" / "prediksi_volume_terkunci.json"
    if not f.exists():
        return None
    P = json.loads(f.read_text(encoding="utf-8"))
    out = {}
    for key, tab, ref, blind in (("cifar10_1650", tab10, "ResNet-tiny", ("ResNet-8", "MobileNetV3-small", "MobileNetV2", "ShuffleNetV2", "GhostNet")),
                                 ("tin32_5060", tab_t, "ResNet-tiny", ("ResNet-8", "MobileNetV3-small", "RepNet", "ECN b5 7/8"))):
        rows = []
        for fam, pr in P[key].items():
            a, b = tab.get(fam), tab.get(ref)
            if not a or not b or a["n"] == 0 or b["n"] == 0:
                continue
            meas = a["min_mean"] / b["min_mean"]
            ok = lambda pred: 1 / 1.5 <= meas / pred <= 1.5  # noqa: E731
            rows.append({"keluarga": fam, "buta": fam in blind, "n": a["n"], "n_ref": b["n"], "terukur": meas, "prediksi_volume": pr["volume"], "prediksi_mac": pr["mac"], "volume_lolos": ok(pr["volume"]), "mac_lolos": ok(pr["mac"])})
        bl = [r for r in rows if r["buta"] and r["n"] >= 3]
        out[key] = {"baris": rows, "buta_selesai": len(bl), "buta_total": len(blind), "volume_lolos": sum(r["volume_lolos"] for r in bl), "mac_lolos": sum(r["mac_lolos"] for r in bl)}
    return out


XT_LABEL = {"resnettiny": "ResNet-tiny", "repnet": "RepNet", "resnet8": "ResNet-8", "mbv3small": "MobileNetV3-small", "mbv2": "MobileNetV2", "shufflenetv2": "ShuffleNetV2",
            "ghostnet": "GhostNet", "ecn_b5_32_78": "ECN b5 32/7/8"}
XT_TARGETS = (85.0, 88.0, 89.0, 90.0)       # dikunci di README 30.23 sebelum data


def _tta_one(points, target):
    """points = [(detik, akurasi)] urut menaik menurut waktu; waktu ke target dengan interpolasi linear akurasi terhadap log waktu; None bila tidak tercapai; (waktu, True) bila titik pertama sudah >= target."""
    pts = sorted(points)
    if pts[0][1] >= target:
        return pts[0][0], True
    for (t0, a0), (t1, a1) in zip(pts, pts[1:]):
        if a0 < target <= a1:
            return math.exp(math.log(t0) + (target - a0) / (a1 - a0) * (math.log(t1) - math.log(t0))), False
    return None, False


def time_to_accuracy(rows):
    """XT (README 30.23): waktu-ke-akurasi per keluarga dan target; putusan 'tercepat' hanya bila n=3 dan batas bawah Welch (waktu pesaing terdekat / waktu keluarga) > 1,0."""
    xt = [r for r in rows if r["stage"] == "XT" and r["dataset"] == "cifar10" and "5060" in r["gpu"]]
    if not xt:
        return None
    by = {}
    for r in xt:
        fam = r["tag"].split("_c117450_E")[0]
        by.setdefault((fam, r["seed"]), []).append((r["train_time_s"], r["test_acc"], r["epochs"]))
    fams = sorted({k[0] for k in by})
    out = {"n_run": len(xt), "target": list(XT_TARGETS), "keluarga": {}}
    for fam in fams:
        seeds = sorted(sd for (f, sd) in by if f == fam)
        rec = {"label": XT_LABEL.get(fam, fam), "seed": seeds, "epoch_tersedia": sorted({e for sd in seeds for _, _, e in by[(fam, sd)]}), "per_target": {}}
        for T in XT_TARGETS:
            res = [_tta_one([(t, a) for t, a, _ in by[(fam, sd)]], T) for sd in seeds]
            ok = [r_[0] for r_ in res if r_[0] is not None]
            rec["per_target"][str(int(T))] = {"n_tercapai": len(ok), "n": len(seeds), "menit": [x / 60 for x in ok], "mean_menit": (st.mean(ok) / 60 if ok else None), "sd_menit": (st.stdev(ok) / 60 if len(ok) > 1 else None),
                                              "batas_bawah_titik_pertama": any(r_[1] for r_ in res)}
        rec["akurasi_200"] = [a for sd in seeds for t, a, e in by[(fam, sd)] if e == 200]
        rec["menit_200"] = [t / 60 for sd in seeds for t, a, e in by[(fam, sd)] if e == 200]
        out["keluarga"][fam] = rec
    verd = {}
    for T in XT_TARGETS:
        k = str(int(T))
        cand = [(f, r_["per_target"][k]) for f, r_ in out["keluarga"].items() if r_["per_target"][k]["n_tercapai"] == r_["per_target"][k]["n"] and r_["per_target"][k]["n"] >= 3]
        cand.sort(key=lambda x: x[1]["mean_menit"])
        entry = {"urutan": [(out["keluarga"][f]["label"], c["mean_menit"]) for f, c in cand],
                 "tidak_tercapai": [r_["label"] for f, r_ in out["keluarga"].items() if r_["per_target"][k]["n_tercapai"] < r_["per_target"][k]["n"]]}
        if len(cand) >= 2:
            a, b = cand[0][1]["menit"], cand[1][1]["menit"]
            w = welch([math.log(x) for x in b], [math.log(x) for x in a])
            entry["tercepat"] = out["keluarga"][cand[0][0]]["label"]
            entry["pesaing_terdekat"] = out["keluarga"][cand[1][0]]["label"]
            entry["rasio"] = math.exp(w[0])
            entry["rasio_lo"] = math.exp(w[1])
            entry["tercepat_pasti"] = bool(w[1] > 0)
        verd[k] = entry
    out["putusan"] = verd
    return out


def main():
    rows = load()
    out = {"jumlah_run": len(rows)}
    t1 = table(rows, C10_1650, "cifar10", "1650")
    v1 = verdicts(t1, A_FAMS, [f for f in C10_1650 if f not in A_FAMS])
    t2 = table(rows, TIN_5060, "tin32", "5060")
    v2 = verdicts(t2, A_FAMS, [f for f in TIN_5060 if f not in A_FAMS])
    out.update({"cifar10_gtx1650": {"tabel": t1, "pasangan": v1}, "tin32_rtx5060": {"tabel": t2, "pasangan": v2}, "ablasi_XA": ablation(rows), "jalur_tin32": tin_recipe(rows), "mekanisme": mechanism_summary(), "prediksi_buta": blind_predictions(t1, t2), "waktu_ke_akurasi": time_to_accuracy(rows), "qs_slot10": qs_verdicts(rows), "xt_200_v1": xt_v1(rows)})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    show("CIFAR-10, anggaran 117.450, GTX 1650 fp32 (G1 + QB + XE + XB)", t1)
    show("tin32, anggaran 117.450, RTX 5060 bf16 (XD)", t2)
    for name, v in (("CIFAR-10 GTX 1650", v1), ("tin32 RTX 5060", v2)):
        print(f"\nPasangan primer V1: {name}")
        for r in v:
            if "ratio" in r:
                print(f"  {r['A']:12s} vs {r['B']:18s}: waktu B/A {r['ratio']:.2f}x (IK95 {r['ratio_lo']:.2f}-{r['ratio_hi']:.2f}); akurasi A-B {r['dacc']:+.2f} (IK95 {r['dacc_lo']:+.2f} sampai {r['dacc_hi']:+.2f}; p Holm {r['p_acc_holm']:.3f}) -> {r['kelas']}")
            else:
                print(f"  {r['A']:12s} vs {r['B']:18s}: titik waktu B/A {r['ratio_point']:.2f}x, akurasi A-B {r['dacc_point']:+.2f} -> {r['kelas']}")
    ab = out["ablasi_XA"]
    print("\nAblasi XA (ResNet-tiny CIFAR-100): n per sel", ab["n"], "| rata-rata", {k: (round(v, 2) if v is not None else None) for k, v in ab["mean"].items()})
    for c in ab["kontras_vs_00_45k"]:
        print(f"  {c['sel']}: {c['selisih']:+.2f} (IK95 {c['lo']:+.2f} sampai {c['hi']:+.2f}; p Holm {c['p_holm']:.3f}) {'MENOLONG' if c['menolong'] else '-'}")
    print("\nJalur pada tin32:", json.dumps(out["jalur_tin32"], ensure_ascii=False))
    tta = out.get("waktu_ke_akurasi")
    if tta:
        print(f"\nWaktu-ke-akurasi (XT; RTX 5060; {tta['n_run']} run)")
        for T, v in tta["putusan"].items():
            print(f"  target {T}%: urutan {[(a, round(b, 1)) for a, b in v['urutan']]}; tidak tercapai: {v['tidak_tercapai']}" + (f"; tercepat {v['tercepat']} ({'PASTI' if v['tercepat_pasti'] else 'belum pasti'}; pesaing {v['pesaing_terdekat']} {v['rasio']:.2f}x, batas bawah {v['rasio_lo']:.2f}x)" if "tercepat" in v else ""))
    xv = out.get("xt_200_v1")
    if xv:
        print("\nV1 pada RTX 5060, CIFAR-10, 200 epoch (XT; replikasi QB pada kelompok perangkat keras kedua):")
        for r in xv["pasangan"]:
            if "ratio" in r:
                print(f"  {r['A']:12s} vs {r['B']:18s}: waktu B/A {r['ratio']:.2f}x (IK95 {r['ratio_lo']:.2f}-{r['ratio_hi']:.2f}); akurasi A-B {r['dacc']:+.2f} (IK95 {r['dacc_lo']:+.2f} sampai {r['dacc_hi']:+.2f}; p Holm {r['p_acc_holm']:.3f}) -> {r['kelas']}")
    qsv = out.get("qs_slot10")
    if qsv:
        print(f"\nQ-speed slot S10 (GTX 1650; {qsv['n_run']} run); pasangan pada 200 epoch (aturan 27.4):")
        for r in qsv["pares_200_epoch"]:
            if "ratio" in r:
                print(f"  {r['A']:16s} vs {r['B']:20s}: waktu B/A {r['ratio']:.2f}x (IK95 {r['ratio_lo']:.2f}-{r['ratio_hi']:.2f}); akurasi A-B {r['dacc']:+.2f} (IK95 {r['dacc_lo']:+.2f} sampai {r['dacc_hi']:+.2f}) -> {r['kelas']}")
            else:
                print(f"  {r['A']:16s} vs {r['B']:20s}: titik B/A {r['ratio_point']:.2f}x, A-B {r['dacc_point']:+.2f} -> {r['kelas']}")
    bp = out.get("prediksi_buta") or {}
    for key, v in bp.items():
        print(f"\nPrediksi buta (README 30.18) {key}: keluarga buta selesai n>=3 = {v['buta_selesai']}/{v['buta_total']}; volume lolos {v['volume_lolos']}, MAC lolos {v['mac_lolos']}")
        for r in v["baris"]:
            print(f"  {r['keluarga']:20s} {'buta ' if r['buta'] else 'terlihat'} n={r['n']}: terukur {r['terukur']:.2f}x | volume {r['prediksi_volume']:.2f}x ({'lolos' if r['volume_lolos'] else 'GAGAL'}) | MAC {r['prediksi_mac']:.2f}x ({'lolos' if r['mac_lolos'] else 'GAGAL'})")
    for tag, mm in out["mekanisme"].items():
        print(f"\nMekanisme (XM) {tag}: {mm['gpu']}; CPU {mm['cpu']}")
        for c in mm["perkiraan"]:
            print(f"  {'TERPENUHI' if c['terpenuhi'] else ('TIDAK' if c['terpenuhi'] is not None else 'n/a'):9s} {c['teks']} -> {c['nilai'] if c['nilai'] is None else round(c['nilai'], 3)}")
    print("\ntersimpan", OUT)


if __name__ == "__main__":
    main()
