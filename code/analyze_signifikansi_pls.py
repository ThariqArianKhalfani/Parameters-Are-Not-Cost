# -*- coding: utf-8 -*-
"""Signifikansi PLS-Net v1 lawan tiap model di CIFAR-10, 200 epoch, pada RTX 5060 (XN5 lawan XT) dan GTX 1650 (XF lawan G1, QB, XB, XE), n = 3 seed: selisih akurasi dan rasio waktu latih dengan selang Welch 95 % (log waktu), plus rasio latensi inferensi (GTX 1650: latency_all_1650.json). Deskriptif; README 30.73. Pemakaian: python analyze_signifikansi_pls.py"""
import json, math, statistics as st, collections
import analyze_q1 as q
rows = q.load()
import pathlib
R = str(pathlib.Path(__file__).resolve().parents[1] / "results") + "/"

def grp(g, cond):
    return [r for r in rows if r["dataset"] == "cifar10" and r["epochs"] == 200 and ("1650" in r["gpu"]) == (g == "1650") and cond(r)]

def sel1650():
    m = {}
    f = lambda **kw: [r for r in rows if r["dataset"] == "cifar10" and r["epochs"] == 200 and "1650" in r["gpu"] and r["stage"] not in ("QS", "Q2s") and all((r[k] == v) for k, v in kw.items())]
    m["PLS-Net v1"] = [r for r in f(model="pls") if r["tag"].startswith("pls1_")]
    m["ResNet-tiny"] = f(model="resnettiny", size=19)
    m["RepNet"] = f(model="repnet", size=20)
    m["ResNet-8"] = f(model="cifarresnet", size=8)
    m["MobileNetV3-small"] = f(model="mbv3small")
    for k, mm in (("MobileNetV2", "mbv2"), ("ShuffleNetV2", "shufflenetv2"), ("GhostNet", "ghostnet")):
        m[k] = f(model=mm)
    m["ECN"] = [r for r in f(model="ecn") if r["size"] == 32 and list(r["blocks"]) == [5, 7, 8]]
    return m

def sel5060():
    m = {}
    f = lambda stage, tag: [r for r in rows if r["dataset"] == "cifar10" and "5060" in r["gpu"] and r["stage"] == stage and r["tag"] == tag]
    m["PLS-Net v1"] = f("XN5", "pls1_E200")
    for k, t in (("ResNet-tiny", "resnettiny"), ("RepNet", "repnet"), ("ResNet-8", "resnet8"), ("MobileNetV3-small", "mbv3small"), ("MobileNetV2", "mbv2"), ("ShuffleNetV2", "shufflenetv2"), ("GhostNet", "ghostnet")):
        m[k] = f("XT", f"{t}_c117450_E200")
    return m

lat1650 = json.load(open(R + "latency_all_1650.json", encoding="utf-8"))["entradas"]
tagmap = {"PLS-Net v1": "pls1", "ResNet-tiny": "resnettiny", "RepNet": "repnet", "ResNet-8": "resnet8", "MobileNetV3-small": "mbv3small", "MobileNetV2": "mbv2", "ShuffleNetV2": "shufflenetv2", "GhostNet": "ghostnet", "ECN": "ecn_b5_32_78"}
def lat(name):
    e = lat1650["cifar10|" + tagmap[name]]
    return e["gpu"]["fp32|NCHW|eager"]["median_ms"], e["gpu"]["fp32|NCHW|graph"]["median_ms"], e["cpu"]["threads1"]["median_ms"]

def cls(d, lo, hi, ratio_lo, ratio_hi):
    # ratio = rival/PLS (>1 => PLS lebih cepat/murah). IK95 dari Welch pada log
    acc = "lebih akurat" if lo > 0 else ("kurang akurat" if hi < 0 else "akurasi seri")
    spd = "lebih cepat" if ratio_lo > 1.0 else ("lebih lambat" if ratio_hi < 1.0 else "waktu seri")
    return f"{spd}, {acc}"

OUT = {}


def compare(m, label, lats=None):
    P = m["PLS-Net v1"]
    pa = [r["test_acc"] for r in P]; pt = [math.log(r["train_time_s"]) for r in P]
    print(f"\n=== {label}: PLS-Net v1 (n={len(P)}) acc {st.mean(pa):.2f}, treino {st.mean(r['train_time_s'] for r in P)/60:.1f} min ===")
    print(f"{'lawan':18s} {'n':>2s} {'acc':>6s} {'d_acc [IK95]':>22s} | {'waktu lawan/PLS':>16s} -> treino | latensi GPU eager lawan/PLS | CPU1 lawan/PLS")
    for k, rs in m.items():
        if k == "PLS-Net v1" or not rs: continue
        a = [r["test_acc"] for r in rs]; t = [math.log(r["train_time_s"]) for r in rs]
        d, lo, hi = q.welch(pa, a)[:3]
        tw = q.welch(t, pt)    # log(lawan) - log(PLS)
        rt, rlo, rhi = math.exp(tw[0]), math.exp(tw[1]), math.exp(tw[2])
        rec = {"n": len(rs), "acc": st.mean(a), "d": d, "lo": lo, "hi": hi, "razao": rt, "razao_lo": rlo, "razao_hi": rhi, "classe": cls(d, lo, hi, rlo, rhi)}
        if lats and k in tagmap:
            lp, lk = lats("PLS-Net v1"), lats(k)
            rec.update({"lat_gpu_eager": lk[0] / lp[0], "lat_gpu_graph": lk[1] / lp[1], "lat_cpu1": lk[2] / lp[2]})
        OUT.setdefault(label, {"pls": {"n": len(P), "acc": st.mean(pa), "min": st.mean(r["train_time_s"] for r in P) / 60}, "pares": {}})["pares"][k] = rec
        line = f"{k:18s} {len(rs):>2d} {st.mean(a):6.2f} {d:+6.2f} [{lo:+5.2f},{hi:+5.2f}]   | {rt:5.2f}x [{rlo:4.2f},{rhi:4.2f}] -> {cls(d, lo, hi, rlo, rhi):32s}"
        if lats and k in tagmap:
            lp, lk = lats("PLS-Net v1"), lats(k)
            line += f"| GPU eager {lk[0]/lp[0]:4.2f}x, graph {lk[1]/lp[1]:4.2f}x | CPU {lk[2]/lp[2]:4.2f}x"
        print(line)

m50 = sel5060()
compare(m50, "RTX 5060", None)
m16 = sel1650()
compare(m16, "GTX 1650", lat)
(pathlib.Path(R) / "public" / "analysis_sig_pls.json").write_text(json.dumps(OUT, indent=1, ensure_ascii=False), encoding="utf-8")
print("tersimpan results/public/analysis_sig_pls.json")
