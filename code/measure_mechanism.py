# -*- coding: utf-8 -*-
"""Pengukuran mekanisme dan latensi CPU (README 30.8; dikunci SEBELUM data). Dijalankan sebagai pseudo-tahap `XM` (run_experiments.py --stage XM)
SAAT GPU KOSONG dan tidak ada proses latih lain (rantai berurutan). Bukan pelatihan.

Isi (satu berkas keluaran results/mechanism_<tag>.json per mesin; idempoten: bila sudah ada, tidak diukur ulang kecuali --force):
 A. Skala resolusi: waktu satu langkah latih (maju + mundur + SGD) pada batch 64 untuk resolusi 32, 48, 64, plus batch 256 pada 32 (kondisi latih sebenarnya),
    dalam MODE BIASA dan CUDA GRAPH. Dari sini: waktu per MAC dan apakah selisih kecepatan menyusut saat resolusi naik (dominan beban peluncuran/kernel kecil)
    atau tetap (dominan efisiensi kernel itu sendiri).
 B. Profil kernel (torch.profiler) satu langkah latih batch 256, 32x32, mode biasa: jumlah kernel per langkah, waktu kernel total, rata-rata durasi kernel,
    pangsa waktu per kategori (klasifikasi HEURISTIK berdasarkan nama kernel: depthwise, batchnorm, elementwise, konvolusi padat/gemm, reduksi, operasi memori, lain),
    dan pangsa GPU sibuk terhadap waktu dinding.
 C. Latensi CPU batch-1 (model inferensi, fp32, 1 dan 4 utas), median dan p95 dari 200 pengulangan.
Himpunan model: keluarga pada anggaran 117.450 par. CIFAR-10 (ukuran terbesar yang muat) + ECN dan ThriftyRes yang dipublikasikan. Tanpa data nyata (masukan acak).
"""
from __future__ import annotations

import argparse
import copy
import json
import platform
import re
import statistics
import subprocess
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from common import RESULTS
from infer import macs
from models import build, deploy_params, to_deploy

CAP = 117450


def fit(model, blocks, ncls=10, cap=CAP):
    best = None
    for c in range(3, 400):
        try:
            p = deploy_params(build(model, 3, ncls, c, blocks))
        except Exception:  # noqa: BLE001
            continue
        if p <= cap:
            best = c
        else:
            break
    return best


def families():
    return [("ResNet-tiny", "resnettiny", fit("resnettiny", (1, 1, 1)), (1, 1, 1)), ("RepNet", "repnet", fit("repnet", None), None),
            ("ResNet-8", "cifarresnet", 8, None), ("MobileNetV3-small", "mbv3small", 0.2, None), ("MobileNetV2", "mbv2", fit("mbv2", None), None),
            ("ShuffleNetV2", "shufflenetv2", fit("shufflenetv2", None), None), ("GhostNet", "ghostnet", fit("ghostnet", None), None),
            ("ECN b5 32/7/8", "ecn", 32, (5, 7, 8)), ("ThriftyRes T15 (33K)", "thriftyres", fit("thriftyres", (15, 5), cap=32946), (15, 5)),
            # PLS-Net (README 30.36, 30.37) e controles de XN5 (README 30.39): anexados no FIM para nao mudar os indices do modo --smoke; pedidos com --only "pls|aligned|..." (README 30.42)
            ("PLS-Net v1", "pls", 1, None), ("PLS-Net v2 (no repetition)", "pls", 2, None), ("PLS-Net v4", "pls", 4, None), ("PLS-Net v12", "pls", 12, None),
            ("Aligned ResNet 16/32/80", "alres", 1, None)]


def kcat(name: str) -> str:
    n = name.lower()
    if "depthwise" in n or "dwconv" in n or "grouped" in n:
        return "depthwise"
    if "batch_norm" in n or "batchnorm" in n or "bn_" in n or "cudnn::bn" in n:
        return "batchnorm"
    if "nchw" in n or "nhwc" in n or "memcpy" in n or "memset" in n or "copy" in n or "cat" in n or "fill" in n or "index" in n or "gather" in n or "pad" in n or "permute" in n:
        return "memory_ops"
    if "gemm" in n or "xmma" in n or "cutlass" in n or "implicit" in n or "conv" in n or "winograd" in n or "fprop" in n or "dgrad" in n or "wgrad" in n or "cudnn" in n:
        return "conv_dense_or_gemm"
    if "elementwise" in n or "vectorized" in n or "relu" in n or "sigmoid" in n or "activation" in n or "mul" in n or "add" in n:
        return "elementwise"
    if "reduce" in n or "softmax" in n or "nll" in n or "sum" in n or "mean" in n:
        return "reduction"
    return "other"


def _dur(e) -> float:
    for a in ("device_time_total", "device_time", "cuda_time_total", "cuda_time"):
        v = getattr(e, a, None)
        if v is not None:
            return float(v)
    return 0.0


class Rig:
    """Satu model + masukan acak + optimizer untuk langkah latih sintetis."""

    def __init__(self, model, bs, res, dev, amp, cl):
        self.dev, self.amp = dev, amp
        self.model = copy.deepcopy(model).to(dev).train()
        self.x = torch.randn(bs, 3, res, res, device=dev)
        self.y = torch.randint(0, 10, (bs,), device=dev)
        if cl:
            self.model = self.model.to(memory_format=torch.channels_last)
            self.x = self.x.contiguous(memory_format=torch.channels_last)
        self.opt = torch.optim.SGD(self.model.parameters(), lr=1e-3, momentum=0.9, nesterov=True)
        self.graph = None

    def step(self):
        self.opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            loss = F.cross_entropy(self.model(self.x), self.y)
        loss.backward()
        self.opt.step()

    def capture(self):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self.step()
        torch.cuda.current_stream().wait_stream(s)
        self.opt.zero_grad(set_to_none=True)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
                loss = F.cross_entropy(self.model(self.x), self.y)
            loss.backward()
            self.opt.step()

    def run(self):
        if self.graph is not None:
            self.graph.replay()
        else:
            self.step()

    def time_ms(self, n, reps):
        for _ in range(8):
            self.run()
        torch.cuda.synchronize()
        out = []
        for _ in range(reps):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(n):
                self.run()
            b.record()
            torch.cuda.synchronize()
            out.append(a.elapsed_time(b) / n)
        return statistics.median(out), out


def part_a(fams, dev, amp, cl, smoke):
    res_list = (32,) if smoke else (32, 48, 64)
    out = {}
    for label, model, size, blocks in fams:
        m = build(model, 3, 10, size, blocks)
        rec = {}
        configs = [(256, 32)] + [(64, r) for r in res_list]
        for bs, res in configs:
            for mode in ("eager", "graph"):
                key = f"bs{bs}_res{res}_{mode}"
                try:
                    rig = Rig(m, bs, res, dev, amp, cl)
                    if mode == "graph":
                        rig.capture()
                    ms, reps = rig.time_ms(10 if smoke else 30, 2 if smoke else 3)
                    rec[key] = {"ms_step": ms, "reps": reps}
                except Exception as ex:  # noqa: BLE001
                    rec[key] = {"error": f"{type(ex).__name__}: {str(ex)[:120]}"}
                finally:
                    rig = None
                    torch.cuda.empty_cache()
            try:
                rec[f"macs_res{res}"] = macs(to_deploy(m), (3, res, res), "cpu")
            except Exception as ex:  # noqa: BLE001
                rec[f"macs_res{res}"] = None
        out[label] = rec
        print(f"[A] {label}: " + ", ".join(f"{k}={v['ms_step']:.1f}" for k, v in rec.items() if isinstance(v, dict) and "ms_step" in v), flush=True)
    return out


OP_CATS = (("convolution", ("convolution",)), ("batchnorm", ("batch_norm", "cudnn_batch_norm", "native_batch_norm")), ("activation", ("relu", "hardtanh", "hardsigmoid", "hardswish", "silu", "sigmoid", "threshold_backward", "hardtanh_backward")),
           ("add_mul", ("add", "mul", "div", "sub", "neg")), ("cat_copy", ("cat", "copy_", "clone", "_to_copy", "contiguous")), ("matmul", ("mm", "addmm", "bmm", "matmul")),
           ("reduction", ("mean", "sum", "max_pool", "avg_pool", "adaptive_avg_pool", "mean_dim", "sum_dim")), ("optimizer", ("_foreach", "zero_", "fill_")))
VIEW_OPS = {"view", "reshape", "_unsafe_view", "t", "transpose", "permute", "expand", "select", "slice", "squeeze", "unsqueeze", "detach", "alias", "as_strided", "split", "chunk",
            "unbind", "narrow", "flatten", "view_as", "unflatten", "split_with_sizes", "_reshape_alias", "lift_fresh", "t_", "is_same_size", "numel", "size", "stride"}


def count_ops(rig) -> dict:
    """Jumlah operasi aten yang dipanggil dalam SATU langkah latih (maju + mundur + SGD), tanpa CUPTI: TorchDispatchMode (benang autograd ikut tercatat). Operasi yang hanya mengubah tampilan (view, reshape, ...) dihitung terpisah."""
    import collections

    from torch.utils._python_dispatch import TorchDispatchMode

    class _C(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.c = collections.Counter()

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.c[func.overloadpacket.__name__] += 1
            return func(*args, **(kwargs or {}))

    rig.run()
    torch.cuda.synchronize()
    with _C() as m:
        rig.run()
        torch.cuda.synchronize()
    tot = sum(m.c.values())
    views = sum(v for k, v in m.c.items() if k in VIEW_OPS)
    cats = {name: sum(v for k, v in m.c.items() if any(k.startswith(p) or k == p for p in pats)) for name, pats in OP_CATS}
    return {"ops_total": tot, "ops_view_only": views, "ops_compute": tot - views, "by_category": cats, "top": m.c.most_common(8)}


def part_b(fams, dev, amp, cl, smoke, bs=256):
    """B1: jumlah operasi aten per langkah (tanpa CUPTI) dan waktu rata-rata per operasi dalam mode graph; B2: profil kernel CUPTI bila tersedia (di GPU laptop Windows ini CUPTI gagal pada uji 2026-11-11)."""
    from torch.profiler import ProfilerActivity, profile

    out = {}
    for label, model, size, blocks in fams:
        rig = None
        try:
            m = build(model, 3, 10, size, blocks)
            rig = Rig(m, bs, 32, dev, amp, cl)
            wall, _ = rig.time_ms(5 if smoke else 15, 1 if smoke else 3)            # waktu dinding per langkah, mode biasa
            rec = {"wall_ms_step_eager": wall, "ops": count_ops(rig)}
            torch.cuda.empty_cache()                 # lepas aktivasi mode biasa yang tercadangkan sebelum menangkap graph (GPU 4 GB)
            rig2 = Rig(m, bs, 32, dev, amp, cl)
            rig2.capture()
            gms, _ = rig2.time_ms(10 if smoke else 30, 1 if smoke else 3)
            rec["wall_ms_step_graph"] = gms
            rec["us_per_compute_op_graph"] = gms * 1e3 / max(1, rec["ops"]["ops_compute"])
            rig2 = None
            try:
                steps = 2 if smoke else 5
                with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
                    for _ in range(steps):
                        rig.run()
                    torch.cuda.synchronize()
                ks = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
                if ks:
                    cats, cnts, tot = {}, {}, 0.0
                    for e in ks:
                        d = _dur(e)
                        c = kcat(e.name)
                        cats[c] = cats.get(c, 0.0) + d
                        cnts[c] = cnts.get(c, 0) + 1
                        tot += d
                    n = len(ks)
                    rec["cupti"] = {"kernels_per_step": n / steps, "gpu_busy_ms_step": tot / steps / 1e3, "mean_kernel_us": tot / n, "busy_fraction_eager": (tot / steps / 1e3) / wall,
                                    "share_time": {k: v / tot for k, v in sorted(cats.items(), key=lambda kv: -kv[1])}, "count_per_step": {k: v / steps for k, v in cnts.items()}}
                else:
                    rec["cupti"] = None
            except Exception as ex:  # noqa: BLE001
                rec["cupti_error"] = f"{type(ex).__name__}: {str(ex)[:120]}"
            out[label] = rec
            print(f"[B] {label}: {rec['ops']['ops_compute']} operasi/langkah (+{rec['ops']['ops_view_only']} tampilan), eager {wall:.1f} ms, graph {gms:.1f} ms, {rec['us_per_compute_op_graph']:.1f} us/operasi"
                  + (f", CUPTI {rec['cupti']['kernels_per_step']:.0f} kernel" if rec.get("cupti") else ", tanpa CUPTI"), flush=True)
        except Exception as ex:  # noqa: BLE001
            out[label] = {"error": f"{type(ex).__name__}: {str(ex)[:160]}"}
            print(f"[B] {label}: GALAT {out[label]['error']}", flush=True)
        finally:
            rig = None
            torch.cuda.empty_cache()
    return out


def part_c(fams, smoke):
    out = {}
    n_th0 = torch.get_num_threads()
    for label, model, size, blocks in fams:
        m = build(model, 3, 10, size, blocks)
        d = to_deploy(m.eval()).cpu().eval()
        x = torch.randn(1, 3, 32, 32)
        rec = {}
        for th in (1, 4):
            torch.set_num_threads(th)
            iters, warm = (20, 5) if smoke else (200, 30)
            with torch.inference_mode():
                for _ in range(warm):
                    d(x)
                ts = []
                for _ in range(iters):
                    t0 = time.perf_counter()
                    d(x)
                    ts.append((time.perf_counter() - t0) * 1e3)
            ts.sort()
            rec[f"threads{th}"] = {"median_ms": statistics.median(ts), "p95_ms": ts[int(0.95 * (len(ts) - 1))], "min_ms": ts[0]}
        out[label] = rec
        print(f"[C] {label}: 1 utas {rec['threads1']['median_ms']:.2f} ms, 4 utas {rec['threads4']['median_ms']:.2f} ms", flush=True)
    torch.set_num_threads(n_th0)
    return out


def cpu_name() -> str:
    try:
        if platform.system() == "Windows":
            r = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"], capture_output=True, text=True, timeout=30)
            if r.stdout.strip():
                return r.stdout.strip().splitlines()[0].strip()
        else:
            for ln in open("/proc/cpuinfo", encoding="utf-8"):
                if ln.startswith("model name"):
                    return ln.split(":", 1)[1].strip()
    except Exception:  # noqa: BLE001
        pass
    return platform.processor()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="uji cepat: sedikit model, sedikit pengulangan, berkas keluaran terpisah")
    ap.add_argument("--parts", default="ABC")
    ap.add_argument("--bs-b", type=int, default=256, help="batch bagian B (XM2: 64 agar ECN muat di GPU 4 GB)")
    ap.add_argument("--only", default="", help="hanya keluarga yang labelnya memuat salah satu teks ini (dipisah |)")
    ap.add_argument("--out-suffix", default="", help="akhiran nama berkas keluaran (XM2: _b64)")
    a = ap.parse_args(argv)
    dev = torch.device("cuda")
    name = torch.cuda.get_device_name(0)
    tag = "5060" if "5060" in name else ("1650" if "1650" in name else re.sub(r"\W+", "_", name))
    out_path = RESULTS / f"mechanism{'_smoke' if a.smoke else ''}_{tag}{a.out_suffix}.json"
    if out_path.exists() and not a.force:
        print(f"{out_path.name} sudah ada; lewati (gunakan --force)", flush=True)
        return
    cap_major = torch.cuda.get_device_capability(0)[0]
    amp = cl = cap_major >= 8            # mengikuti resep latih per mesin: RTX 5060 bf16 + channels_last; GTX 1650 (Turing) fp32 + NCHW (G_RECIPE)
    torch.backends.cudnn.benchmark = True
    fams = families()
    if a.only:
        keys = [k.strip().lower() for k in a.only.split('|') if k.strip()]
        fams = [f for f in fams if any(k in f[0].lower() for k in keys)]
    if a.smoke:
        fams = [fams[0], fams[7]]
    meta = {"gpu": name, "capability": list(torch.cuda.get_device_capability(0)), "torch": torch.__version__, "cuda": torch.version.cuda, "cpu": cpu_name(), "host": platform.node(),
            "amp_bf16": bool(amp), "channels_last": bool(cl), "cap_params": CAP, "bs_b": a.bs_b, "parts": a.parts, "only": a.only, "smoke": a.smoke, "waktu_mulai": time.strftime("%Y-%m-%d %H:%M:%S"),
            "families": [{"label": l, "model": m, "size": s, "blocks": b, "params_deploy": deploy_params(build(m, 3, 10, s, b))} for l, m, s, b in fams]}
    try:
        meta["power_limit_w"] = subprocess.run(["nvidia-smi", "--query-gpu=power.limit,clocks.max.sm", "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    res = {"meta": meta}
    t0 = time.time()
    if "A" in a.parts:
        res["A_resolution_scaling"] = part_a(fams, dev, amp, cl, a.smoke)
    if "B" in a.parts:
        res["B_kernel_profile"] = part_b(fams, dev, amp, cl, a.smoke, a.bs_b)
    if "C" in a.parts:
        res["C_cpu_latency"] = part_c(fams, a.smoke)
    meta["detik"] = round(time.time() - t0, 1)
    meta["waktu_selesai"] = time.strftime("%Y-%m-%d %H:%M:%S")
    out_path.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"tersimpan {out_path} ({meta['detik']} detik)", flush=True)


if __name__ == "__main__":
    main()
