# -*- coding: utf-8 -*-
"""Inferensi: muat checkpoint, hitung MAC, ukur latensi (batch-1, throughput), memori, dengan variasi presisi, channels_last, dan CUDA graph (README bagian 4 dan 6)."""
from __future__ import annotations

import copy
import statistics

import torch

from models import build, to_deploy


def load_ckpt(path, device="cuda"):
    ck = torch.load(path, map_location=device, weights_only=True)
    info = ck["info"]
    m = build(info["name"], info["in_ch"], info["num_classes"], info["size"], info["blocks"])
    m.load_state_dict(ck["state"])
    return m.to(device).eval(), ck["cfg"], info


def macs(model, input_shape, device="cuda") -> float:
    """MAC = FLOPs/2 dari FlopCounterMode pada satu gambar (model inferensi)."""
    from torch.utils.flop_counter import FlopCounterMode

    m = copy.deepcopy(model).to(device).eval()
    x = torch.randn(1, *input_shape, device=device)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        m(x)
    return fc.get_total_flops() / 2.0


def _pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


@torch.no_grad()
def latency(model, x, iters: int = 300, warm: int = 50, graph: bool = False) -> dict:
    """Median dan p95 (ms) per forward dengan CUDA event; graph=True memakai CUDA graph (hapus beban peluncuran kernel)."""
    dev = x.device
    for _ in range(warm):
        model(x)
    torch.cuda.synchronize(dev)
    run = lambda: model(x)
    if graph:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                model(x)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            model(x)
        run = g.replay
        for _ in range(20):
            run()
        torch.cuda.synchronize(dev)
    times = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        run()
        b.record()
        torch.cuda.synchronize(dev)
        times.append(a.elapsed_time(b))
    return {"median_ms": statistics.median(times), "p95_ms": _pct(times, 0.95)}


def bench_model(deploy_model, input_shape, device="cuda") -> dict:
    """Latensi batch-1 untuk kombinasi presisi x channels_last x CUDA graph, throughput batch 256, dan puncak memori inferensi."""
    out = {}
    for dtype_name, dtype in (("fp32", torch.float32), ("fp16", torch.float16), ("bf16", torch.bfloat16)):
        for cl in (False, True):
            for graph in (False, True):
                key = f"{dtype_name}|{'CL' if cl else 'NCHW'}|{'graph' if graph else 'eager'}"
                if dtype_name == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):   # GPU Turing (GTX 1650, README 22.8): bf16 dilewati agar penangkapan graph tidak merusak konteks CUDA
                    out[key] = {"error": "bf16 tidak didukung asli oleh GPU ini (dilewati)"}
                    continue
                try:
                    m = copy.deepcopy(deploy_model).to(device).to(dtype).eval()
                    x = torch.randn(1, *input_shape, device=device, dtype=dtype)
                    if cl:
                        m, x = m.to(memory_format=torch.channels_last), x.contiguous(memory_format=torch.channels_last)
                    out[key] = latency(m, x, graph=graph)
                except Exception as e:  # noqa: BLE001  (misalnya bf16 tidak didukung GPU Turing)
                    out[key] = {"error": f"{type(e).__name__}: {str(e)[:80]}"}
    thr = {}
    for dtype_name, dtype in (("fp32", torch.float32), ("fp16", torch.float16)):
        try:
            m = copy.deepcopy(deploy_model).to(device).to(dtype).eval().to(memory_format=torch.channels_last)
            x = torch.randn(256, *input_shape, device=device, dtype=dtype).contiguous(memory_format=torch.channels_last)
            r = latency(m, x, iters=50, warm=10)
            thr[dtype_name] = 256.0 / (r["median_ms"] / 1000.0)
        except Exception as e:  # noqa: BLE001
            thr[dtype_name] = f"error: {type(e).__name__}"
    out["throughput_img_per_s_b256_CL"] = thr
    torch.cuda.reset_peak_memory_stats(device)
    m = copy.deepcopy(deploy_model).to(device).eval()
    with torch.no_grad():
        m(torch.randn(1, *input_shape, device=device))
    out["peak_mem_mib_b1_fp32"] = torch.cuda.max_memory_allocated(device) / 2**20
    return out


def cap_vram(gb: float, device=0) -> float:
    """Batasi alokator PyTorch ke gb gigabyte (emulasi 4 GB). Hanya menguji kelayakan memori, bukan kecepatan GPU lain."""
    total = torch.cuda.get_device_properties(device).total_memory / 2**30
    frac = min(1.0, gb / total)
    torch.cuda.set_per_process_memory_fraction(frac, device)
    return frac
