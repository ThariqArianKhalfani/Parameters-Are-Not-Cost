# -*- coding: utf-8 -*-
"""Latensi de inferencia (batch-1) por dataset e por modelo, com pesos aleatorios (README 30.72; a latencia nao depende dos pesos), na maquina em que roda:
  CPU: fp32, 1 e 4 threads, mediana e p95 de 200 repeticoes (apos 30 de aquecimento), modelo de inferencia (BN fundido / reparametrizado, to_deploy);
  GPU (se houver): fp32 NCHW, modo eager e CUDA graph, mediana e p95 de 300 repeticoes (infer.latency).
Entrada: latency_spec.json (make_latency_spec.py); saida: latency_all_<tag>.json ao lado do script (idempotente por entrada; --force remede).
Rodar com a maquina SEM outro processo pesado. Pemakaian: python measure_latency_all.py --tag 1650 [--spec latency_spec.json] [--out latency_all_1650.json] [--force]"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import time
from pathlib import Path

import torch

from models import build, deploy_params, to_deploy

HERE = Path(__file__).resolve().parent


def cpu_name() -> str:
    try:
        if platform.system() == "Windows":
            r = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"], capture_output=True, text=True, timeout=30)
            return r.stdout.strip()
        for ln in open("/proc/cpuinfo", encoding="utf-8"):
            if ln.startswith("model name"):
                return ln.split(":", 1)[1].strip()
    except Exception:  # noqa: BLE001
        pass
    return platform.processor() or "desconhecido"


def cpu_lat(d, x, th, iters=200, warm=30):
    torch.set_num_threads(th)
    ts = []
    with torch.inference_mode():
        for _ in range(warm):
            d(x)
        for _ in range(iters):
            t0 = time.perf_counter()
            d(x)
            ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return {"median_ms": statistics.median(ts), "p95_ms": ts[int(0.95 * (len(ts) - 1))], "min_ms": ts[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--spec", default=str(HERE / "latency_spec.json"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-gpu", action="store_true")
    a = ap.parse_args()
    out_path = Path(a.out) if a.out else HERE / f"latency_all_{a.tag}.json"
    spec = json.load(open(a.spec, encoding="utf-8"))
    use_gpu = torch.cuda.is_available() and not a.no_gpu
    res = {"meta": {"tag": a.tag, "cpu": cpu_name(), "gpu": torch.cuda.get_device_name(0) if use_gpu else None, "torch": torch.__version__, "host": platform.node(),
                    "cpu_threads_total": torch.get_num_threads(), "inicio": time.strftime("%Y-%m-%d %H:%M:%S")}, "entradas": {}}
    if out_path.exists() and not a.force:
        old = json.load(open(out_path, encoding="utf-8"))
        res["entradas"] = old.get("entradas", {})
        print(f"retomando: {len(res['entradas'])} entradas ja medidas")
    torch.backends.cudnn.benchmark = True
    if use_gpu:
        from infer import latency
    n = len(spec)
    for i, e in enumerate(spec):
        key = f"{e['dataset']}|{e['tag']}"
        if key in res["entradas"]:
            continue
        m = build(e["model"], e["in_ch"], e["nc"], e["size"], tuple(e["blocks"]) if e["blocks"] else None)
        d = to_deploy(m.eval()).eval()
        x = torch.randn(1, e["in_ch"], e["px"], e["px"])
        rec = {**{k: e[k] for k in ("dataset", "tag", "model", "size", "params", "dentro_do_teto")}, "params_deploy": int(deploy_params(m)), "cpu": {}, "gpu": {}}
        for th in (1, 4):
            rec["cpu"][f"threads{th}"] = cpu_lat(d, x, th)
        if use_gpu:
            dg = d.to("cuda").eval()
            xg = torch.randn(1, e["in_ch"], e["px"], e["px"], device="cuda")
            for gname, graph in (("fp32|NCHW|eager", False), ("fp32|NCHW|graph", True)):
                try:
                    rec["gpu"][gname] = latency(dg, xg, iters=300, warm=50, graph=graph)
                except Exception as ex:  # noqa: BLE001
                    rec["gpu"][gname] = {"error": f"{type(ex).__name__}: {str(ex)[:80]}"}
            d.cpu()
            torch.cuda.empty_cache()
        res["entradas"][key] = rec
        g1 = rec["gpu"].get("fp32|NCHW|eager", {}).get("median_ms", float("nan")) if use_gpu else float("nan")
        print(f"[{i + 1}/{n}] {key:34s} par {rec['params_deploy']:>8,d} | CPU 1 thr {rec['cpu']['threads1']['median_ms']:.2f} ms, 4 thr {rec['cpu']['threads4']['median_ms']:.2f} ms | GPU eager {g1:.2f} ms", flush=True)
        out_path.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    res["meta"]["fim"] = time.strftime("%Y-%m-%d %H:%M:%S")
    out_path.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("salvo", out_path)


if __name__ == "__main__":
    main()
