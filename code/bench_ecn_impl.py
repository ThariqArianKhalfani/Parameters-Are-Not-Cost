# -*- coding: utf-8 -*-
"""REVISAO R1c (README 30.173; protocolo e previsoes D1 a D3 gravados ANTES dos dados; docs/11_RANCANGAN_MAJOR_REVISION.md, secao 2).
Pergunta: a penalidade de custo do ECN (rekonstruksi kami) e um artefato da implementacao? Mede o tempo de UMA etapa de treino (maju + mundur + SGD; batch 256, 32x32, RTX 5060) de ECN b5 32/7/8,
ResNet-tiny (maior largura <= 117.450 par.) e PLS-Net v2028 em variantes de implementacao, no MESMO estado da GPU, GPU ociosa e sozinha:
  eager_cl   : bf16, channels_last, sem CUDA graph (implementacao de referencia)
  graph_cl   : bf16, channels_last, CUDA graph (configuracao de treino atual)
  graph_nchw : bf16, NCHW, CUDA graph
  compile_cl : torch.compile (inductor) quando o Triton funciona neste Windows; senao registrado como 'nao testavel' (nao e inventado)
Cada variante: 50 etapas de aquecimento, depois 5 repeticoes de 200 etapas (mediana e faixa). Roofline: volume de ativacao por imagem (analyze_mechanism_fit.activation_volume, modo treino) x batch x 2 bytes (bf16) x 2
(cada ativacao escrita uma vez e lida uma vez: limite INFERIOR de trafego) dividido pela largura de banda de memoria MEDIDA (copia de um tensor de 512 MB); fracao roofline = tempo-limite / tempo medido.
Saida: results/public/bench_ecn_impl.json. Registra temperatura e clock da GPU antes e depois. Uso (em code/, laptop na tomada, nenhum outro processo na GPU): python bench_ecn_impl.py"""
from __future__ import annotations

import json
import statistics as st
import subprocess
import sys
import time

import torch

import measure_mechanism as mm
from analyze_mechanism_fit import activation_volume
from common import RESULTS
from models import build

OUT = RESULTS / "public" / "bench_ecn_impl.json"
BS, RES, N_STEPS, REPS, WARM = 256, 32, 200, 5, 50


def gpu_state() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,clocks.mem,utilization.gpu,memory.used", "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"indisponivel: {e}"


def bandwidth_gbs() -> float:
    x = torch.empty(128 * 1024 * 1024, dtype=torch.float32, device="cuda")      # 512 MB
    y = torch.empty_like(x)
    x.fill_(1.0)
    for _ in range(5):
        y.copy_(x)
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(40):
        y.copy_(x)
    b.record()
    torch.cuda.synchronize()
    ms = a.elapsed_time(b) / 40
    gb = 2 * x.numel() * 4 / 1e9                         # le + escreve
    del x, y
    torch.cuda.empty_cache()
    return gb / (ms / 1e3)


def time_variant(model, variant: str, dev) -> dict:
    cl = variant != "graph_nchw"
    rig = mm.Rig(model, BS, RES, dev, True, cl)
    try:
        if variant.startswith("graph"):
            rig.capture()
        elif variant == "compile_cl":
            rig.model = torch.compile(rig.model)
            rig.step()                                     # dispara a compilacao; falha se nao ha Triton
            torch.cuda.synchronize()
        for _ in range(WARM):
            rig.run()
        torch.cuda.synchronize()
        out = []
        for _ in range(REPS):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(N_STEPS):
                rig.run()
            b.record()
            torch.cuda.synchronize()
            out.append(a.elapsed_time(b) / N_STEPS)
        return {"ms_step": st.median(out), "reps": out, "min": min(out), "max": max(out)}
    except Exception as ex:  # noqa: BLE001
        return {"erro": f"{type(ex).__name__}: {str(ex)[:200]}"}
    finally:
        del rig
        torch.cuda.empty_cache()


def main() -> None:
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    t0 = time.strftime("%Y-%m-%d %H:%M:%S")
    st_before = gpu_state()
    bw = bandwidth_gbs()
    print(f"[{t0}] GPU antes: {st_before} | largura de banda medida {bw:.0f} GB/s", flush=True)
    fams = {"ECN b5 32/7/8": ("ecn", 32, (5, 7, 8)), "ResNet-tiny": ("resnettiny", mm.fit("resnettiny", (1, 1, 1)), (1, 1, 1)), "PLS-Net v2028": ("pls", 2028, None)}
    out = {"inicio": t0, "gpu": torch.cuda.get_device_name(0), "gpu_antes": st_before, "largura_banda_gbs": bw, "batch": BS, "res": RES, "passos_por_repeticao": N_STEPS, "repeticoes": REPS, "modelos": {}}
    for label, (name, size, blocks) in fams.items():
        vol, ops = activation_volume(lambda: build(name, 3, 10, size, blocks), RES)
        bytes_min = vol * BS * 2 * 2
        t_bound_ms = bytes_min / (bw * 1e9) * 1e3
        rec = {"volume_ativacao_elem_por_imagem": vol, "operacoes_maju": ops, "bytes_minimos_por_etapa": bytes_min, "tempo_limite_roofline_ms": t_bound_ms, "variantes": {}}
        for v in ("eager_cl", "graph_cl", "graph_nchw", "compile_cl"):
            r = time_variant(build(name, 3, 10, size, blocks), v, dev)
            if "ms_step" in r:
                r["fracao_roofline"] = t_bound_ms / r["ms_step"]
            rec["variantes"][v] = r
            print(f"  {label:14s} {v:11s} " + (f"{r['ms_step']:.2f} ms/etapa (faixa {r['min']:.2f}-{r['max']:.2f}); fracao roofline {r['fracao_roofline']:.2f}" if "ms_step" in r else f"NAO TESTAVEL: {r['erro']}"), flush=True)
        out["modelos"][label] = rec
    # razoes ECN / ResNet-tiny por variante (regra K1: razao >= 2,0 com limite inferior >= 1,5; limite inferior aqui = min(ECN) / max(ResNet-tiny) das repeticoes)
    ratios = {}
    for v in ("eager_cl", "graph_cl", "graph_nchw", "compile_cl"):
        e, r = out["modelos"]["ECN b5 32/7/8"]["variantes"][v], out["modelos"]["ResNet-tiny"]["variantes"][v]
        if "ms_step" in e and "ms_step" in r:
            ratios[v] = {"razao_mediana": e["ms_step"] / r["ms_step"], "limite_inferior": e["min"] / r["max"]}
    out["razao_ecn_sobre_resnettiny"] = ratios
    best_v = min((v for v in ratios), key=lambda v: out["modelos"]["ECN b5 32/7/8"]["variantes"][v]["ms_step"]) if ratios else None
    out["melhor_variante_ecn"] = best_v
    out["decisao_K1"] = ({"variante": best_v, **ratios[best_v], "mantem_penalidade": ratios[best_v]["razao_mediana"] >= 2.0 and ratios[best_v]["limite_inferior"] >= 1.5} if best_v else None)
    out["gpu_depois"] = gpu_state()
    out["fim"] = time.strftime("%Y-%m-%d %H:%M:%S")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("razoes ECN / ResNet-tiny:", json.dumps(ratios), "| decisao K1:", json.dumps(out["decisao_K1"]), "| GPU depois:", out["gpu_depois"], flush=True)


if __name__ == "__main__":
    main()
    sys.exit(0)
