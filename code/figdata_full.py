# -*- coding: utf-8 -*-
"""Camada de dados COMPLETA para a figura 1 (README 30.131): todos os pontos CIFAR-10, 200 epocas, resep R0 (e a receita final como pontos vazados) de TODAS as familias, por maquina (laptop RTX 5060 e PC GTX 1650; nunca misturadas),
com latencia GPU eager fp32 batch 1 e CPU 1 thread quando medidas. Latencias vem de varios arquivos (preferencia: sessao unica completa latency_full_<gpu>.json > xz/xm/xl > inference_g/small); chave = (modelo, parametros de inferencia).
Estado da maquina: execucoes dos estagios antigos (Q1, K, S, P, T, G, Q2s, QS) rodaram cerca de 2,8x mais lentas que as atuais para o MESMO modelo (ex.: ResNet-tiny 5 mil: 4,4 contra 1,6 min); por isso tempo e memoria desses pontos sao marcados 'antigo' e nao sao comparaveis com os atuais."""
from __future__ import annotations

import glob
import json
import re
import statistics as st

import analyze_q1 as q
import common as C

PUB = C.RESULTS / "public"
OLD = re.compile(r"^(Q1|K\d|S\d|P\d|T\d?$|G\d|Q2s|QS|Q2|QB)")      # estagios de estado de maquina antigo
FAM = {"pls": "PLS-Net", "ecn": "ECN", "thriftyres": "ThriftyRes", "thrifty": "ThriftyNets", "resnettiny": "ResNet-tiny", "repnet": "RepNet", "cifarresnet": "ResNet-8/20/32/44/56", "mbv2": "MobileNetV2",
       "mbv3small": "MobileNetV3-small", "shufflenetv2": "ShuffleNetV2", "ghostnet": "GhostNet", "alres": "ResNet alinhado"}


def receita(r):
    if r.get("kd"):
        return "receita"
    if r.get("aug") not in ("cropflip", "crop") or r.get("trainval") or r.get("ema"):
        return None
    return "R0"


def rows_for(machine):
    if machine == "5060":
        return [r for r in q.load() if "5060" in r.get("gpu", "") and r["dataset"] == "cifar10"]
    rows = [r for r in q.load() if "1650" in r.get("gpu", "") and not r["stage"].startswith(("XZ", "XA")) and r["dataset"] == "cifar10"]
    for f in sorted(glob.glob(str(C.RESULTS / "pc1650" / "runs_X[ZA]*.jsonl"))):
        rows += [json.loads(line) for line in open(f, encoding="utf-8") if line.strip() and json.loads(line)["dataset"] == "cifar10"]
    return rows


def latency_lookup(machine):
    """(modelo, params_deploy) -> {'gpu': ms eager fp32 NCHW, 'cpu': ms 1 thread ou None, 'gpu_graph': ms ou None, 'fonte': str}; prioridade decrescente pela ordem de leitura (o primeiro a preencher vence)."""
    lk = {}

    def put(model, par, gpu, cpu, graph, fonte):
        k = (model, par)
        if k not in lk and gpu is not None:
            lk[k] = {"gpu": gpu, "cpu": cpu, "gpu_graph": graph, "fonte": fonte}

    def from_entradas(f, fonte):
        if not f.exists():
            return
        for key, e in json.loads(f.read_text(encoding="utf-8"))["entradas"].items():
            if not key.startswith("cifar10|"):
                continue
            g = e["gpu"].get("fp32|NCHW|eager", {}).get("median_ms")
            gg = e["gpu"].get("fp32|NCHW|graph", {}).get("median_ms")
            c = e.get("cpu", {}).get("threads1", {}).get("median_ms")
            put(e["model"], e.get("params_deploy", e.get("params")), g, c, gg, fonte)

    def from_inference(f, fonte):
        if not f.exists():
            return
        d = json.loads(f.read_text(encoding="utf-8"))
        for tag, m in d["meta"].items():
            if m.get("dataset") != "cifar10":
                continue
            vals = [rd[tag]["fp32|NCHW|eager"]["median_ms"] for rd in d["putaran"] if tag in rd and "fp32|NCHW|eager" in rd[tag]]
            gv = [rd[tag]["fp32|NCHW|graph"]["median_ms"] for rd in d["putaran"] if tag in rd and "fp32|NCHW|graph" in rd[tag]]
            if vals:
                put(m["model"], m["params_deploy"], st.median(vals), None, st.median(gv) if gv else None, fonte)

    if machine == "5060":
        from_entradas(C.RESULTS / "latency_full_5060.json", "sessao completa")
        for n in ("latency_xz_5060.json", "latency_xm_5060.json", "latency_xl_5060.json"):
            from_entradas(C.RESULTS / n, n)
        from_inference(PUB / "inference_g_5060.json", "inference_g")
        from_inference(PUB / "inference_small.json", "inference_small")
    else:
        from_entradas(C.RESULTS / "latency_full_1650.json", "sessao completa")
        for n in ("latency_xz_1650.json", "latency_all_1650.json"):
            from_entradas(C.RESULTS / n, n)
        from_inference(PUB / "inference_g_1650.json", "inference_g")
        from_inference(PUB / "inference_small_1650.json", "inference_small")
    return lk


def points(machine="5060"):
    rows = [r for r in rows_for(machine) if r["epochs"] == 200 and receita(r)]
    lk = latency_lookup(machine)
    groups = {}
    for r in rows:
        groups.setdefault((r["model"], r["params_deploy"], receita(r)), []).append(r)
    pts = []
    for (model, par, rec), rs in groups.items():
        if model not in FAM:
            continue
        # um run por seed (preferindo estagios de estado ATUAL) para a acuracia
        by = {}
        for r in sorted(rs, key=lambda r: (1 if OLD.match(r["stage"]) else 0, r["stage"])):
            by.setdefault(r["seed"], r)
        acc = [r["test_acc"] for r in by.values()]
        novos = [r for r in rs if not OLD.match(r["stage"])]
        base = novos or rs
        L = lk.get((model, par), {})
        pts.append({"fam": model, "par": par, "rec": rec, "variant": (rs[0].get("model_size") if rs[0].get("model_size") is not None else rs[0]["size"]), "blocks": (rs[0].get("model_blocks") if rs[0].get("model_blocks") is not None else rs[0].get("blocks")), "n": len(acc), "acc": st.mean(acc), "sd": st.stdev(acc) if len(acc) > 1 else 0.0,
                    "min": st.mean(r["train_time_s"] for r in base) / 60, "mem": st.mean(r["peak_mem_train_mib"] for r in base), "antigo": not novos, "macs": rs[0]["macs"] / 1e6,
                    "gpu": L.get("gpu"), "cpu": L.get("cpu"), "gpu_graph": L.get("gpu_graph"), "lat_fonte": L.get("fonte"), "stages": sorted({r["stage"] for r in base})})
    # pontos so de latencia (modelos medidos, sem acuracia nesta maquina), apenas para os paineis de latencia
    have = {(p["fam"], p["par"]) for p in pts}
    extra = []
    for (model, par), L in lk.items():
        if model in FAM and (model, par) not in have and L["gpu"] is not None:
            extra.append({"fam": model, "par": par, "gpu": L["gpu"], "cpu": L["cpu"], "gpu_graph": L["gpu_graph"], "lat_fonte": L["fonte"]})
    return sorted(pts, key=lambda p: (p["fam"], p["par"])), extra


if __name__ == "__main__":
    import sys
    m = sys.argv[1] if len(sys.argv) > 1 else "5060"
    P, E = points(m)
    print(m, "pontos com acuracia:", len(P), "| so latencia:", len(E))
    fam = {}
    for p in P:
        f = fam.setdefault(p["fam"], {"R0": 0, "receita": 0, "gpu": 0, "cpu": 0, "antigo": 0})
        f[p["rec"]] += 1
        f["gpu"] += p["gpu"] is not None
        f["cpu"] += p["cpu"] is not None
        f["antigo"] += p["antigo"]
    for k, v in sorted(fam.items()):
        print(f"  {k:12s} {v}")
    print("  so latencia:", sorted({e['fam'] for e in E}), len(E))
