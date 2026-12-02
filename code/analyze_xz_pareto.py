# -*- coding: utf-8 -*-
"""Dominansi multi-sumbu do XZ (README 30.95; regras gravadas ANTES da tabela de validacao do XZ1). GTX 1650 (fp32), CIFAR-10, classe de 117 mil parametros.
Sumbus: (a) acuracia de validacao 25 epocas (maior melhor), (b) tempo por epoca, (c) latencia GPU eager batch-1, (d) latencia CPU 1 thread, (e) memoria de pico de treino, (f) MACs de inferencia (menor melhor em b a f).
X domina R se nao e pior em nenhum sumbu e e melhor em pelo menos um; tolerancias: acuracia 0,20 ponto; custos 2 %. Variante estrita (tolerancia 0) tambem. Rivais (8): ResNet-tiny, RepNet, ResNet-8, MobileNetV3-small, MobileNetV2, ShuffleNetV2, GhostNet, ECN.
Entradas: results/pc1650/runs_XZ1.jsonl, runs_XZ8.jsonl, results/latency_xz_1650.json (copiados do PC por sync_xz_pc.sh). Saidas: results/public/analysis_xz_pareto.json e xz_pareto_1650.json (promovidas ao XZ9).
Uso: python analyze_xz_pareto.py"""
from __future__ import annotations

import glob
import json
import statistics as st

import sys

import common as C

GPU = sys.argv[1] if len(sys.argv) > 1 else "1650"          # 1650 (PC; runs em results/pc1650/) ou 5060 (laptop; runs em results/runs_XZ*_w0.jsonl)

TOL_ACC, TOL_COST = 0.20, 0.02
AXES = ("val", "ept", "lat_gpu", "lat_cpu", "mem", "macs")
RIVAIS = {"ResNet-tiny": "resnettiny_c117450_E25", "RepNet": "repnet_c117450_E25", "ResNet-8": "resnet8_c117450_E25", "MobileNetV3-small": "mbv3small_c117450_E25",
          "MobileNetV2": "mbv2_c117450_E25", "ShuffleNetV2": "shufflenetv2_c117450_E25", "GhostNet": "ghostnet_c117450_E25", "ECN": "ecn_b5_32_78_c117450_E25"}
LAT_TAG = {"ResNet-tiny": "resnettiny_c117450", "RepNet": "repnet_c117450", "ResNet-8": "resnet8_c117450", "MobileNetV3-small": "mbv3small_c117450", "MobileNetV2": "mbv2_c117450",
           "ShuffleNetV2": "shufflenetv2_c117450", "GhostNet": "ghostnet_c117450", "ECN": "ecn_b5_32_78"}


def rows(stage):
    out = []
    pat = (C.RESULTS / "pc1650" / f"runs_{stage}.jsonl") if GPU == "1650" else (C.RESULTS / f"runs_{stage}_w0.jsonl")
    for f in sorted(glob.glob(str(pat))):
        out += [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
    return out


def lat(d, tag):
    e = d["entradas"].get(f"cifar10|{tag}") if d else None
    if not e:
        return None, None
    return e["gpu"]["fp32|NCHW|eager"]["median_ms"], e["cpu"]["threads1"]["median_ms"]


def agg(rs, d, lat_tag, min_seeds=3):
    if len({r["seed"] for r in rs}) < min_seeds:
        return None
    lg, lc = lat(d, lat_tag)
    return {"val": st.mean(r["val_acc"] for r in rs), "ept": st.mean(r["epoch_time_median_s"] for r in rs), "lat_gpu": lg, "lat_cpu": lc, "mem": st.mean(r["peak_mem_train_mib"] for r in rs), "macs": rs[0]["macs"],
            "params": rs[0]["params_deploy"], "n": len(rs)}


def domina(x, r, tol_acc, tol_cost):
    """True se x domina r: nao pior em todos os sumbus e melhor em pelo menos um. Devolve (bool, lista de sumbus onde x e pior, lista onde e melhor)."""
    pior, melhor = [], []
    for a in AXES:
        if x[a] is None or r[a] is None:
            return None, [], []
        if a == "val":
            if x[a] < r[a] - tol_acc:
                pior.append(a)
            if x[a] >= r[a] + tol_acc and (tol_acc > 0 or x[a] > r[a]):
                melhor.append(a)
        else:
            if x[a] > r[a] * (1 + tol_cost):
                pior.append(a)
            if x[a] <= r[a] * (1 - tol_cost) and (tol_cost > 0 or x[a] < r[a]):
                melhor.append(a)
    return (not pior and bool(melhor)), pior, melhor


def main():
    lf = C.RESULTS / f"latency_xz_{GPU}.json"
    d = json.loads(lf.read_text(encoding="utf-8")) if lf.exists() else None
    r1, r8 = rows("XZ1"), rows("XZ8")
    cand = {}
    for v in (1,) + tuple(range(2001, 2037)):
        a = agg([r for r in r1 if int(r["size"]) == v], d, f"pls{v}")
        if a:
            cand[v] = a
    riv = {}
    for nome, tag in RIVAIS.items():
        a = agg([r for r in r8 if r["tag"] == tag], d, LAT_TAG[nome], min_seeds=(1 if nome == "ECN" else 3))
        if a:
            riv[nome] = a
    print(f"candidatos com 3 seeds: {len(cand)} de 37 | rivais com dados: {sorted(riv)} | latencia: {'sim' if d else 'NAO'}")
    if len(riv) < 8 or not d:
        print("(dados incompletos: faltam XZ8 e/ou latencia; apenas o resumo dos candidatos)")
    out = {"cand": {str(v): a for v, a in cand.items()}, "rivais": riv, "dominancia": {}}
    res = {}
    for v, x in cand.items():
        dom, domstr = [], []
        for nome, r in riv.items():
            ok, _, _ = domina(x, r, TOL_ACC, TOL_COST)
            oks, _, _ = domina(x, r, 0.0, 0.0)
            if ok:
                dom.append(nome)
            if oks:
                domstr.append(nome)
        res[v] = {"dominados": dom, "n": len(dom), "dominados_estrito": domstr, "n_estrito": len(domstr)}
    out["dominancia"] = {str(v): r for v, r in res.items()}
    # front de Pareto entre os candidatos (aturan igual)
    front = []
    for v, x in cand.items():
        if not any(domina(y, x, TOL_ACC, TOL_COST)[0] for u, y in cand.items() if u != v):
            front.append(v)
    out["front"] = sorted(front)
    if res and len(riv) == 8:
        base = res.get(1, {"n": 0})["n"]
        ordem = sorted(res.items(), key=lambda kv: (-kv[1]["n"], -cand[kv[0]]["val"]))
        print(f"\nv1 domina {base} de 8: {res.get(1, {}).get('dominados')}")
        print("melhores candidatos (numero de rivais dominados; tolerancia 2 % / 0,20 ponto):")
        for v, r in ordem[:10]:
            x = cand[v]
            print(f"  v{v}: domina {r['n']}/8 {r['dominados']} | estrito {r['n_estrito']}/8 | val {x['val']:.2f} | {x['ept']:.2f} s/ep | GPU {x['lat_gpu']:.2f} ms | CPU {x['lat_cpu']:.2f} ms | mem {x['mem']:.0f} MiB | MAC {x['macs'] / 1e6:.1f} M | {x['params']:,} par. | front: {'sim' if v in front else 'nao'}")
        # penghalang por pesaing: qual sumbu impede o melhor candidato
        melhor = ordem[0][0]
        print(f"\npenghalang do candidato com mais dominados (v{melhor}):")
        for nome, r in riv.items():
            ok, pior, mel = domina(cand[melhor], r, TOL_ACC, TOL_COST)
            print(f"  {nome:18s} {'DOMINA' if ok else 'nao domina'} | pior em: {pior or '-'} | melhor em: {mel or '-'}")
        elig = [v for v, _ in ordem if v in front and v != 1 and res[v]["n"] >= base]
        promov = elig[:3]
        out["promovidas_candidatas"] = promov
        print("\npromoveriam ao XZ9 (sem descontar selA/selB):", promov)
        (C.RESULTS / "public" / f"xz_pareto_{GPU}.json").write_text(json.dumps({"promovidas": promov, "front": sorted(front), "v1_domina": base}, indent=1), encoding="utf-8")
    (C.RESULTS / "public" / f"analysis_xz_pareto_{GPU}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"tersimpan results/public/analysis_xz_pareto_{GPU}.json")


if __name__ == "__main__":
    main()
