# -*- coding: utf-8 -*-
"""Outras ESPECIES DE CUSTO de PLS-Net (README 30.42; D, descritivo): parametros, MAC, passo de treino (graph, batch 256), operacoes por passo, latencia batch-1 de GPU (fp32 NCHW eager e fp16 CL graph),
latencia de CPU (1 thread) e ENERGIA por run de 100 epocas (potencia da placa GPU; logs/power_5060.csv) para PLS-Net v1, v2, v4, v12, o ResNet denso alinhado e as referencias ResNet-tiny, RepNet e ECN.
Fontes: results/pls_gpu_latency_5060.json (measure_pls_gpu.py), results/mechanism_5060_pls.json e mechanism_5060_pls_ecn.json (measure_mechanism.py), results/public/analysis_energy.json (analyze_energy.py).
Imprime tabela, razoes e o placar das previsoes de 30.42; usado por fill_manuscript.py (Tabela 16) e make/deck. Seguro de rodar a qualquer momento."""
from __future__ import annotations

import json
import statistics as st

import analyze_q1 as q

RES = q.RES
LABELS = ("ResNet-tiny", "RepNet", "ECN b5 32/7/8", "PLS-Net v1", "PLS-Net v2 (no repetition)", "PLS-Net v4", "PLS-Net v12", "Aligned ResNet 16/32/80")
SHOW = {"ECN b5 32/7/8": "ECN (one seed for energy)", "PLS-Net v2 (no repetition)": "PLS-Net v2 (no repetition)", "Aligned ResNet 16/32/80": "Aligned ResNet (16, 32, 80)"}
ENERGY_TAGS = {"ResNet-tiny": ("XT", "resnettiny_c117450_E100"), "RepNet": ("XT", "repnet_c117450_E100"), "ECN b5 32/7/8": ("XT", "ecn_b5_32_78_c117450_E100"),
               "PLS-Net v1": ("XN2", "pls1_E100"), "PLS-Net v2 (no repetition)": ("XN5", "pls2_E100"), "PLS-Net v4": ("XN2", "pls4_E100"), "PLS-Net v12": ("XN4", "pls12_E100"),
               "Aligned ResNet 16/32/80": ("XN5", "alres1_E100")}


def _load(name):
    f = RES / name
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def compute():
    lat = _load("pls_gpu_latency_5060.json")
    mech = _load("mechanism_5060_pls.json")
    mecn = _load("mechanism_5060_pls_ecn.json")
    old = _load("mechanism_5060.json")          # sessao anterior (GPU vazia): ECN (A, B, C) e referencia
    en = _load("public/analysis_energy.json")
    out = {"familias": {}}
    for lab in LABELS:
        r = {}
        if lat and lab in lat["familias"]:
            L = lat["familias"][lab]
            b = L["bench"]
            r.update({"params": L["params_deploy"], "macs_M": L["macs"] / 1e6, "b1_fp32_eager_ms": b["fp32|NCHW|eager"].get("median_ms"), "b1_fp16_cl_graph_ms": b["fp16|CL|graph"].get("median_ms"),
                      "b1_best_ms": min(v["median_ms"] for k, v in b.items() if isinstance(v, dict) and "median_ms" in v and k.startswith(("fp32", "fp16", "bf16"))), "peak_mem_mib": b.get("peak_mem_mib_b1_fp32")})
        src = mech if (mech and lab in mech.get("A_resolution_scaling", {})) else (old if old and lab in old.get("A_resolution_scaling", {}) else None)
        if src:
            A = src["A_resolution_scaling"][lab]
            r["step_graph_b256_ms"] = A.get("bs256_res32_graph", {}).get("ms_step")
            r["step_eager_b256_ms"] = A.get("bs256_res32_eager", {}).get("ms_step")
            r["sessao_passo"] = "esta sessao" if src is mech else "sessao anterior"
            B = src.get("B_kernel_profile", {}).get(lab)
            if B and "ops" in B:
                r["ops_compute"] = B["ops"]["ops_compute"]
        csrc = None
        for s in (mech, mecn, old):
            if s and lab in s.get("C_cpu_latency", {}):
                csrc = s
                break
        if csrc:
            C = csrc["C_cpu_latency"][lab]
            r["cpu1_ms"], r["cpu4_ms"] = C["threads1"]["median_ms"], C["threads4"]["median_ms"]
        if en:
            stg, tag = ENERGY_TAGS[lab]
            runs = [p for p in en["per_run"] if p["stage"] == stg and p["tag"] == tag and p["dataset"] == "cifar10" and p["gpu"] == "5060"]
            if runs:
                ek = [p["energi_kJ"] for p in runs]
                r.update({"energia_kJ": st.mean(ek), "energia_sd": st.stdev(ek) if len(ek) > 1 else None, "energia_n": len(ek), "daya_W": st.mean([p["daya_rata2_W"] for p in runs]), "minutos": st.mean([p["detik"] for p in runs]) / 60})
        out["familias"][lab] = r
    return out


def fmt(x, d=2):
    return "–" if x is None else f"{x:.{d}f}"


def table16_rows(res):
    rows = []
    for lab in LABELS:
        r = res["familias"].get(lab, {})
        if not r:
            continue
        ener = "–" if "energia_kJ" not in r else (f"{r['energia_kJ']:.1f}" + (f" ± {r['energia_sd']:.1f}" if r.get("energia_sd") is not None else "") + ("" if r["energia_n"] >= 3 else f" (n = {r['energia_n']})"))
        rows.append([SHOW.get(lab, lab), f"{r['params']:,}" if "params" in r else "–", fmt(r.get("macs_M"), 1), fmt(r.get("step_graph_b256_ms"), 1), str(r.get("ops_compute", "–")),
                     f"{fmt(r.get('b1_fp32_eager_ms'))} / {fmt(r.get('b1_fp16_cl_graph_ms'))}", fmt(r.get("cpu1_ms")), ener])
    return rows


def main():
    res = compute()
    F = res["familias"]
    print("TABELA 16 (RTX 5060, CIFAR-10 32x32, forma de inferencia):")
    print("| Model | Parameters | MMAC | passo graph b256 (ms) | operacoes/passo | GPU b1 fp32 eager / fp16 CL graph (ms) | CPU 1 thread (ms) | energia 100 epocas (kJ) |")
    for r in table16_rows(res):
        print("| " + " | ".join(r) + " |")
    rt, ecn = F["ResNet-tiny"], F["ECN b5 32/7/8"]
    print("\nRAZOES (modelo / ResNet-tiny; ECN / modelo):")
    for lab in LABELS:
        r = F[lab]
        if lab == "ResNet-tiny" or not r:
            continue
        s = f"  {lab:28s}"
        for k, nm in (("b1_fp32_eager_ms", "b1 fp32 eager"), ("b1_fp16_cl_graph_ms", "b1 fp16 graph"), ("cpu1_ms", "CPU1"), ("step_graph_b256_ms", "passo graph"), ("ops_compute", "operacoes"), ("energia_kJ", "energia")):
            if r.get(k) and rt.get(k):
                s += f" | {nm} {r[k] / rt[k]:.2f}x"
        if lab != "ECN b5 32/7/8":
            for k, nm in (("b1_fp32_eager_ms", "ECN/b1"), ("cpu1_ms", "ECN/CPU1"), ("energia_kJ", "ECN/energia")):
                if r.get(k) and ecn.get(k):
                    s += f" | {nm} {ecn[k] / r[k]:.1f}x"
        print(s)
    print("\nPLACAR DAS PREVISOES (README 30.42):")
    v1, v12, v2 = F["PLS-Net v1"], F["PLS-Net v12"], F["PLS-Net v2 (no repetition)"]
    al = F["Aligned ResNet 16/32/80"]

    def chk(txt, val, ok):
        print(f"  {'OK ' if ok else 'FALHOU'} {txt}: {val}")
    try:
        r1, r12 = v1["b1_fp32_eager_ms"] / rt["b1_fp32_eager_ms"], v12["b1_fp32_eager_ms"] / rt["b1_fp32_eager_ms"]
        chk("(1) latencia GPU b1 fp32 eager v1 e v12 entre 1,2x e 2,0x de ResNet-tiny e menor que ECN", f"v1 {r1:.2f}x, v12 {r12:.2f}x; ECN {ecn['b1_fp32_eager_ms']:.2f} ms", 1.2 <= r1 <= 2.0 and 1.2 <= r12 <= 2.0 and v1["b1_fp32_eager_ms"] < ecn["b1_fp32_eager_ms"] and v12["b1_fp32_eager_ms"] < ecn["b1_fp32_eager_ms"])
    except Exception as e:  # noqa: BLE001
        print("  (1) dados incompletos", e)
    try:
        c1 = v1["cpu1_ms"] / rt["cpu1_ms"]
        chk("(2) CPU 1 thread v1 entre 0,8x e 1,6x de ResNet-tiny; v2 abaixo de v1", f"v1 {c1:.2f}x; v2 {v2['cpu1_ms']:.2f} ms vs v1 {v1['cpu1_ms']:.2f} ms", 0.8 <= c1 <= 1.6 and v2["cpu1_ms"] < v1["cpu1_ms"])
    except Exception as e:  # noqa: BLE001
        print("  (2) dados incompletos", e)
    try:
        s1, sa = v1["step_graph_b256_ms"] / rt["step_graph_b256_ms"], al["step_graph_b256_ms"] / rt["step_graph_b256_ms"]
        chk("(3) passo graph b256: v1/ResNet-tiny <= 0,75 e alres1/ResNet-tiny <= 0,75", f"v1 {s1:.2f}; alres1 {sa:.2f}", s1 <= 0.75 and sa <= 0.75)
    except Exception as e:  # noqa: BLE001
        print("  (3) dados incompletos", e)
    try:
        o = v1["ops_compute"] / rt["ops_compute"]
        chk("(4) operacoes de computacao por passo v1 >= 1,4x ResNet-tiny", f"{o:.2f}x ({v1['ops_compute']} vs {rt['ops_compute']})", o >= 1.4)
    except Exception as e:  # noqa: BLE001
        print("  (4) dados incompletos", e)
    try:
        tr = (v1["minutos"] / rt["minutos"])
        er = v1["energia_kJ"] / rt["energia_kJ"]
        chk("(5) razao de energia por run difere da razao de tempo em ate 10 %", f"energia {er:.2f}, tempo {tr:.2f}, diferenca {abs(er / tr - 1) * 100:.1f}%", abs(er / tr - 1) <= 0.10)
    except Exception as e:  # noqa: BLE001
        print("  (5) dados incompletos", e)
    try:
        s1 = v1["step_graph_b256_ms"] / rt["step_graph_b256_ms"]
        vol = 0.337 / 0.326
        chk("(6) razao de passo graph de v1 difere >= 1,3x da razao de volume de ativacao (1,03)", f"passo {s1:.2f} vs volume {vol:.2f}; razao {max(s1 / vol, vol / s1):.2f}x", max(s1 / vol, vol / s1) >= 1.3)
    except Exception as e:  # noqa: BLE001
        print("  (6) dados incompletos", e)
    out = RES / "public" / "analysis_axes.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\ntersimpan", out)


if __name__ == "__main__":
    main()
