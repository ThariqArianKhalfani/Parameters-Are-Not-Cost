# -*- coding: utf-8 -*-
"""Tabelas das secoes 4.27 a 4.33 do manuscrito completo (major revision; README 30.173 a 30.192), geradas dos JSON em results/public (nada e redigitado).
Cada funcao devolve o bloco markdown de UMA tabela (legenda + linhas). Usado por build_full_v16.py. Uso isolado (em code/): python make_revision_tables.py  (imprime todas)."""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

PUB = Path(__file__).resolve().parent.parent / "results" / "public"


def J(name):
    return json.loads((PUB / name).read_text(encoding="utf-8"))


def f2(x, d=2):
    return f"{x:+.{d}f}" if x >= 0 else f"−{abs(x):.{d}f}"


def ci(c, d=2):
    lo = f"{c[0]:.{d}f}" if c[0] >= 0 else f"−{abs(c[0]):.{d}f}"
    hi = f"{c[1]:.{d}f}" if c[1] >= 0 else f"−{abs(c[1]):.{d}f}"
    return f"{lo} to {hi}"


def pp(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def md(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


RIV = ["ECN b5 32/7/8", "ResNet-tiny", "RepNet", "ResNet-8", "MobileNetV3-small", "MobileNetV2", "ShuffleNetV2", "GhostNet"]
RIV_SHOW = {"ECN b5 32/7/8": "ECN"}


def t52():
    c = J("analysis_confirm11.json")
    sets = [("D9 (desenho)", "Design set (9 datasets)"), ("C11 (confirmacao)", "Confirmation set (11 datasets)"), ("20 (todos)", "All twenty")]
    rows = []
    for r in RIV:
        row = [RIV_SHOW.get(r, r)]
        for key, _ in sets:
            e = c[key]["E1_v2028_menos_ECN"] if r.startswith("ECN") else c[key]["E2_v2028_contra"][r]
            hol = e.get("p_holm")
            row.append(f"{f2(e['media'])} ({ci(e['ic95'])}); {e['a_frente']}/{e['atras']}; " + (f"p = {pp(e['p'])}" if hol is None else f"Holm {pp(hol)}"))
        rows.append(row)
    hdr = ["v2028 minus"] + [s[1] for s in sets]
    cap = ("Table 52. Confirmation of the claims on the eleven datasets that took no part in design selection (recipe R0, 50 epochs; v2028 minus each rival, mean difference in points over the datasets of each set, "
           "bootstrap 95 % interval in parentheses, datasets ahead/behind; Holm-corrected Wilcoxon p over the eight accuracy tests of each set; for ECN the uncorrected Wilcoxon p, as in the pre-specified analysis).")
    return cap + "\n\n" + md(hdr, rows)


def t53():
    r = J("analysis_revision.json")
    names = [("resnettiny", "ResNet-tiny"), ("repnet", "RepNet"), ("resnet8", "ResNet-8"), ("mbv3small", "MobileNetV3-small"), ("mbv2", "MobileNetV2"), ("shufflenetv2", "ShuffleNetV2"),
             ("ghostnet", "GhostNet"), ("pls2002", "PLS-Net v2002"), ("pls2006", "PLS-Net v2006"), ("pls2028", "PLS-Net v2028"), ("ecn", "ECN b5 32/7/8")]
    rows = []
    for tag, nm in names:
        h = r["hp"][tag]
        g = r["ganho_ajuste"][nm]
        sel = "R0 (kept)" if h["is_r0"] else f"trial {h['trial']}"
        rows.append([RIV_SHOW.get(nm, nm), h["n_trials"], sel, f"{h['val3']:.2f}", "0.00 (not re-run)" if h["is_r0"] else f"{f2(g['media'])} ({ci(g['ic95'])})", "–" if h["is_r0"] else pp(g["p"])])
    hdr = ["Model", "Trials", "Selected", "Validation accuracy, 3 seeds (%)", "Change in mean test accuracy over twenty datasets (points)", "p (Wilcoxon, uncorrected)"]
    cap = ("Table 53. Equal tuning of all models (Optuna, CIFAR-10 validation accuracy, 50 epochs): selected configuration and change of the twenty-dataset test accuracy against recipe R0 "
           "(three seeds per dataset; bootstrap 95 % interval).")
    return cap + "\n\n" + md(hdr, rows)


def t54():
    r = J("analysis_revision.json")["v2028_contra"]
    rows = []
    for nm in RIV[1:] + RIV[:1]:
        a, d, cc = r["20"][nm], r["D9"][nm], r["C11"][nm]
        rows.append([RIV_SHOW.get(nm, nm), f"{f2(a['media'])} ({ci(a['ic95'])})", f"{a['a_frente']}/{a['atras']}", pp(a["p_holm"]), "yes" if a["holm_sig"] else "no",
                     f"{f2(d['media'])} ({pp(d['p_holm'])})", f"{f2(cc['media'])} ({pp(cc['p_holm'])})"])
    hdr = ["v2028 (tuned) minus", "Twenty datasets: mean difference (95 % CI)", "Ahead/behind", "Holm p", "Holm-significant", "Design set D9: difference (Holm p)", "Confirmation set C11: difference (Holm p)"]
    cap = ("Table 54. PLS-Net v2028 after equal tuning against every rival after its own tuning (ECN: recipe R0, which won its tuning; test accuracy, three seeds, 50 epochs; Holm correction over the eight accuracy tests of v2028 against its rivals, separately for the twenty-dataset, the D9 and the C11 column).")
    return cap + "\n\n" + md(hdr, rows)


def t55():
    e = J("bench_ecn_impl.json")
    mods = e["modelos"]
    order = [k for k in ("ECN b5 32/7/8", "ResNet-tiny", "PLS-Net v2028") if k in mods]
    rows = []
    for k in order:
        m = mods[k]
        v = m["variantes"]
        cell = lambda n: (f"{v[n]['ms_step']:.2f} ({v[n]['min']:.2f}–{v[n]['max']:.2f})" if "ms_step" in v[n] else "not testable (no Triton)")
        rows.append([RIV_SHOW.get(k, k), f"{m['volume_ativacao_elem_por_imagem'] / 1e6:.2f}", cell("eager_cl"), cell("graph_cl"), cell("graph_nchw"), cell("compile_cl"), f"{m['tempo_limite_roofline_ms']:.2f}"])
    ecn, rt = mods["ECN b5 32/7/8"]["variantes"], mods["ResNet-tiny"]["variantes"]
    ratio = ["Ratio ECN / ResNet-tiny", f"{mods['ECN b5 32/7/8']['volume_ativacao_elem_por_imagem'] / mods['ResNet-tiny']['volume_ativacao_elem_por_imagem']:.1f}"]
    for n in ("eager_cl", "graph_cl", "graph_nchw"):
        ratio.append(f"{ecn[n]['ms_step'] / rt[n]['ms_step']:.1f}")
    ratio += ["–", f"{mods['ECN b5 32/7/8']['tempo_limite_roofline_ms'] / mods['ResNet-tiny']['tempo_limite_roofline_ms']:.1f}"]
    rows.append(ratio)
    hdr = ["Model", "Activation volume (M elements per image)", "Eager, channels-last (ms per step)", "CUDA graph, channels-last (ms)", "CUDA graph, NCHW (ms)", "torch.compile", "Roofline floor (ms)"]
    cap = ("Table 55. Is the cost penalty of our ECN an implementation artifact? Time of one training step (batch 256, 32×32, bf16, RTX 5060, idle GPU; median of 5 repetitions of 200 steps, range in parentheses) "
           "for three implementation variants, and the lower bound of the memory traffic (each activation written once and read once at 264 GB/s).")
    return cap + "\n\n" + md(hdr, rows)


def t56():
    b = J("bench_idle.json")
    A = b["A"]["res"]
    order = ["ECN b5 32/7/8", "PLS-Net v2528", "PLS-Net v2028", "ResNet-tiny", "RepNet"]
    rows = []
    for k in order:
        r32, r64 = A["32"][k], A["64"][k]
        e32, e64 = A["32"]["ECN b5 32/7/8"], A["64"]["ECN b5 32/7/8"]
        rows.append([RIV_SHOW.get(k, k), f"{b['A']['params'][k]:,}", f"{r32['ms_median']:.2f} ({r32['ms_min']:.2f}–{r32['ms_max']:.2f})", f"{r32['mem_puncak_mib']:.0f}", f"{e32['ms_median'] / r32['ms_median']:.1f}",
                     f"{r64['ms_median']:.2f} ({r64['ms_min']:.2f}–{r64['ms_max']:.2f})", f"{r64['mem_puncak_mib']:.0f}", f"{e64['ms_median'] / r64['ms_median']:.1f}"])
    hdr = ["Model", "Parameters", "32×32: ms per step (range)", "Peak MiB", "ECN ÷ model", "64×64: ms per step (range)", "Peak MiB", "ECN ÷ model"]
    cap = ("Table 56. Time of one training step and peak memory of the synthetic step on an idle RTX 5060 (batch 256, bf16, channels-last, CUDA graph; median and range of 10 repetitions of 200 steps; random inputs, no augmentation). "
           "The ECN step at 64×64 ran at about 2.2 s in the first pass and at about 4.6 s in the second, with 7,497 MiB (7.3 GiB) of the 8 GiB allocated; its median is not a stable measure.")
    return cap + "\n\n" + md(hdr, rows)


def t57():
    b = J("bench_idle.json")["B"]
    rows = []
    for ds in ("retinamnist", "dermamnist", "bloodmnist", "eurosat", "gtsrb", "pets"):
        r = [ds]
        for tag in ("pls2528", "pls2028"):
            x = b[f"{tag}|{ds}"]
            r += [f"{x['detik_asli']:.0f}", f"{x['detik_ulang']:.0f}", f"{x['rasio_ke_ECN50_asli']:.2f}", f"{x['rasio_ke_ECN50_ulang']:.2f}"]
        rows.append(r)
    hdr = ["Dataset", "v2528: first (s)", "re-timed (s)", "ratio to ECN-50, first", "re-timed", "v2028: first (s)", "re-timed (s)", "ratio to ECN-50, first", "re-timed"]
    cap = ("Table 57. Training time of PLS-Net at 200 epochs on the six datasets whose first runs shared the GPU with another job, and the same runs repeated on an idle GPU (seed 0; ratio to the mean training time of ECN at 50 epochs).")
    return cap + "\n\n" + md(hdr, rows)


def t58():
    r = J("analysis_rv4.json")
    nm = {"pls2028A": "PLS-Net v2028, arm A (stem stride 1)", "pls2002A": "PLS-Net v2002, arm A", "pls2028B": "PLS-Net v2028, arm B (stem stride 2)", "pls2002B": "PLS-Net v2002, arm B",
          "resnettiny": "ResNet-tiny (stem stride 1)", "resnet8": "ResNet-8 (stem stride 1)", "resnettiny_s2c": "ResNet-tiny, stem stride 2", "resnet8_s2c": "ResNet-8, stem stride 2"}
    rows = [[nm[k], f"{v['params']:,}", f"{v['acc_media']:.2f} ± {v['acc_sd']:.2f}", f"{v['tempo_media_s']:.0f}", f"{v['mem_mib']:.0f}"] for k, v in r["bracos"].items()]
    P = r["pares"]
    short = {"pls2028A": "v2028-A", "pls2002A": "v2002-A", "pls2028B": "v2028-B", "pls2002B": "v2002-B", "resnettiny": "ResNet-tiny", "resnet8": "ResNet-8",
             "resnettiny_s2c": "ResNet-tiny with stride-2 stem", "resnet8_s2c": "ResNet-8 with stride-2 stem"}
    pares = [[" − ".join(short[x] for x in k.split(" - ")), f"{f2(v['media'])} ({', '.join(f2(x, 2) for x in v['por_seed'])})", f"{v['razao_tempo']:.2f}"] for k, v in P.items()]
    cap1 = "Table 58. Tiny-ImageNet at 64×64 (200 classes, recipe R0, 50 epochs, three seeds; budget 133,272 parameters): test accuracy, training time and peak memory per arm."
    cap2 = "Table 59. Paired differences at 64×64 (points; per seed in parentheses; ratio of mean training times). With three seeds no significance test is made."
    return (cap1 + "\n\n" + md(["Arm", "Parameters (training form)", "Test accuracy (%, mean ± SD)", "Training time (s)", "Peak memory (MiB)"], rows) + "\n\n" + cap2 + "\n\n"
            + md(["Pair", "Difference (per seed)", "Time ratio"], pares))


def t60():
    v = J("analysis_variance.json")
    rows = []
    for k, c in v["componentes"].items():
        rows.append([RIV_SHOW.get(k, k), f"{c['media']:.2f}", f"{c['sd_seed']:.3f}", f"{c['var_divisao'] ** 0.5:.3f}", f"{c['sd_total']:.3f}", f"{c['razao_sd_total_sobre_seed']:.2f}", f"{v['razao_tempo_sobre_resnettiny'][k]:.2f}"])
    cont = []
    for k, c in v["contrastes_v2028"].items():
        cont.append([RIV_SHOW.get(k, k), f2(c["media"]), ci(c["ic95_divisao_e_seed"]), ci(c["ic95_so_seed_divisao0"])])
    cap1 = ("Table 60. Components of variance of the CIFAR-10 test accuracy (five train/validation splits × three training seeds per model, recipe R0, 50 epochs; 75 runs): mean, standard deviation between seeds, between splits and total, "
            "and geometric-mean training time relative to ResNet-tiny. A split SD of 0.000 means that the component was not detected, not that it is zero.")
    cap2 = "Table 61. PLS-Net v2028 minus each rival on CIFAR-10: mean difference (points) with the 95 % interval over splits and seeds (15 runs) and with the interval over seeds only (split 0, 3 runs)."
    return (cap1 + "\n\n" + md(["Model", "Mean (%)", "SD seed", "SD split", "SD total", "SD total ÷ SD seed", "Time vs ResNet-tiny"], rows) + "\n\n" + cap2 + "\n\n"
            + md(["v2028 minus", "Difference", "95 % CI, splits and seeds", "95 % CI, seeds only"], cont))


def t62():
    d = J("analysis_pe200.json")["hasil"]
    nm = {"pls2528": "PLS-Net v2528 (107,262 parameters)", "pls2028": "PLS-Net v2028 (114,098)", "resnettiny": "ResNet-tiny, 200 epochs", "repnet": "RepNet, 200 epochs"}
    rows = []
    for k in ("pls2528", "pls2028", "resnettiny", "repnet"):
        m = d[k]
        a, dd, cc = m["lawan"]["ECN R0 50"]["20"], m["lawan"]["ECN R0 50"]["D9"], m["lawan"]["ECN R0 50"]["C11"]
        holm = f"{a['p_holm']:.3f}" if "p_holm" in a else f"{a['p']:.3f}*"
        rows.append([nm[k], f"{m['rata_acc']:.2f}", f"{f2(a['rata_selisih'])} ({ci(a['ic95'])})", f"{a['di_depan']}/{a['di_belakang']}", holm, f2(dd["rata_selisih"]), f2(cc["rata_selisih"]),
                     f"{m['rasio_waktu_geo']:.2f} ({m['rasio_waktu_maks']:.2f})", f"{m['lebih_cepat_dari_ECN50']}/20", f"{m['param_tidak_lebih_banyak']}/20"])
    hdr = ["Model (200 epochs)", "Mean accuracy (%)", "Minus ECN-50 (95 % CI)", "Ahead/behind", "Holm p", "D9", "C11", "Time ratio to ECN-50: geometric mean (max)", "Faster than ECN-50", "Parameters ≤ ECN"]
    cap = ("Table 62. PLS-Net trained for 200 epochs against ECN trained for 50 epochs (recipe R0, twenty datasets, three seeds; ECN mean accuracy 80.54 %). Differences in points; Holm p over the two comparisons of PLS-Net with ECN; * uncorrected p (control networks, not part of the pre-specified family). "
           "Times of the six datasets whose first runs shared the GPU are those re-measured on an idle GPU (Table 57, seed 0 only).")
    return cap + "\n\n" + md(hdr, rows)


ONNX_NAMES = [("resnettiny", "ResNet-tiny"), ("repnet", "RepNet"), ("resnet8", "ResNet-8"), ("mbv3small", "MobileNetV3-small"), ("mbv2", "MobileNetV2"), ("shufflenetv2", "ShuffleNetV2"),
              ("ghostnet", "GhostNet"), ("pls2002", "PLS-Net v2002"), ("pls2006", "PLS-Net v2006"), ("pls2028", "PLS-Net v2028"), ("ecn", "ECN")]


def t63():
    """Latencia de inferencia em CPU (ONNX Runtime, batch 1, 32x32): fp32 e int8, 1 e 4 threads, mediana; razao ao ResNet-tiny. Dados: results/public/bench_ort.json."""
    d = J("bench_ort.json")
    m = d["modelos"]
    ref = m["resnettiny"]
    rows = []
    for tag, nm in ONNX_NAMES:
        r = m[tag]
        g = lambda prec, t: r[prec][f"{t}t"]["mediana_ms"]      # noqa: E731
        rows.append([nm, f"{g('fp32', 1):.3f}", f"{g('int8', 1):.3f}", f"{g('fp32', 1) / ref['fp32']['1t']['mediana_ms']:.2f}", f"{g('int8', 1) / ref['int8']['1t']['mediana_ms']:.2f}",
                     f"{g('fp32', 4):.3f}", f"{g('int8', 4):.3f}", f"{g('int8', 4) / ref['int8']['4t']['mediana_ms']:.2f}", f"{r['tamanho_int8_kb']:.0f}"])
    hdr = ["Model", "fp32, 1 thread (ms)", "int8, 1 thread (ms)", "fp32 ratio to ResNet-tiny", "int8 ratio to ResNet-tiny", "fp32, 4 threads (ms)", "int8, 4 threads (ms)", "int8 4-thread ratio", "int8 file (kB)"]
    cap = (f"Table 63. CPU inference latency at batch size 1 (ONNX Runtime {d['versoes']['onnxruntime']}, {d['cpu']}, 32×32 input, median of {d['repeticoes']} runs; fp32 and static int8 quantisation; 1 and 4 threads). "
           "Ratios are to ResNet-tiny; below 0.9 is faster, 0.9 to 1.1 is equal and above 1.1 is slower (the reading fixed in advance).")
    return cap + "\n\n" + md(hdr, rows)


def t64():
    """Acuracia do modelo treinado (CIFAR-10, 50 epocas, seed 0, R0) exportado para ONNX: fp32 e int8, 10.000 imagens de teste, batch 1. Dados: results/public/acc_int8_r4b.json."""
    d = J("acc_int8_r4b.json")
    rows = []
    for tag, nm in ONNX_NAMES:
        r = d["modelos"][tag]
        rows.append([nm, f"{r['acc_treino_registrada']:.2f}", f"{r['acc_onnx_fp32']:.2f}", f"{r['acc_onnx_int8']:.2f}", f2(-r["perda_int8"] + 0.0)])
    hdr = ["Model", "Test accuracy recorded at training (%)", "ONNX fp32 (%)", "ONNX int8 (%)", "Change from fp32 to int8 (points)"]
    cap = (f"Table 64. Accuracy after export to ONNX and static int8 quantisation (CIFAR-10, one trained network per model, 50 epochs, seed 0, recipe R0; {d['n_teste']:,} test images, {d['n_calibracao']} calibration images from the training split).")
    return cap + "\n\n" + md(hdr, rows)


def score_rows():
    """Linhas (etapa, conteudo, cumpridas, total) da pontuacao da major revision; a linha R4b so existe se results/public/r4b_scoring.json existir."""
    rows = [("R1", "implementation test, rule K1 and prediction D1 (Section 4.29)", 1, 1),
            ("R2", "confirmation on the eleven datasets outside the design, E1 to E3 (Section 4.27)", 2, 3),
            ("R3", "equal tuning of all models, T1 to T4 (Section 4.28)", 4, 4),
            ("R4a", "Tiny-ImageNet at 64×64 with a stem control, P1 to P6 (Section 4.30)", 4, 6),
            ("R5", "components of variance, V1 to V4 (Section 4.31)", 1, 4),
            ("PE200", "PLS-Net trained for 200 epochs, H1 to H4 (Section 4.32)", 3, 4),
            ("Idle bench", "step time and memory on an idle GPU (A1 to A6), re-timing of 12 runs (B1, three predictions) (Section 4.29)", 8, 9)]
    f = PUB / "r4b_scoring.json"
    if f.exists():
        r = json.loads(f.read_text(encoding="utf-8"))
        rows.append(("R4b", "CPU latency and int8 accuracy, P1 to P3 (Section 4.33)", r["met"], r["total"]))
    return rows


def score_total():
    rows = score_rows()
    return sum(r[2] for r in rows), sum(r[3] for r in rows)


def t65():
    """Tabela 65: ver score_rows()."""
    rows = score_rows()
    met = sum(r[2] for r in rows)
    tot = sum(r[3] for r in rows)
    body = [[a, b, f"{c} of {d}"] for a, b, c, d in rows] + [["Total", "", f"{met} of {tot}"]]
    cap = "Table 65. Predictions recorded before the data in the major-revision stage (count of predictions met; the full wording and the scoring of each are in the project log)."
    return cap + "\n\n" + md(["Stage", "Content", "Predictions met"], body)


ALL = {"52": t52, "53": t53, "54": t54, "55": t55, "56": t56, "57": t57, "58": t58, "60": t60, "62": t62, "63": t63, "64": t64, "65": t65}

if __name__ == "__main__":
    for k, f in ALL.items():
        print(f())
        print()
