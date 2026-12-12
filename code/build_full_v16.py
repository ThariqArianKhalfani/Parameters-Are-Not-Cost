# -*- coding: utf-8 -*-
"""Constroi o manuscrito completo v1.6 (README 30.192): parte SEMPRE do v1.5 guardado em docs/_cadangan_manuskrip/08_MANUSKRIP_JURNAL_EN_v1.5_antes_v1.6.md e insere
as secoes 4.27 a 4.34 (docs/_sec_revisi_en.md + docs/_sec_onnx_en.md; tabelas geradas por make_revision_tables.py dos JSON em results/public), atualiza resumo, destaques,
contribuicoes, tabela de afirmacoes (Tabela 51), limitacoes, conclusao e declaracoes. Nenhum resultado anterior muda. Cada substituicao exige exatamente uma ocorrencia.
Uso (em code/): python build_full_v16.py [--preview]   (--preview escreve em docs/_preview_full_v1.6.md e nao toca docs/08_MANUSKRIP_JURNAL_EN.md)"""
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

import make_revision_tables as MT

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
CUR = DOCS / "08_MANUSKRIP_JURNAL_EN.md"
BAK = DOCS / "_cadangan_manuskrip" / "08_MANUSKRIP_JURNAL_EN_v1.5_antes_v1.6.md"
PREVIEW = "--preview" in sys.argv

if not BAK.exists():
    assert "draft v1.5" in CUR.read_text(encoding="utf-8").split("\n")[4], "o manuscrito atual nao e o v1.5; nao crio o backup"
    shutil.copy2(CUR, BAK)
t = BAK.read_text(encoding="utf-8")
assert "draft v1.5" in t.split("\n")[4]


def rep(a, b, n=1):
    global t
    assert t.count(a) == n, (t.count(a), a[:90])
    t = t.replace(a, b)


# ------------------------------------------------------------------ cabecalho, resumo, destaques
rep("STATUS: Preprint, draft v1.5, 2026-12-09.", "STATUS: Preprint, draft v1.6, 2026-12-12.")
rep("In v1.5 the abstract, the highlights and the introduction were rewritten and the contributions moved to Section 5; no result changed.",
    "In v1.5 the abstract, the highlights and the introduction were rewritten and the contributions moved to Section 5; no result changed. In v1.6 Sections 4.27 to 4.34 report the major-revision experiments "
    "(confirmation on the datasets outside the design selection, equal tuning of all models, a test of the implementation of ECN, Tiny-ImageNet at 64×64 with a stem control, components of variance, "
    "PLS-Net trained for 200 epochs and latency on a CPU with int8 quantisation); the abstract, the highlights, the contributions, the summary of evidence, the limitations and the conclusion were updated; no earlier result changed.")
rep("Across twenty datasets (838 runs, twelve networks), PLS-Net v2028 has the highest mean accuracy, 80.81 % against 80.54 % for ECN, while training 13.9 times faster than ECN. It is more accurate than all seven non-ECN baselines (p < 0.05), and PLS-Net v2002 is the fastest model to train on 18 of the 20 datasets.",
    "Across twenty datasets (838 runs, twelve networks), PLS-Net v2028 has the highest mean accuracy with the shared recipe, 80.81 % against 80.54 % for ECN, while training 13.9 times faster than ECN. When every model is tuned in the same way, v2028 and ECN are level (80.53 % and 80.54 %) and v2028 stays more accurate than five of the seven non-ECN baselines. PLS-Net v2002 is the fastest model to train on 18 of the 20 datasets.")
rep("- v2028: highest mean accuracy on 20 datasets, trains 13.9× faster than ECN", "- v2028 matches ECN on 20 datasets after equal tuning (−0.02 points) at 1/14 of its training time")

# ------------------------------------------------------------------ novas secoes 4.27 a 4.34
sec = (DOCS / "_sec_revisi_en.md").read_text(encoding="utf-8").strip("\n")
onnx_path = DOCS / "_sec_onnx_en.md"
if onnx_path.exists():
    sec = sec.replace("{{SEC_ONNX}}", onnx_path.read_text(encoding="utf-8").strip("\n"))
else:
    assert PREVIEW, "docs/_sec_onnx_en.md ainda nao existe (R4b pendente); use --preview"
    sec = sec.replace("{{SEC_ONNX}}", "### 4.33. [R4b pendente]")
tabs = dict(MT.ALL)
for n in sorted(set(re.findall(r"\{\{TABLE:(\d+)\}\}", sec))):
    if n not in tabs:
        assert PREVIEW, f"tabela {n} sem gerador"
        tabs[n] = lambda n=n: f"Table {n}. [pendente]"
    sec = sec.replace("{{TABLE:%s}}" % n, tabs[n]())
assert "{{" not in sec, re.findall(r"\{\{[^}]*\}\}", sec)
rep("## 5. Contributions, discussion and limitations", sec + "\n\n## 5. Contributions, discussion and limitations")

# ------------------------------------------------------------------ Secao 5: contribuicoes
rep("PLS-Net v2028 has the highest mean accuracy (80.81 % against 80.54 % for ECN, not significantly different), ECN is the most accurate model on 11 datasets",
    "Under recipe R0 PLS-Net v2028 has the highest mean accuracy (80.81 % against 80.54 % for ECN, not significantly different; 80.53 % after equal tuning of all models, Section 4.28), ECN is the most accurate model on 11 datasets")
rep("only 1 of 7 predictions recorded in advance was met.\n",
    "only 1 of 7 predictions recorded in advance was met. A later equal tuning of all models on CIFAR-10 validation data (Section 4.28) changed no baseline by more than 0.73 points (mean −0.15 over the seven non-ECN baselines) and left v2028 level with ECN (−0.02 points).\n"
    "9. **A major-revision stage with pre-specified tests of the weak points.** Re-analysis on the eleven datasets that took no part in the design (Section 4.27: the lead of v2028 over ECN comes from these datasets and is not significant, while ECN is significantly more accurate on the nine design datasets), a test of whether the cost penalty of ECN comes from our implementation (Section 4.29: it does not; the ratio of step times is 12.3 to 16.1 and 15.5 at an idle GPU), Tiny-ImageNet at 64×64 with a stem control (Section 4.30: the speed advantage over dense networks disappears at an equal stem and an accuracy advantage of 2.7 to 3.9 points remains), components of variance (Section 4.31), PLS-Net trained for 200 epochs against ECN trained for 50 (Section 4.32: no significant accuracy lead, 0.27 to 0.28 of the training time on 20 of 20 datasets) and CPU latency with int8 quantisation (Section 4.33).\n", n=1)

# ------------------------------------------------------------------ Tabela 51
rep("| v2028 is more accurate than the seven non-ECN rivals | Significant across datasets against each (+0.64 to +3.61 points; five of seven after Holm); 82 ahead, 58 tied, none behind in 140 pairs (Sections 4.23 and 4.24) | Supported (post hoc test; small effects against ResNet-tiny and RepNet) |",
    "| v2028 is more accurate than the seven non-ECN rivals | Significant across datasets against each with the shared recipe (+0.64 to +3.61 points; five of seven after Holm over 72 tests); 82 ahead, 58 tied, none behind in 140 pairs (Sections 4.23 and 4.24). After equal tuning of all models, five of seven (not ResNet-tiny, +0.40, nor RepNet, +0.29; Section 4.28); on the confirmation set also not ResNet-tiny and RepNet (Section 4.27) | Supported for five of the seven rivals after equal tuning; not supported for ResNet-tiny and RepNet |")
rep("| v2028 is more accurate than ECN | +0.27 points over twenty datasets, p = 0.71; ahead on 1, tied on 13, behind on 2 of 16 datasets; below ECN trained with the final recipe (Sections 4.19, 4.20 and 4.23) | Not supported |",
    "| v2028 is more accurate than ECN | +0.27 points over twenty datasets, p = 0.71; ahead on 1, tied on 13, behind on 2 of 16 datasets; below ECN trained with the final recipe (Sections 4.19, 4.20 and 4.23); +0.73 on the confirmation set (p = 0.41) and −0.30 on the design set (p = 0.016; Section 4.27); −0.02 after equal tuning (Holm p = 0.59; Section 4.28); PLS-Net at 200 epochs against ECN at 50: +0.81 and +0.96 (Holm p = 0.65 and 0.28; Section 4.32) | Not supported |")
rep("| Automatic tuning improves PLS-Net v2028 beyond R0 | Optuna, 31 trials at 50 epochs; confirmation at 200 epochs on seeds 3 to 5: −0.16 points (95 % CI −0.60 to +0.29; Section 4.25) | Not supported |",
    "| Automatic tuning improves PLS-Net v2028 beyond R0 | Optuna, 31 trials at 50 epochs; confirmation at 200 epochs on seeds 3 to 5: −0.16 points (95 % CI −0.60 to +0.29; Section 4.25); tuned on CIFAR-10 and tested on twenty datasets: −0.29 points (Section 4.28) | Not supported |\n"
    "| Equal tuning raises the accuracy of the baselines | Mean change −0.15 points over the seven non-ECN baselines (−0.73 to +0.25); ECN, v2002 and v2006 kept R0 (Section 4.28) | Not supported (pre-specified T1 met) |\n"
    "| The cost penalty of ECN is an artifact of our implementation | Step-time ratio ECN / ResNet-tiny 12.3 to 16.1 on three implementations, 15.5 on an idle GPU; torch.compile not testable (Sections 4.29) | Not supported (rule K1 met; limited to the variants tested) |\n"
    "| PLS-Net is faster per step than dense networks of the same size | Ratio to ResNet-tiny 0.95 to 0.98 at 32×32 and 0.97 to 0.98 at 64×64 (equal within 10 %); its peak memory is 1.49 times that of ResNet-tiny (Section 4.29) | Not supported |\n"
    "| PLS-Net keeps its speed advantage at 64×64 | With a stride-2 stem on the dense network as well, 0.88 to 0.89 of the training time of the dense network (Section 4.30) | Not supported for the pilot claim of 4.7 times (stem effect) |\n"
    "| PLS-Net is more accurate than dense networks at 64×64 with the same stem | +3.93 and +2.72 points at about 0.9 times the time; three seeds, no test (Section 4.30) | Supported as descriptive |\n"
    "| The data split adds variance beyond the seed | Split SD 0 to 0.09 points against seed SD 0.15 to 0.32 (Section 4.31) | Not supported |\n"
    "| PLS-Net trained for 200 epochs is more accurate than ECN trained for 50 | +0.81 and +0.96 points; Holm p = 0.65 and 0.28 (Section 4.32) | Not supported |\n"
    "| PLS-Net trained for 200 epochs needs less training time than ECN at 50 epochs | 0.27 to 0.28 of its time (geometric mean), less on 20 of 20 datasets; v2528 has no more parameters than ECN on 20 of 20 (Section 4.32) | Supported (descriptive; times re-measured on an idle GPU for six datasets) |\n"
    "| The cost penalty of ECN also holds for inference on a CPU with another engine | ONNX Runtime, batch 1, fp32, one thread: ECN 2.33 ms against 0.418 ms for ResNet-tiny, ratio 5.57 (6.0 against v2028 and 8.7 against v2002; Section 4.33) | Supported (pre-specified P3; not blind) |\n"
    "| PLS-Net is not faster than ResNet-tiny at int8 inference | Ratios 1.11, 1.75 and 1.25 for v2002, v2006 and v2028 (one thread); in fp32 v2002 0.64, v2028 0.92, v2006 1.29 (Section 4.33) | Supported (pre-specified P1; not blind) |\n"
    "| Static int8 quantisation costs at most 1 point of accuracy | −0.14 to +0.44 points for eleven networks on CIFAR-10 (Section 4.33) | Supported (pre-specified P2) |\n"
    "| Static int8 quantisation makes inference faster | Ratio of int8 to fp32 time 0.96 to 2.41 at one thread, 1.2 to 3.0 at four threads on this CPU and runtime (Section 4.33) | Not supported on this hardware |")

# ------------------------------------------------------------------ limitacoes
rep("ECN is our reconstruction; baselines are not tuned beyond a shared recipe. (iii)",
    "ECN is our reconstruction (tested for an implementation artifact in Section 4.29); baselines are compared under a shared recipe and, in Section 4.28, after an equal tuning on CIFAR-10 validation data only (ECN with fewer trials). (iii)")
rep("*External validity:* images are 28×28 or 32×32 and there are twenty datasets; there is no ImageNet-scale or edge-device test.",
    "*External validity:* images are 28×28 or 32×32 and there are twenty datasets; there is one pilot at 64×64 (Section 4.30), CPU latency on a laptop only (Section 4.33), and no ImageNet-scale or edge-device test.")
rep("only the training seed (initialisation, data order, augmentation) is varied, not the data split or the hyperparameters, so intervals understate the total variance [54];",
    "only the training seed (initialisation, data order, augmentation) is varied in most experiments, and the data split only on CIFAR-10, where it added little (Section 4.31); the sampling error of the test sets is not included, so intervals understate the total variance [54];")
rep("Baselines are not tuned beyond the shared recipe (a sensitivity check was registered for any baseline more than two points behind).",
    "Baselines were first compared under the shared recipe (a sensitivity check was registered for any baseline more than two points behind) and were then tuned with an equal budget on CIFAR-10 validation data (Section 4.28); a per-dataset tuning was not done, ECN received 10 trials against 15, and the tuning of one dataset did not transfer to the others.")

# ------------------------------------------------------------------ conclusao e declaracoes
rep("These findings come from a pre-specified and fully reported protocol in which failed predictions are part of the record.",
    "These findings come from a pre-specified and fully reported protocol in which failed predictions are part of the record.\n\n"
    "A later stage tested the weak points of these findings (Sections 4.27 to 4.34). The cost penalty of ECN is not an artifact of our implementation (a ratio of step times of 12.3 to 16.1, and 15.5 on an idle GPU). "
    "When every model is tuned in the same way, no baseline gains more than 0.25 points, PLS-Net v2028 is level with ECN (−0.02 points; 80.53 % against 80.54 %) and stays more accurate than five of the seven non-ECN baselines, but not than ResNet-tiny or RepNet. "
    "On the eleven datasets that took no part in the design its mean lead over ECN is +0.73 points (not significant), and on the nine design datasets ECN is more accurate. "
    "Trained for 200 epochs, PLS-Net takes 0.27 to 0.28 of the training time of ECN at 50 epochs on 20 of 20 datasets but is not significantly more accurate, so what the study supports is a large saving in training cost at an accuracy that is level with ECN and not a higher accuracy.")
rep("including the scripts that build the twenty-dataset tables (Sections 3.1, 3.3 and 4.23) and those of Sections 4.24 and 4.25.",
    "including the scripts that build the twenty-dataset tables (Sections 3.1, 3.3 and 4.23), those of Sections 4.24 and 4.25 and those of Sections 4.27 to 4.34 (`make_revision_tables.py`, `build_full_v16.py`).")

out = DOCS / "_preview_full_v1.6.md" if PREVIEW else CUR
with open(out, "w", encoding="utf-8", newline="\n") as fh:   # LF como o v1.5 (write_text poria CRLF no Windows)
    fh.write(t)
print("escrito", out.name, len(t), "caracteres | secoes novas:", re.findall(r"^### (4\.(?:2[7-9]|3\d))\.", t, flags=re.M))
