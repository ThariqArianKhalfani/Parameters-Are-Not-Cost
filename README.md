# Parameters Are Not Cost

**Where to share weights in tiny convolutional networks, evaluated on twenty datasets.**

Author: Thariq Arian Khalfani, Master's Program in Informatics Engineering, Institut Teknologi Sepuluh Nopember (ITS), Surabaya, Indonesia.
Status: preprint, **not peer reviewed**. Manuscript **v3.0** (condensed: main text plus Appendices A–F) and **v1.6** (full), both in [`manuscripts/`](manuscripts/).

This repository contains the manuscripts, the code, every training run, the analysis outputs and the figures of one study. It is organised so that a reader can follow the argument from the question to the evidence without running anything, and can re-run the statistics if they want to check them.

**Contents:** [Summary](#summary-in-plain-language) · [Ringkasan](#ringkasan-singkat-bahasa-indonesia) · [Key results](#key-results) · [Figures](#the-main-figures) · [What did not hold](#what-did-not-hold) · [How to read this repository](#how-to-read-this-repository) · [Layout](#repository-layout) · [Check the numbers](#check-the-numbers) · [Limits](#limits-of-the-study-and-of-this-repository) · [Citation and licence](#citation-and-licence)

---

## Summary in plain language

Small image-recognition networks are usually compared by how many **parameters** (learned numbers) they have. Fewer parameters is read as "more efficient". This study asks whether that is true for the thing a practitioner actually pays for: **time to train** and **time to run**.

It is not. A network design that reuses the same weights many times (*weight sharing*, as in ThriftyNets and ECN) has fewer parameters, but it still has to compute and store the result of every reuse. In our measurements such a network needed **3.4 to 9.7 times more training time** than ordinary networks of the same accuracy, even though it had 2.1 times fewer parameters.

The reason is memory traffic. Training time follows the **activation volume** (how many numbers a network writes to memory for one image) much better than it follows the amount of arithmetic (R² 0.89 and 0.97 against 0.34 and 0.45).

That suggests a design rule: if you reuse weights, do it where each reuse writes few numbers, which is at the lowest image resolution. We built **PLS-Net** (*Pyramid, Late-Share*) on this rule: it repeats one block three times, only at the lowest resolution. On twenty datasets, its best variant (v2028) has a mean accuracy level with that of ECN (80.81 % against 80.54 % with one shared recipe, and 80.53 % when every model is tuned in the same way; the differences are not significant) while training **13.9 times faster**.

PLS-Net is **not** a universal winner, and the manuscript says so. ECN is still the most accurate network on more datasets (11 of 20 against 5), PLS-Net is not faster than ordinary networks at inference, and several rules we fixed in advance were not met. Section [What did not hold](#what-did-not-hold) lists them. In a major-revision stage (manuscript v3.0) we also tested whether ECN's cost penalty is an artifact of our implementation (it is not), and whether the accuracy result survives a separate confirmation set, equal tuning of all models, longer training, 64×64 images and CPU inference. The answer for accuracy is that PLS-Net is level with ECN, not above it.

## Ringkasan singkat (Bahasa Indonesia)

Jaringan saraf kecil untuk klasifikasi gambar biasanya dibandingkan dari jumlah **parameter**-nya; parameter yang lebih sedikit dianggap lebih efisien. Penelitian ini menguji apakah anggapan itu benar untuk biaya yang sebenarnya dirasakan pengguna, yaitu **waktu latih** dan **waktu jalan**.

Hasilnya: tidak. Desain yang memakai ulang bobot yang sama berkali-kali (*weight sharing*, misalnya ECN) memang berparameter lebih sedikit (2,1 kali lebih sedikit), tetapi butuh **3,4 sampai 9,7 kali lebih banyak waktu latih** daripada jaringan biasa dengan akurasi yang sama. Penyebabnya adalah memori: waktu latih mengikuti **volume aktivasi** (jumlah angka yang ditulis ke memori per gambar), dengan R² 0,89 dan 0,97, bukan jumlah operasi hitung (R² 0,34 dan 0,45).

Dari situ kami merancang **PLS-Net** (*Pyramid, Late-Share*): blok yang dipakai ulang hanya di resolusi terendah, tempat setiap pemakaian ulang menulis sedikit aktivasi. Pada 20 dataset, varian terbaiknya (v2028) punya akurasi rata-rata setara ECN (80,81 % melawan 80,54 % dengan satu resep bersama, dan 80,53 % melawan 80,54 % setelah semua model disetel dengan cara yang sama; selisihnya tidak nyata), tetapi waktu latihnya **13,9 kali lebih cepat**.

PLS-Net **bukan** pemenang mutlak: ECN tetap paling akurat di lebih banyak dataset (11 dari 20, PLS-Net v2028 di 5), PLS-Net tidak lebih cepat saat inferensi, dan beberapa aturan yang kami tetapkan sebelum melihat data tidak terpenuhi. Pada tahap major revision (naskah v3.0) kami juga menguji apakah penalti biaya ECN hanya artefak implementasi kami (bukan), dan apakah hasil akurasi bertahan pada dataset konfirmasi terpisah, penyetelan yang sama untuk semua model, latihan lebih panjang, gambar 64×64 dan inferensi CPU; untuk akurasi, PLS-Net setara ECN, tidak lebih tinggi. Semua keterbatasan itu ditulis di naskah. Penjelasan lengkap dan daftar istilah ada di [`docs/STUDY_GUIDE.md`](docs/STUDY_GUIDE.md).

---

## Key results

All numbers are from the manuscripts. "Pre-specified" means the rule was written in a dated log before the data it concerns. "Exploratory" and "post hoc" mean the analysis was decided after seeing data.

| # | Question | Result | Evidence status |
|---|---|---|---|
| 1 | Does parameter count predict training cost? | **No.** At equal accuracy, our reconstruction of ECN has 2.1× fewer parameters than dense networks but needs 3.4–9.7× the training time and 4.6–6.1× the batch-1 GPU latency (16 pairs, GTX 1650). | pre-specified rules met |
| 2 | Why? | Training-step time follows **activation volume** (R² 0.89 and 0.97 on two GPUs), not multiply–accumulate operations (R² 0.34 and 0.45). | exploratory |
| 3 | Can weight sharing be made cheap? | PLS-Net's first three variants train **24–34× faster per training step** than ECN at equal parameters (CIFAR-10). | design chosen after first results |
| 4 | Twenty datasets, twelve networks, 838 runs, one shared recipe | PLS-Net v2028 has the highest mean accuracy of the twelve (80.81 %; ECN 80.54 %, ResNet-tiny 80.17 %), but its lead over ECN is not significant (rows 5 and 7). It is more accurate than each of seven non-ECN baselines (p < 0.05; five of seven after Holm's correction). | post hoc tests |
| 5 | Against ECN | v2028's accuracy is **not shown to differ** (+0.27 points, p = 0.71) and it trains **13.9× faster** (geometric mean; faster on all 20 datasets). | post hoc tests |
| 6 | Cheapest to train | PLS-Net v2002 is the fastest model on **18 of 20** datasets: 9.5 minutes in total, against 10.4 for ResNet-8, 22.4 for v2028 and 332.3 for ECN. | post hoc tests |
| 7 | Does v2028's accuracy lead over ECN survive further tests? (revision stage) | **No.** The lead (+0.73 points) comes only from the eleven datasets that took no part in design selection (95 % CI −0.32 to +1.98, p = 0.41); on the nine design datasets ECN is ahead (−0.30, p = 0.016). With one common tuning search for all models, v2028 is level with ECN (−0.02 points, Holm p = 0.59) and more accurate than five of seven tuned non-ECN baselines; tuning did not raise the baselines (−0.15 on average). | pre-specified (log written before the data) |
| 8 | Is ECN's cost penalty an artifact of our implementation? | **No.** On an idle GPU ECN needs 15.5 to 16.4 times the step time of the other models and 4.6 to 4.8 times the peak memory of PLS-Net; on a laptop CPU (ONNX Runtime, batch 1, one thread) it needs 5.57 times the latency of ResNet-tiny. | pre-specified rules met |
| 9 | Longer training; 64×64 images | PLS-Net trained for 200 epochs needs 0.27 to 0.28 of the time of ECN at 50 epochs, without a significant accuracy lead (+0.81 and +0.96 points, Holm p 0.65 and 0.28). At 64×64, with the same stride-2 stem on the dense networks, PLS-Net's speed advantage disappears and an accuracy advantage of +2.7 to +3.9 points remains (three seeds, no test). | pre-specified; the accuracy claim was not supported |
| 10 | Inference on a CPU; int8 | PLS-Net is not generally faster than ordinary networks (fp32, batch 1, one thread: v2002 0.64, v2028 0.92 and v2006 1.29 times the latency of ResNet-tiny). int8 quantisation cost at most 0.44 points of accuracy but gave no speed-up on this CPU. | pre-specified; one CPU |

## The main figures

All figures are in this repository as PNG files; the manuscripts use the same files.

### 1. The same accuracy costs far more training time with weight sharing

![Training time against accuracy for dense networks and ECN](docs/figures_paper/fig1_time_vs_accuracy.png)

*Each point is one trained network (CIFAR-10 left, CIFAR-100 right, 200 epochs, one seed). Blue: ordinary dense networks. Green: ECN, the weight-sharing design. The horizontal axis is training time on a log scale, so a step to the right is a multiplication. At similar accuracy, the green points sit far to the right of the blue ones. ECN's most accurate points are higher than the dense networks reach, but at a much larger time.* (`docs/figures_paper/fig1_time_vs_accuracy.png`)

### 2. Why: time follows memory written, not arithmetic

![Training-step time against MACs and against activation volume](docs/figures_paper/fig2_step_time_vs_volume.png)

*Training-step time for nine network families, on two GPUs (top: RTX 5060, bottom: GTX 1650). Left column: against the number of arithmetic operations (MACs); the points scatter widely (R² 0.34 and 0.45). Right column: against activation volume; the points follow one line (R² 0.89 and 0.97). Red open symbols are PLS-Net, which was not used to draw the lines. This analysis was designed after the measurements, so it is exploratory.* (`docs/figures_paper/fig2_step_time_vs_volume.png`)

### 3. The design that follows from it: PLS-Net

![PLS-Net architecture](results/figures_pls/en/fig0_arquitetura.png)

*PLS-Net. A convolution stem and a few blocks work at the full image size; two stride-2 steps reduce the image by four in each direction; then **one** block with one set of weights is applied three times at the lowest resolution (shown in red). One pass at 8×8 writes a sixteenth of the activations of a pass at 32×32 with the same number of channels, so the repetition is cheap.* (`results/figures_pls/en/fig0_arquitetura.png`)

### 4. Twenty datasets: accuracy against total training time

![Accuracy against total training time over twenty datasets](results/figures_pls/en/fig10_pareto_acc_waktu.png)

*Each point is one network, averaged over twenty datasets. Higher is more accurate; further left is faster (log scale). The dashed line joins the networks that no other network beats on both axes: PLS-Net v2002, v2006 and v2028 (red). ECN (green, far right) is about as accurate as v2028 and takes roughly fifteen times longer in total. ResNet-8 (blue) is close to v2002 in time. Two axes only (no inference time, no memory), and a post hoc analysis.* (`results/figures_pls/en/fig10_pareto_acc_waktu.png`)

### 5. Which differences are statistically supported

![Significance map of 72 paired tests](results/figures_pls/en/fig11_mapa_significancia.png)

*72 paired tests: three PLS-Net variants (column groups) against eight rivals (rows), on accuracy, training time and peak memory, over twenty datasets. Dark red: PLS-Net better and the result survives a correction for running 72 tests. Light red: better only before that correction. Gray: not shown to differ. Blue: PLS-Net worse (dark: survives the correction). Note the two dark-blue cells in the ResNet-8 row: v2006 and v2028 take **more** training time than ResNet-8 (1.80× and 2.29×). Gray does not mean "equal"; it means the data cannot tell.* (`results/figures_pls/en/fig11_mapa_significancia.png`)

## What did not hold

The manuscripts report these as results, not as footnotes.

- **v2028's accuracy lead over ECN does not survive the added tests** (manuscript Section 4.6): it comes from the eleven confirmation datasets and is not significant there, it is absent after equal tuning (−0.02 points), and PLS-Net trained for 200 epochs is not significantly ahead of ECN trained for 50. Earlier manuscript versions (up to v2.8, still in the git history) claimed the highest mean accuracy and a lead over all seven non-ECN baselines; v3.0 replaces those claims by the ones the tests support.
- **ECN is more often the most accurate model**: 11 of 20 datasets, against 5 for v2028. v2028's small mean advantage over ECN (+0.27 points, not significant) depends on two datasets (RetinaMNIST and Oxford-IIIT Pets); without them it is −0.17.
- **PLS-Net is not faster at inference** than ordinary dense networks, and **v2028 needs 2.29× the training time of ResNet-8**. Per training step it equals ResNet-tiny (0.95 to 0.98 times) at 1.49 times the peak memory, and at 64×64 with an equal stem its speed advantage over dense networks is gone.
- The rules **"PLS-Net leads the ranking" and "PLS-Net dominates other networks" failed** (they were fixed before the data).
- **Optuna tuning of v2028 did not improve it** on new seeds (−0.16 points, 95 % CI −0.60 to +0.29).
- The final training recipe helps networks of about 219 000 parameters and more, and **lowers the accuracy of small ones**.
- Of the 120 predictions scored in the later stages of the project, **54 were met**; in the major-revision stage **26 of 34** were met (Appendix F.8), and the failed ones are listed.
- The manuscript's table of claims (Appendix E.6) lists 27 claims: **12 supported, 15 not supported**.

## How to read this repository

| You have | Read | What you get |
|---|---|---|
| 5 minutes | this page: [Summary](#summary-in-plain-language), [Key results](#key-results), [Figures](#the-main-figures) | the question, the answer, the limits |
| 30 minutes | [`docs/STUDY_GUIDE.md`](docs/STUDY_GUIDE.md) | the study step by step, a glossary, how to read each figure, what is solid and what is not |
| 1–2 hours | [`manuscripts/Parameters-Are-Not-Cost_v3.0_condensed.pdf`](manuscripts/Parameters-Are-Not-Cost_v3.0_condensed.pdf) | the paper: the main text, then Appendices A–F with the complete protocol and results |
| to check a claim | [`REPRODUCING.md`](REPRODUCING.md) and [Check the numbers](#check-the-numbers) | which analyses re-run, and what they give |
| to see how decisions were made | [`docs/PROJECT_LOG_id.md`](docs/PROJECT_LOG_id.md) | the dated project log (in Indonesian) |

## Repository layout

```
README.md             this page
manuscripts/          v3.0 condensed (.docx, .pdf) and v1.6 full (.docx, .pdf)
docs/                 STUDY_GUIDE.md (start here for details), manuscript sources in Markdown, figures, PROJECT_LOG_id.md
code/                 models, training, measurements, analyses, table and figure builders; code/README.md is an index
results/              one record per training run (runs_*.jsonl), analysis outputs (public/*.json), latency and
                      mechanism measurements, figures (figures_pls/en/), train/validation splits (split_*.npz)
logs/                 GPU power logs
data/_novos/          shell scripts that download the extra datasets
DATA.md               where the twenty datasets come from and how they were prepared
REPRODUCING.md        what can be re-run, with the checked output
MANIFEST_SHA256.txt   SHA-256 of every file in the repository
LOCAL_DATA_SHA256.txt SHA-256 of every file in the local-only bundle (see below)
LICENSE, CITATION.cff, requirements*.txt
```

**Local-only bundle.** The author's working folder also holds the data a full re-run needs, about 4.0 GB, which is **not** in this GitHub repository (see `.gitignore`): the prepared datasets (`data/<name>_png.npz`, 3.2 GB: the twenty datasets of the study plus the 64×64 array of the pilot), trained checkpoints and teacher weights (`results/ckpt/`, `results/teachers/`, 607 MB), per-sample predictions (`results/preds/`, 32 MB) and a few small state folders. `LOCAL_DATA_SHA256.txt` lists the SHA-256 of each of those files, so a re-prepared dataset can be compared with the one used here.

## Check the numbers

The statistical analyses read `results/` and need only NumPy, SciPy and Matplotlib (no GPU, no PyTorch).

```bash
pip install -r requirements.txt
python code/analisis_signifikan.py      # the 72 paired tests of the twenty-dataset benchmark -> results/public/analisis_signifikan.json
python code/analyze_20.py               # the twenty-dataset rules and predictions
python code/analyze_signifikansi_pls.py # PLS-Net v1 against each model on CIFAR-10 (200 epochs, 3 seeds)
python code/verify_repo.py              # re-runs every analysis that needs no PyTorch and compares with the shipped files
```

What the checker found, on 2026-12-02 (details in [`REPRODUCING.md`](REPRODUCING.md)): of 39 analysis scripts, 36 run without PyTorch from a clone and **26 reproduce the shipped result files exactly**, including the 72 paired tests. Ten write files that differ, because the shipped files were produced before later runs were added to `results/`; the manuscripts were prepared from the shipped files, and we did not compare every manuscript number against a re-run of those ten. The six analysis scripts added in the major-revision stage were checked separately on 2026-12-12 (`python code/verify_repo.py analyze_confirm11.py analyze_pe200.py analyze_revision.py analyze_revision_interim.py analyze_rv4.py analyze_variance.py`): two (`analyze_confirm11.py`, `analyze_revision_interim.py`) reproduce every file they write exactly; the other four (`analyze_pe200.py`, `analyze_revision.py`, `analyze_rv4.py`, `analyze_variance.py`) import PyTorch through the shared helper modules and were not run by the checker. The counts above and in the README refer to the check of 2026-12-02. With the local-only bundle present, 37 run and 27 reproduce exactly. Naming conventions: `analyze_<programme>.py` reads the run files of one experimental programme and writes `results/public/analysis_<programme>.json`.

Re-running the **training** needs an NVIDIA GPU, PyTorch (`requirements-train.txt`) and the datasets (`DATA.md`). Models are in `code/models.py` and `code/models_extra.py` (PLS-Net variants: `PLS_VARIANTS`); `code/run_experiments.py` runs a configuration; `code/selftest.py` checks parameter budgets and the equivalence of the re-parameterised blocks.

## Limits of the study and of this repository

**The study.** PLS-Net was designed after the first results and its variants were chosen on CIFAR-10, so it is an exploratory design, not a confirmed one. Images are 28×28 or 32×32 pixels, with one 64×64 pilot, and there is no ImageNet-scale or edge-device test. Cost was measured on two consumer GPUs (a laptop RTX 5060 and a desktop GTX 1650) and two CPUs (the int8 tests on one laptop CPU only), and the speed advantage over dense networks is specific to the GPU with tensor cores. **ECN is our reconstruction** (decoded from 108 published parameter counts, all matched), not the original authors' code, and it was tuned with 10 trials against 15 for the other models. Most results use three random seeds, so intervals understate the full variance, the tests across datasets are post hoc, and the baselines share one training recipe; in the revision stage all models were also tuned with one common search (CIFAR-10 only, one seed per trial), not individually.

**The repository.**
- Code comments and docstrings are mostly in Portuguese and Indonesian; the manuscripts are in English.
- The protocol log (`docs/PROJECT_LOG_id.md`) is a file kept by the author, not a third-party registry. Its dates can be checked against file metadata and run records, but not independently, and the history of this repository starts when it was first committed.
- **The 64×64 pilot.** Stage `XS64A` trains PLS-Net and two dense networks on Tiny-ImageNet at its native 64×64 resolution (one seed, 50 epochs; see `DATA.md`, `results/runs_XS64A_w0.jsonl` and entries 30.165 and 30.166 of the project log). The manuscript reports it (Section 4.7, Appendix F.4) together with the control that gives the dense networks the same stride-2 stem, which removes the speed advantage the pilot first showed.
- **The major-revision stage** (log entries 30.172 onward) was planned after a simulated review of manuscript v2.8. That review was written by an AI assistant, not by a real reviewer; the protocol (a design document with five dated amendments), every experiment and the rebuilt manuscripts are recorded in the log.
- The scripts that operated the two machines (launchers, monitors, remote synchronisation) are left out.
- The PDFs were produced with Microsoft Word. The `.docx` can be rebuilt from the Markdown sources with `code/make_ringkas.py` and `code/report_progress/md2paper.js` (Node.js and the `docx` package).
- **AI assistance** in the preparation of the manuscript and code is declared in the manuscripts (section "Declaration of generative AI and AI-assisted technologies").

## Citation and licence

Cite the preprint (see [`CITATION.cff`](CITATION.cff)); update this when a published version exists:

> Khalfani, T. A. (2026). *Parameters Are Not Cost: Where to Share Weights in Tiny Convolutional Networks, Evaluated on Twenty Datasets.* Preprint, v3.0, not peer reviewed.

**Code:** MIT License ([`LICENSE`](LICENSE)). **Manuscripts, documentation text and figures** (`manuscripts/`, `docs/`, `results/figures_pls/`) are copyright of the author, all rights reserved, until publication. The datasets are public and keep their own licences (`DATA.md`).
