# Study guide

A step-by-step explanation of the study *Parameters Are Not Cost*, for a reader who knows what a neural network is but has not followed this work. No statistics background is assumed; every technical term is explained where it first appears and again in the [glossary](#8-glossary).
The numbers here are the manuscript's numbers (condensed version v3.0). The manuscript is the authority; this guide only explains it.

**Contents:** [1. The question](#1-the-question) · [2. Background in five minutes](#2-background-in-five-minutes) · [3. What was compared](#3-what-was-compared) · [4. How the study was run](#4-how-the-study-was-run) · [5. Findings, one by one](#5-findings-one-by-one) · [6. How strong is the evidence](#6-how-strong-is-the-evidence) · [7. Limitations](#7-limitations) · [8. Glossary](#8-glossary) · [9. Questions a reader may ask](#9-questions-a-reader-may-ask) · [10. Where to find things](#10-where-to-find-things)

---

## 1. The question

Papers on small, efficient image classifiers usually report two numbers: **accuracy** and **parameter count** (how many numbers the network learns). The implicit claim is "fewer parameters means a cheaper network".

For someone who has to train or run the network, the cost is different: **how long training takes**, **how long one prediction takes**, and **how much memory and energy it uses**. This study asks three questions:

1. Does parameter count predict that cost for tiny networks (about 117 000 parameters)?
2. If not, what does predict it?
3. Can a network be designed, using the answer to 2, that gives a better balance between accuracy and cost?

## 2. Background in five minutes

**Parameters and arithmetic.** A convolutional network is a stack of layers. Each layer has weights (parameters) and, for every image, performs a number of multiply–adds (**MACs**). Parameters measure the size of the model; MACs measure the amount of arithmetic.

**Activations.** Each layer also produces an output for each image: the **activations**. They have to be written to memory, and during training they have to be kept for the backward pass. The **activation volume** is how many numbers a network writes for one image. On a GPU, moving numbers through memory is often slower than the arithmetic itself, so activation volume can matter more than MACs.

**Weight sharing.** One way to cut parameters is to apply the *same* block of weights several times in a row (a *recursive* network). The parameter count stays that of one block, but the arithmetic and the activations are those of several. Two published designs that do this at tiny budgets are **ThriftyNets** and **ECN** (evenly cascaded convolutional networks). In ECN the repeated computation happens at full image resolution, where each repetition writes many activations.

**Resolution.** Inside a network the image is repeatedly shrunk. For a 32×32 input, the lowest resolution used here is 8×8. With the same number of channels, one pass at 8×8 writes a sixteenth of what one pass at 32×32 writes.

## 3. What was compared

Twelve networks, all with at most 117 450 parameters (a few more for datasets with more classes), so that the comparison is at the same size.

| Network | Type | Parameters | Activation volume (million elements per image) |
|---|---|---|---|
| ResNet-tiny | dense | 109 260 | 0.33 |
| RepNet | dense (merges to plain convolutions at inference) | 113 230 | 0.50 |
| ResNet-8 | dense | 75 050 | 0.26 |
| MobileNetV3-small | depthwise | 87 274 | 0.33 |
| MobileNetV2 | depthwise | 116 074 | 1.30 |
| ShuffleNetV2 | depthwise | 115 420 | 0.60 |
| GhostNet | depthwise | 112 486 | 0.52 |
| **ECN** (our reconstruction) | weight sharing at full resolution | 108 762 | **5.45** |
| **PLS-Net v1** | weight sharing at lowest resolution | 113 162 | 0.34 |
| **PLS-Net v2002** | same | 108 522 | 0.22 |
| **PLS-Net v2006** | same | 111 138 | 0.40 |
| **PLS-Net v2028** | same, with inverted-residual blocks | 114 098 | 0.70 |

ECN has 16.5 times the activation volume of ResNet-tiny with only 3.0 times its arithmetic. That single contrast is the heart of the study.

**ECN is a reconstruction.** To our knowledge the authors of ECN published no code. We decoded its structure from 108 published parameter counts and our version matches all of them; but it is still our version.

**PLS-Net** (*Pyramid, Late-Share*) is the design proposed here. A stem and a few ordinary blocks work at the full resolution; two stride-2 steps shrink the image by four in each direction; then **one block with one set of weights is applied three times at the lowest resolution**, with separate normalisation statistics for each pass; then a global average and a linear classifier. See the architecture figure in the [README](../README.md#3-the-design-that-follows-from-it-pls-net).

## 4. How the study was run

**Datasets.** Twenty public image-classification sets, all used at 28×28 or 32×32 pixels: CIFAR-10, CIFAR-100, Fashion-MNIST, MNIST, KMNIST, SVHN, EuroSAT, GTSRB, BloodMNIST (the nine used throughout), and eleven added later to test generality without any design choice being made on them (seven more MedMNIST medical-image sets, and Oxford-IIIT Pets, STL-10, Imagenette, Tiny-ImageNet). See [`../DATA.md`](../DATA.md).

**Training.** All networks use one recipe, called R0 (SGD with momentum, learning rate 0.4, weight decay 5·10⁻⁴, batch size 256, warm-up then cosine decay). The learning rate and weight decay were chosen once, on ResNet-tiny, before PLS-Net existed, so PLS-Net was not tuned to them. The twenty-dataset benchmark uses 50 epochs; the CIFAR studies use 200. Each result is repeated with three random seeds where possible (one seed for ECN on four datasets, because it is so slow).

**Measuring cost.** Two computers, never mixed: a desktop with a GTX 1650 (fp32) and a laptop with an RTX 5060 (bf16). Training time is taken only from runs that had an idle GPU to themselves. Inference time is the time for one image at a time ("batch 1"). Energy comes from the GPU board's power reading during the run. Activation volume is counted by a script that adds up the elements written by every operation of one forward pass.

**Pre-specification.** Before a group of experiments, the rules for calling a result a success or a failure, and numerical predictions, were written to a dated log (`docs/PROJECT_LOG_id.md`, in Indonesian). After the experiment, the result was scored against them. This guards against explaining a result after the fact, but the log is a file the author keeps, not an external registry.

**What was and was not pre-specified.** The finding that ECN costs far more than dense networks was a pre-specified rule that was met. PLS-Net was designed *after* the first results, using the mechanism of finding 2, and its variants were chosen on CIFAR-10 only. Everything about PLS-Net is therefore **exploratory**: the twenty-dataset benchmark tests whether it generalises, but the design was not locked in advance. Several comparisons across datasets (the 72 paired tests) were also decided after seeing the data and are labelled **post hoc** in the manuscript.

**Statistics, briefly.** Within one dataset, two networks are compared with a **95 % confidence interval** of their difference over the seeds (the range in which the true difference plausibly lies). Across datasets, networks are compared with the **Wilcoxon signed-rank test** (is one network better on more datasets, and by more, than chance would give?), treating each dataset as one observation. With 72 such tests, some would pass by luck, so **Holm's correction** is applied: the p-value threshold is tightened according to how many tests were run. A result that survives it is much more trustworthy than one that only has p < 0.05. And **"not significant" does not mean "equal"**: with three seeds the data may simply be unable to tell.

## 5. Findings, one by one

Section numbers refer to the condensed manuscript v3.0; the appendices contain the complete protocol and tables.

**Finding 1: parameters are not cost** (Section 4.1; Appendix B). Take pairs of ECN and dense networks whose accuracy differs by at most one point. The dense networks train 3.4 to 9.7 times faster and answer 4.6 to 6.1 times faster at batch 1, while having 2.15 times more parameters. Of 8 ECN configurations on CIFAR-10, 4 are beaten by a dense network on both accuracy and training time; on CIFAR-100, 7 of 9. The penalty belongs to ECN's design, not to efficient networks in general: ResNet-8 and MobileNetV3-small do not pay it. Where parameters are extremely scarce (about 10 000), ECN's recursion does buy accuracy (7.5 points more than ResNet-tiny) at 6.6 times the training time. *Status: pre-specified rules met.* See [Figure 1](../README.md#1-the-same-accuracy-costs-far-more-training-time-with-weight-sharing).

**Finding 2: the mechanism** (Section 4.2; Appendix B). Across nine network families, three image sizes and two GPUs, the training-step time lines up with activation volume (R² 0.89 on the RTX 5060, 0.97 on the GTX 1650) and not with MACs (0.34 and 0.45). A profile of the GPU kernels agrees: about 85 % of ECN's time is in memory-bound operations. That activation counts predict runtime for ordinary networks is known from earlier work; the contribution here is to test it on the whole training step of tiny and weight-sharing networks. *Status: exploratory*, with a blind prediction registered in advance that succeeded on two of two further families. See [Figure 2](../README.md#2-why-time-follows-memory-written-not-arithmetic).

**Finding 3: sharing at low resolution is cheap** (Section 4.3; Appendix D). PLS-Net's first three variants need 24 to 34 times less time per training step than ECN at equal parameters, 26 to 40 times less energy for a 100-epoch run, and have 5.6 to 8.7 times lower batch-1 GPU latency. Two controls separate causes: the repetition itself gives a small accuracy gain at equal training time (0.45 to 0.48 points at the 50- and 100-epoch schedules, not detectable at 200 epochs), whereas **most of PLS-Net's speed advantage over ordinary dense networks comes from choosing channel widths that are multiples of eight**, which GPUs handle well, not from the architecture. And on the GTX 1650, which has no tensor cores, that advantage over dense networks disappears. *Status: design chosen after first results; controls pre-specified.*

**Finding 4: twenty datasets** (Section 4.4; Appendix E). On all twenty datasets, with the same recipe and no per-dataset tuning, PLS-Net v2028 has the highest mean accuracy (80.81 %) of the twelve networks, 0.27 points above ECN, a lead that Finding 7 shows does not survive further tests. PLS-Net v2002 has the lowest total training time (9.5 minutes over twenty datasets, against 10.4 for ResNet-8, 22.4 for v2028 and 332.3 for ECN) and is the fastest on 18 of 20. Taking both axes together, v2002, v2006 and v2028 are the three networks that no other network beats on both. See [Figure 4](../README.md#4-twenty-datasets-accuracy-against-total-training-time).

**Finding 5: what the statistics support** (Section 4.5; Appendix E). Of 72 paired tests, 54 have p < 0.05: PLS-Net is ahead in 46 and behind in 8. After Holm's correction, 36 wins and 2 losses remain. v2028 is more accurate than each of seven non-ECN networks (by 0.64 to 3.61 points; five of seven after correction), but **not shown to differ from ECN** (+0.27 points, p = 0.71), against which it trains 13.9 times faster. The two losses that survive correction are training time against ResNet-8 (v2028 needs 2.29 times as long, v2006 1.80 times). No variant is significantly ahead of every baseline on both accuracy and training time. See [Figure 5](../README.md#5-which-differences-are-statistically-supported).

**Finding 6: tuning and the final recipe** (Section 4.6; Appendix C and E). A longer final recipe (distillation from a larger teacher network, CutMix, and using the validation images) lifts larger networks a lot (for example ECN with 445 000 parameters from 73.22 % to 77.48 % on CIFAR-100) and lowers the accuracy of small ones, which is reported as a negative result. Automatic tuning of five training hyperparameters of v2028 with Optuna (31 trials) did not improve it on new seeds (−0.16 points, 95 % CI −0.60 to +0.29). *Status: pre-specified; the Optuna result is negative.*

**Finding 7: do the claims survive further tests?** (Sections 4.6 and 4.7; Appendix F). This stage was added after a simulated review of version 2.8 (written by an AI assistant, not a real reviewer); its protocol and predictions were written in the log before the data. (a) *ECN's cost penalty is not an artifact of our implementation:* on three implementations and on an idle GPU ECN needs 12 to 16 times the step time of ResNet-tiny, and on a laptop CPU with another engine (ONNX Runtime) 5.57 times the latency. (b) *The accuracy lead of v2028 over ECN does not hold up:* it comes only from the eleven datasets that took no part in design selection (+0.73 points, not significant), ECN is ahead on the nine design datasets (−0.30, p = 0.016), and when all twelve models are tuned with the same search v2028 is level with ECN (80.53 % against 80.54 %); it remains more accurate than five of the seven non-ECN baselines. (c) *Longer training:* PLS-Net at 200 epochs uses 0.27 to 0.28 of the training time of ECN at 50 epochs and is not significantly more accurate (+0.81 and +0.96 points). (d) *At 64×64* the speed advantage over dense networks disappears once the dense networks get the same stride-2 stem, and an accuracy advantage of +2.7 to +3.9 points remains (three seeds, no test). (e) *int8 quantisation* costs at most 0.44 points but does not speed up inference on the CPU tested. *Status: pre-specified; 26 of the 34 predictions of this stage were met.*

## 6. How strong is the evidence

The manuscript lists every claim with its evidence and status in one table (Appendix E.6, Table A45 of the condensed version, copied below as built). **12 of its 27 claims are supported and 15 are not.**

| Claim | Evidence | Status |
|---|---|---|
| Parameter count does not predict the training time or latency of weight-shared designs | ECN needs 3.4 to 9.7 times the training time and 4.6 to 6.1 times the batch-1 GPU latency of dense CNNs at equal accuracy (Sections B.1 to B.4) | Supported (pre-specified; two GPUs) |
| The penalty belongs to particular designs, not to efficient networks in general | ResNet-8 and MobileNetV3-small do not pay it (Sections B.1 to B.4) | Supported (descriptive) |
| Training-step time follows activation volume rather than MACs | R² 0.89 and 0.97 against 0.34 and 0.45 (Section B.5) | Supported as exploratory; the relation is known for regular CNNs [6] |
| Distillation with CutMix helps networks of 219 k parameters and more, not smaller ones | Sections C.1 and C.3 | Supported (one family per size) |
| PLS-Net trains much faster than ECN at equal parameters | 24 to 34 times per step on CIFAR-10; faster on 20 of 20 datasets (ratio 0.072 for v2028, 0.030 for v2002; p < 0.0001; Sections D.1 and E.3) | Supported (design post hoc) |
| v2028 is more accurate than the seven non-ECN rivals | Significant across datasets against each with the shared recipe (+0.64 to +3.61 points; five of seven after Holm over 72 tests); 82 ahead, 58 tied, none behind in 140 pairs (Sections E.2 and E.3). After equal tuning of all models, five of seven (not ResNet-tiny, +0.40, nor RepNet, +0.29; Section F.2); on the confirmation set also not ResNet-tiny and RepNet (Section F.1) | Supported for five of the seven rivals after equal tuning; not supported for ResNet-tiny and RepNet |
| PLS-Net v2028 is the most accurate model on most datasets | ECN is the most accurate on 11 of twenty datasets, v2028 on five (Section E.2) | Not supported |
| v2028 is more accurate than ECN | +0.27 points over twenty datasets, p = 0.71; ahead on 1, tied on 13, behind on 2 of 16 datasets; below ECN trained with the final recipe (Sections D.10, D.11 and E.2); +0.73 on the confirmation set (p = 0.41) and −0.30 on the design set (p = 0.016; Section F.1); −0.02 after equal tuning (Holm p = 0.59; Section F.2); PLS-Net at 200 epochs against ECN at 50: +0.81 and +0.96 (Holm p = 0.65 and 0.28; Section F.6) | Not supported |
| v2002 is the cheapest to train and to hold in memory | Significantly lower training time than all eight rivals and lower peak memory than all eight (six after Holm); the margin over ResNet-8 is 6 % in time (Section E.3) | Supported (small margin over ResNet-8) |
| v2028 is cheap to train | Significantly slower than ResNet-8 (2.29 times) and MobileNetV3-small (1.23 times); about equal to ResNet-tiny and RepNet (Section E.3) | Not supported |
| A PLS-Net design leads the five- and four-axis ranking | Margin +0.77 on five axes and −0.125 on four (twenty datasets; Sections E.1 and E.2) | Not supported (pre-specified rule failed) |
| A PLS-Net design dominates other networks | No variant dominates more than one other model on seven axes (Section E.2); the accuracy and training-time front consists of three PLS-Net variants (Section E.3) | Not supported (the front is post hoc, two axes) |
| PLS-Net is faster at inference | Slower than ResNet-tiny, RepNet and ResNet-8 (1.1 to 2.4 times on the GTX 1650); GPU rank 4 to 7 of 12 (Sections D.7 and E.3) | Not supported |
| A design inside the cost box of ResNet-8 beats ResNet-8 | None of 64 designs at 200 epochs (Section D.12) | Not supported |
| Automatic tuning improves PLS-Net v2028 beyond R0 | Optuna, 31 trials at 50 epochs; confirmation at 200 epochs on seeds 3 to 5: −0.16 points (95 % CI −0.60 to +0.29; Section E.4); tuned on CIFAR-10 and tested on twenty datasets: −0.29 points (Section F.2) | Not supported |
| Equal tuning raises the accuracy of the baselines | Mean change −0.15 points over the seven non-ECN baselines (−0.73 to +0.25); ECN, v2002 and v2006 kept R0 (Section F.2) | Not supported (pre-specified T1 met) |
| The cost penalty of ECN is an artifact of our implementation | Step-time ratio ECN / ResNet-tiny 12.3 to 16.1 on three implementations, 15.5 on an idle GPU; torch.compile not testable (Sections F.3) | Not supported (rule K1 met; limited to the variants tested) |
| PLS-Net is faster per step than dense networks of the same size | Ratio to ResNet-tiny 0.95 to 0.98 at 32×32 and 0.97 to 0.98 at 64×64 (equal within 10 %); its peak memory is 1.49 times that of ResNet-tiny (Section F.3) | Not supported |
| PLS-Net keeps its speed advantage at 64×64 | With a stride-2 stem on the dense network as well, 0.88 to 0.89 of the training time of the dense network (Section F.4) | Not supported for the pilot claim of 4.7 times (stem effect) |
| PLS-Net is more accurate than dense networks at 64×64 with the same stem | +3.93 and +2.72 points at about 0.9 times the time; three seeds, no test (Section F.4) | Supported as descriptive |
| The data split adds variance beyond the seed | Split SD 0 to 0.09 points against seed SD 0.15 to 0.32 (Section F.5) | Not supported |
| PLS-Net trained for 200 epochs is more accurate than ECN trained for 50 | +0.81 and +0.96 points; Holm p = 0.65 and 0.28 (Section F.6) | Not supported |
| PLS-Net trained for 200 epochs needs less training time than ECN at 50 epochs | 0.27 to 0.28 of its time (geometric mean), less on 20 of 20 datasets; v2528 has no more parameters than ECN on 20 of 20 (Section F.6) | Supported (descriptive; times re-measured on an idle GPU for six datasets) |
| The cost penalty of ECN also holds for inference on a CPU with another engine | ONNX Runtime, batch 1, fp32, one thread: ECN 2.33 ms against 0.418 ms for ResNet-tiny, ratio 5.57 (6.0 against v2028 and 8.7 against v2002; Section F.7) | Supported (pre-specified P3; not blind) |
| PLS-Net is not faster than ResNet-tiny at int8 inference | Ratios 1.11, 1.75 and 1.25 for v2002, v2006 and v2028 (one thread); in fp32 v2002 0.64, v2028 0.92, v2006 1.29 (Section F.7) | Supported (pre-specified P1; not blind) |
| Static int8 quantisation costs at most 1 point of accuracy | −0.14 to +0.44 points for eleven networks on CIFAR-10 (Section F.7) | Supported (pre-specified P2) |
| Static int8 quantisation makes inference faster | Ratio of int8 to fp32 time 0.96 to 2.41 at one thread, 1.2 to 3.0 at four threads on this CPU and runtime (Section F.7) | Not supported on this hardware |

("Supported" is a statement about the evidence that exists, with its stated limits; it is not a claim that the result would hold on any hardware, image size or dataset. Section references in the table use the appendix numbering of the condensed manuscript.)

**A fair one-sentence summary.** *Weight sharing at full resolution is expensive in training time and latency, whatever its parameter count says; sharing at the lowest resolution keeps most of the idea at a fraction of the cost, giving accuracy comparable to ECN's at about one fourteenth of the training time; but it is not a general winner, and ordinary small networks remain faster at inference and, in the case of ResNet-8, cheaper to train.*

## 7. Limitations

- **Exploratory design.** PLS-Net was designed after the first results; its variants were selected on CIFAR-10.
- **Small images.** 28×28 and 32×32, plus one 64×64 pilot. No ImageNet-scale test, no test on an edge device (phone, microcontroller).
- **Two consumer GPUs and two CPUs.** The speed advantage over dense networks is specific to a GPU with tensor cores.
- **ECN is a reconstruction**, not the original code, and it was tuned with 10 trials against 15 for the other models.
- **Three seeds** (one for ECN on four datasets) with only the training seed varying; confidence intervals understate the total uncertainty. Cross-dataset tests are post hoc. Training times of a few seconds on the smallest datasets are noisy.
- **One shared recipe** for all networks. In the revision stage every model was also tuned with one common search (CIFAR-10 only, one seed per trial), which did not raise the baselines; they were not tuned per dataset.
- **The protocol log is self-kept.** Dates can be compared with file metadata and run records but not independently confirmed.
- **Not peer reviewed.**

## 8. Glossary

| Term | Meaning |
|---|---|
| **Parameter** | A number the network learns. "117 000 parameters" is the size of the model. |
| **MAC** | Multiply–accumulate: one multiplication plus one addition. The count of MACs is the amount of arithmetic per image. |
| **Activation / activation volume** | The output a layer produces for an image / the total number of such output elements a network writes for one image. |
| **Weight sharing, recursive network** | Applying the same weights several times in sequence, so parameters are counted once but arithmetic and activations several times. |
| **ECN, ThriftyNets** | Two published weight-sharing designs for tiny networks. Here, ECN is our reconstruction. |
| **PLS-Net (Pyramid, Late-Share)** | The design proposed here: weight sharing only at the lowest resolution. |
| **Dense / depthwise network** | Ordinary convolutions / a cheaper kind that filters each channel separately (MobileNet family). |
| **Resolution** | The side length of the image (or feature map) in pixels. |
| **Epoch** | One pass through the training images. |
| **Seed** | A number that fixes the random start of training. Repeating with different seeds shows how much results vary by chance. |
| **Accuracy** | Share of test images classified correctly. |
| **Latency** | Time to answer for one image (batch 1). |
| **Batch size** | How many images are processed together. |
| **fp32, bf16** | Number formats (32-bit and 16-bit); bf16 is faster on the newer GPU. |
| **Recipe R0** | The common training settings used for every network in the benchmark. |
| **Distillation, teacher** | Training a small network to imitate a larger "teacher" network. Used only in the final recipe. |
| **CIFAR, MNIST, MedMNIST …** | Public image datasets (see `DATA.md`). |
| **95 % confidence interval (Welch)** | A range in which the true difference between two networks plausibly lies, computed from the seeds. If it includes zero, the difference is not shown. |
| **p-value** | The probability of seeing a difference at least this large if there were really none. Small (below 0.05 by convention) means unlikely by chance. It is not the probability that a claim is true. |
| **Wilcoxon signed-rank test** | A test across datasets of whether one network is consistently better than another, without assuming a bell-shaped distribution. |
| **Holm's correction** | A way to tighten the p-value threshold when many tests are run, so that few results pass by luck. |
| **Pre-specified** | The rule or prediction was written in a dated log before the data it concerns. |
| **Post hoc / exploratory** | Decided after seeing data. Useful for finding things, weaker as proof. |
| **"Not significant" ≠ "equal"** | With little data, the test may simply be unable to detect a real difference. |
| **Pareto front** | The networks that no other network beats on every axis considered (here, accuracy and training time). |
| **R²** | How well a line fits a set of points: 1 is a perfect fit, 0 means none. Here, log–log fits of time against MACs or against activation volume. |
| **Geometric mean of ratios** | The usual way to average "how many times faster" across datasets (so that 2× and 0.5× cancel). |
| **Optuna** | A software tool that searches automatically for good training settings. |

## 9. Questions a reader may ask

**What is new here, and what is not?** Not new: the idea that FLOPs and parameters mislead about speed, and that activation counts predict GPU runtime for ordinary networks (earlier work, cited in the manuscript). New, as far as we could tell: testing it on the whole training step of networks under 120 000 parameters including weight-sharing ones; the matched comparison showing ECN's cost penalty with a pre-specified rule; the design (sharing only at the lowest resolution) and its controls; and the twenty-dataset record including the failures. A literature search of this size cannot prove that nothing similar exists.

**Is PLS-Net better than ECN?** On accuracy, the data do not show a difference (+0.27 points for v2028, p = 0.71; ECN is the most accurate model on more datasets), and the added tests of the revision stage (separate confirmation set, equal tuning, longer training) did not produce one: v2028 is level with ECN after equal tuning (−0.02 points). On training time, PLS-Net is much faster (13.9× for v2028). So the honest claim is "comparable accuracy at far less training cost", not "better".

**Is PLS-Net better than ordinary small networks?** v2028 is more accurate than each of seven non-ECN networks with the shared recipe (five of seven after equal tuning; not shown to differ from ResNet-tiny and RepNet), but it needs 2.29× the training time of ResNet-8; v2002 is the cheapest to train but, against ResNet-8, only by a small margin (0.94 times its training time, that is 6 % less) and without a significant accuracy gain (+0.55 points, not shown to differ). PLS-Net does not win at inference.

**Why does the manuscript list so many negative results?** Because the rules and predictions were fixed before the data, a rule that fails is a result. Hiding them would make the positive findings look stronger than the evidence allows.

**Can the numbers be checked?** The 72 paired tests and most other analyses can be re-run from the files in this repository with NumPy and SciPy (`python code/verify_repo.py`; see [`../REPRODUCING.md`](../REPRODUCING.md)). Training times and energy depend on the GPU and cannot be re-measured without the same hardware; the per-run records are in `results/runs_*.jsonl`.

**Was AI used?** Yes, and the manuscript declares it (section "Declaration of generative AI and AI-assisted technologies"): the author used Claude (Anthropic) to help write and run experiment and analysis code, to generate tables and figures from the logged results, and to draft and edit text, under the author's direction and review.

## 10. Where to find things

| Topic | Condensed manuscript (v3.0) | Full manuscript (v1.6) | Repository |
|---|---|---|---|
| Question and contributions | Section 1 | Section 1 | — |
| Related work | Section 2; Appendix A | Section 2 | `docs/` |
| Models, data, recipe, statistics | Section 3; Appendix A | Section 3 | [`../DATA.md`](../DATA.md), `code/models*.py` |
| Cost and mechanism (findings 1 and 2) | Sections 4.1, 4.2; Appendix B | Sections 4.1–4.5 | `results/`, `code/measure_*.py` |
| PLS-Net (finding 3) | Section 4.3; Appendix D | Sections 4.10–4.21 | `code/models_extra.py` |
| Twenty datasets and tests (findings 4 and 5) | Sections 4.4, 4.5; Appendix E | Sections 4.22–4.24 | `results/public/analisis_signifikan.json`, `code/analisis_signifikan.py`, `code/analyze_20.py` |
| Recipe and Optuna (finding 6) | Appendices C and E (Sections C.1 to C.3, D.10, E.4) | Sections 4.6–4.9, 4.25 | `code/optuna_pls.py`, `results/runs_OPT*_w0.jsonl` |
| Further tests of the claims (finding 7) | Sections 4.6, 4.7; Appendix F | Sections 4.27–4.34 | `code/analyze_revision.py`, `code/analyze_confirm11.py`, `code/analyze_variance.py`, `code/analyze_pe200.py`, `code/bench_idle.py`, `code/bench_ort_v3.py`, `results/public/` |
| Contributions | Section 5 | Section 5 | this guide, Section 5 |
| Claims table and limits | Appendix E.6 (Table A45); Section 4.8 | Section 5 | this guide, Sections 6 and 7 |
| Decision log | — | — | [`PROJECT_LOG_id.md`](PROJECT_LOG_id.md) (Indonesian) |

Appendices of the condensed manuscript: **A** protocol and related work in full; **B** cost and mechanism; **C** recipe, reproduction, Tiny-ImageNet and negative results; **D** PLS-Net; **E** twenty datasets, tests, Optuna, predictions and the full discussion; **F** the major-revision stage (confirmation set, equal tuning, implementation check, 64×64, variance, long training, CPU inference and int8, scoring).
