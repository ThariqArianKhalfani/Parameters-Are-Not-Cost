TITLE: Parameters Are Not Cost: Where to Share Weights in Tiny Convolutional Networks, Evaluated on Twenty Datasets
AUTHORS: Thariq Arian Khalfani¹,*
AFFIL: ¹ Master's Program in Informatics Engineering (Magister Teknik Informatika), Institut Teknologi Sepuluh Nopember, Surabaya, Indonesia
CORR: * Corresponding author: [corresponding author e-mail: see the manuscript]
STATUS: Preprint, draft v3.0 (condensed), 2026-12-12. Not peer reviewed. Main text with the complete protocol and results in Appendices A to F; no experiment or number differs from the full manuscript (version 1.6). Version 3.0 adds the major-revision stage (Sections 4.6 to 4.8 and Appendix F) and replaces claims of the highest mean accuracy by those that the added tests support.
ABSTRACT: Small image classifiers are usually judged by how many parameters they have. But parameters say little about what matters in practice: how long a network takes to train. We measured this for networks of about 117,000 parameters on two GPUs. First, in comparisons fixed in advance, ECN (our reconstruction), a network that reuses its weights at full image size, has 2.1 times fewer parameters than ordinary CNNs. Yet at equal accuracy it needs 3.4 to 9.7 times more training time and 4.6 to 6.1 times more GPU latency, and this is not an artifact of our implementation. Second, the reason is memory, not arithmetic: training time follows the amount of data a network writes (R² 0.89 and 0.97), not the number of operations (0.34 and 0.45). Third, we therefore reuse weights only where the image is smallest. Our design, PLS-Net, trains 24 to 34 times faster per step than ECN (first three variants, CIFAR-10). Across twenty datasets (838 runs, twelve networks), PLS-Net v2028 reaches the accuracy of ECN while training 13.9 times faster: 80.81 % against 80.54 % with a shared recipe, and 80.53 % against 80.54 % when every model is tuned in the same way (not significantly different). It remains more accurate than five of the seven tuned non-ECN baselines. PLS-Net v2002 is the fastest model to train on 18 of the 20 datasets. On a laptop CPU, ECN needs 5.57 times the inference time of ResNet-tiny. Code, the protocol log and every run are provided.
KEYWORDS: tiny neural networks; parameter efficiency; training cost; inference latency; weight sharing; knowledge distillation; pre-specified evaluation; multi-dataset benchmark; green AI
HIGHLIGHTS:
- Full-resolution weight sharing costs 3.4–9.7× training time at equal accuracy
- Step time follows activation volume (R² 0.89–0.97), not MACs
- Sharing only at low resolution trains 24–34× faster per step than ECN (CIFAR-10)
- v2028 is level with ECN on 20 datasets after equal tuning, 13.9× faster
- v2002 is the fastest to train on 18 of the 20 datasets

## 1. Introduction

Compact image classifiers are usually compared by parameter count and floating-point operations. Weight sharing shows how misleading these proxies can be: a block applied three times has the parameters of one block but three times the activations. ThriftyNets [1] and ECN [2] exploit this to reach strong accuracy per parameter at budgets of a few thousand to a few hundred thousand parameters. A practitioner needs to know what those parameters cost in training time and inference latency.

The gap is large and easy to measure. ResNet-tiny (109,260 parameters) and our reconstruction of ECN (108,762 parameters) have the same size. On the same GPU, ECN is 1.81 points more accurate, yet it needs 11.6 times the training time and 10.9 times the energy (GTX 1650, CIFAR-10, 200 epochs; Table {{T:4}}). Parameter count predicted neither cost.

Evidence on proxies for cost concerns mostly inference and larger networks [3,4,20,21]; controlled comparisons of tiny networks that include weight-shared designs, training time and energy are scarce, and many small-model papers report a single figure per model, choose the best checkpoint on the test set or copy baseline numbers from other protocols (Section 2). This raises three questions: does parameter count predict cost for tiny networks; if not, why; and does placing the shared computation where it is cheap give a better trade-off between accuracy and cost? Section 3 describes the networks and the protocol, Section 4 answers these questions with measurements, and Section 5 states the contributions that those measurements support.

## 2. Related work

**Proxies for cost.** ShuffleNet V2 [3] argues that FLOPs ignore memory access cost, parallelism and platform and recommends direct measurement. For regular CNNs scaled in width, depth and resolution, GPU runtime is strongly predicted by the number of activations and weakly by FLOPs or parameters [20,21], and no single cost indicator is reliable [22]; neither parameters nor FLOPs predict the energy of multilayer perceptrons [4]. Recent comparisons of lightweight CNNs either fine-tune pretrained models at high resolution [5] or vary only the width within a family [6]. We therefore do not present activation volume as a new explanatory variable. We test it where these works did not: for the whole training step of networks below 120 k parameters, for weight-shared recursive networks, and through a blind prediction on families whose measurement was announced in advance.

**Compact networks and weight sharing.** ResNet [7], RepVGG [8], MobileNetV2 and V3 [9,10], ShuffleNetV2 [3] and GhostNet [11] are our dense and depthwise baselines; ResNet-8 follows the CIFAR ResNet pattern and the MLPerf Tiny reference model [27]. Reusing weights across layers is an old way of cutting parameters: ShaResNet [32], recurrent residual networks with step-specific normalisation [33], the iterative refinement of late residual blocks [34], iterative and recursive reuse of modules [13,43,44,45] and, at tiny budgets, ThriftyNets [1] and ECN [2]. These works judge designs by parameters and accuracy, although ignoring the repetition of weights can mislead comparisons [46]. To our reading, none of them confines the repetition to the lowest resolution because few activations are written there, and none reports training time and energy across datasets and GPUs; a search of this size cannot show that no such study exists.

**Training speed and tuning.** Time to accuracy is the metric of DAWNBench [25] and MLPerf Training [26]; the fastest CIFAR-10 training recipes reach 94 % without a parameter limit [15], and EfficientNetV2 searches for training speed at ImageNet scale [24]. Random search [57] and the Tree-structured Parzen Estimator [56], implemented in Optuna [55], are standard tuning tools; we test tuning separately, with selection on validation data and confirmation on new seeds.

Table {{T:POS}} places this study among these lines of work. Its columns are five research questions: the three questions of Section 1 and two about the strength of the evidence. RQ1: does parameter count predict training and inference cost for tiny networks, and is a gap a property of weight sharing in general or of particular designs? RQ2: does activation volume explain that cost? RQ3: where in the network should shared weights be placed? RQ4: are the differences supported across twenty datasets under rules fixed in advance? RQ5: do a training recipe or automatic tuning change the picture?

Table {{T:POS}}. Scientific question coverage and positioning of the present study.

| Line of work | RQ1: cost vs parameters | RQ2: mechanism | RQ3: where to share | RQ4: twenty datasets, rules in advance | RQ5: recipe and tuning |
|---|---|---|---|---|---|
| Tiny weight-shared and recursive networks [1,2,13,32–34,43–46] | ◐ | – | ◐ | – | – |
| Cost proxies beyond FLOPs and parameters [3,20–22] | ✓ | ✓ | – | ◐ | – |
| Energy of deep neural networks [4] | ◐ | – | – | – | – |
| Comparisons of lightweight CNNs [5,6] | ◐ | – | – | ◐ | ◐ |
| Efficient dense and depthwise designs [8–11,24] | ◐ | – | – | ◐ | – |
| Benchmarks of training or inference speed [15,25–27] | ◐ | – | – | ◐ | ◐ |
| Distillation and augmentation for small networks [14,17–19] | – | – | – | – | ✓ |
| Hyper-parameter tuning [55–57] | – | – | – | – | ✓ |
| Statistics for multi-dataset comparisons [47,51,54] | – | – | – | ✓ | – |
| **Present study** | **✓** | **✓** | **✓** | **✓** | **✓** |

*Notes:* ✓ the cited evidence addresses the question within its own domain and setting; ◐ it provides partial evidence; – the question is left unmeasured. Symbols represent coverage of questions, not novelty, and a count of check marks is not a measure of contribution. The marks are our reading of the cited works.

## 3. Method

### 3.1. Data

We use twenty public image-classification datasets (Table {{T:1}}). Nine were used throughout the study (the design set: CIFAR-10 and CIFAR-100, Fashion-MNIST, MNIST, KMNIST, SVHN, EuroSAT, GTSRB and BloodMNIST); eleven were added afterwards to test generality and were not used in any design selection (the confirmation set: seven MedMNIST sets and four sets of natural images). All images are 28×28 or 32×32 pixels. Augmentation is a random crop and a horizontal flip, with the flip switched off where mirroring changes the meaning; normalisation uses training images only. Splits and preparation are given in Appendix {{S:3.1}}.

Table {{T:1}}. The twenty datasets: group (original: used throughout; MedMNIST and natural: added for the benchmark), classes, input (channels × side²), images for training, validation and test, horizontal flip, and parameter limit of the models.

{{ROWS:1}}

### 3.2. Models

All networks are compared at a common budget of at most 117,450 parameters, the size of a published ECN configuration, on ten-class data (129,060 for CIFAR-100 and 133,272 for Tiny-ImageNet in the benchmark, the sizes of ECN with 100 and 200 classes). The baselines are three dense networks (ResNet-tiny, RepNet, which merges to plain convolutions at inference, and ResNet-8), four depthwise networks (MobileNetV3-small, MobileNetV2, ShuffleNetV2 and GhostNet, rewritten for small images) and ECN, *our reconstruction*, whose structure was decoded from 108 published parameter counts and matches all of them; to our knowledge no official code exists.

**PLS-Net** (Pyramid, Late-Share; Fig. {{F:AR}}) puts the repeated computation where it writes few activations. A 3×3 stem and n₁ residual blocks work at the input resolution; one block with stride 2 and a convolution with stride 2 reduce it by four; a single residual block at the lowest resolution is then applied three times with one set of convolution weights, separate batch-normalisation parameters for each iteration and a zero-initialised last scale, followed by global average pooling and a linear classifier. One iteration at 8×8 writes a sixteenth of the activations of one iteration at 32×32 with the same number of channels. The shared block is a basic block or an inverted residual block with expansion four. Four variants are evaluated (Table {{T:2}}), all chosen using CIFAR-10 only: v1 is the first design, and v2002, v2006 and v2028 come from a random search (Appendix {{S:4.18}}); v2002 has the same configuration as an earlier variant, v4, which the search drew again.

![Fig. {{F:AR}}. PLS-Net. One residual block with a single set of convolution weights is applied three times at the lowest resolution, where each iteration writes few activations (dimensions for v2028-type designs; widths c₁, c₂, c₃ and the number of stage-1 blocks n₁ are given in Table {{T:2}}).](results/figures_pls/en/fig0_arquitetura.png){w=5.6}

Table {{T:2}}. Models at the common budget (CIFAR-10 shape). MACs and activation volume are per 32×32 image; widths of the PLS-Net variants as c₁/c₂/c₃ and n₁.

| Model | Class | Parameters | MACs (M) | Activation volume (M elements) |
|---|---|---|---|---|
| ResNet-tiny (w = 19) | dense | 109,260 | 17.5 | 0.33 |
| RepNet (w = 20) | dense, re-parameterised | 113,230 | 15.3 | 0.50 |
| ResNet-8 | dense | 75,050 | 12.2 | 0.26 |
| MobileNetV3-small (0.2×) | depthwise | 87,274 | 1.7 | 0.33 |
| MobileNetV2 (0.21×) | depthwise | 116,074 | 6.6 | 1.30 |
| ShuffleNetV2 (0.29×) | depthwise, shuffle | 115,420 | 4.2 | 0.60 |
| GhostNet (0.16×) | depthwise | 112,486 | 1.8 | 0.52 |
| ECN (block 5, 32 ch., 7/8) | weight sharing | 108,762 | 52.8 | 5.45 |
| PLS-Net v1 | 16/32/64, n₁ = 1, basic | 113,162 | 24.2 | 0.34 |
| PLS-Net v2002 | 16/32/64, n₁ = 0, basic | 108,522 | 19.4 | 0.22 |
| PLS-Net v2006 | 24/24/64, n₁ = 1, basic | 111,138 | 29.1 | 0.40 |
| PLS-Net v2028 | 16/40/80, n₁ = 1, inverted residual | 114,098 | 22.7 | 0.70 |

### 3.3. Training and measurement of cost

All models share recipe R0: SGD with Nesterov momentum 0.9, learning rate 0.4, weight decay 5·10⁻⁴, batch 256, a warm-up over 15 % of the steps followed by cosine decay, and the weights of the last epoch. The learning rate and weight decay were chosen once, on ResNet-tiny, before PLS-Net existed, so they were not tuned for it. The CIFAR studies use 200 epochs and the twenty-dataset benchmark 50 epochs. A final recipe adds distillation from a ResNet-18 teacher [17,19], CutMix [18] and the validation images.

Cost is measured on two GPU groups that are never mixed, a GTX 1650 (fp32) and an RTX 5060 Laptop (bf16), both with CUDA graphs. Training time is taken only from runs executed alone on an idle GPU, latency at batch size 1, and energy from the board power sampled during the run. *Activation volume* is the number of elements written by all non-view operations of one forward pass per image (Appendix {{S:3.4}}).

### 3.4. Pre-specification and statistics

Designs, decision rules and predictions were written to a time-stamped protocol log before the corresponding data; the log was not deposited with an external registry. Comparisons use Welch 95 % intervals; a model counts as faster with comparable accuracy only if the time ratio is at least 2.0 (lower bound 1.5) and its accuracy is at most 1.0 point lower (lower bound −1.5). Across datasets we use two-sided Wilcoxon signed-rank tests [52,47] with Holm's correction [51] over the whole family; these tests are post hoc, and "not significant" is not read as equivalence [53]. The tests of Sections 4.6 and 4.7 were written to the log on 9 to 12 December, before their data, except the 200-epoch comparison, which was added after the accuracy edge over ECN had been seen to be small; the analysis of the design and confirmation sets re-analyses data that had already been seen and is not a blind test. Details are in Appendix {{S:3.5}}.

## 4. Results

### 4.1. Equal parameters do not mean equal cost

Across 16 pairs of ECN and dense networks whose accuracies differ by at most 1.0 point (one seed; threshold fixed after viewing these data), the dense networks train 3.4 to 9.7 times faster (median 5.5 on CIFAR-10) and run batch-1 inference 4.6 times (CIFAR-10) to 6.1 times (CIFAR-100) faster at the median, with 2.15 times more parameters (Fig. {{F:1}}). Four of eight ECN configurations on CIFAR-10 and seven of nine on CIFAR-100 are dominated by a dense network on the plane of training time and accuracy. At the common budget with three seeds (Table {{T:4}}), ECN is the most accurate model, 1.81 points above ResNet-tiny (95 % CI 1.41 to 2.22), but it needs 11.6 times its training time and 10.9 times its energy: under the pre-specified rule this is a trade-off, as predicted. On one CPU thread ECN is 7.5 to 7.8 times slower than ResNet-tiny.

The penalty is design-specific. The dense networks are not faster to train than ResNet-8 or MobileNetV3-small (time ratios 0.70 to 0.79) nor than ShuffleNetV2 or GhostNet (0.98 to 1.21), and are 0.8 to 2.7 points more accurate than these four; their speed advantage holds against ECN and MobileNetV2 only. The cost penalty is replicated on a second GPU and on Tiny-ImageNet, where ECN needs 14.9 times the training time of ResNet-tiny for about five points more accuracy (Appendices {{S:4.1}} to {{S:4.8}}). It is not an artifact of our implementation: one ECN training step took 12.3 (eager), 13.2 (CUDA graph) and 16.1 (CUDA graph, other memory layout) times that of ResNet-tiny, and 15.5 times on an idle GPU (140.31 against 9.03 ms); `torch.compile` could not be tested (Appendix {{S:4.29}}).

![Fig. {{F:1}}. Training time against test accuracy for dense networks (blue) and ECN (green) on CIFAR-10 and CIFAR-100 (GTX 1650, 200 epochs, one seed per point; budgets from 15 k to 129 k parameters).](docs/figures_paper/fig1_time_vs_accuracy.png){w=5.0}

Table {{T:4}}. Test accuracy, training time and energy at the common budget (GTX 1650, fp32, CIFAR-10, 200 epochs; accuracy mean ± SD over three seeds; energy of the GPU board).

{{ROWS:4}}

### 4.2. Why: training time follows activation volume

Neither launch overhead nor operation count explains the gap. CUDA graphs leave ECN's step time unchanged, and although ECN executes 7.6 times more operations per training step than ResNet-tiny, MobileNetV3-small, MobileNetV2, ShuffleNetV2 and GhostNet execute 4.7 to 8.2 times more and are much faster. Activation volume does explain it: ECN writes 5.45 million elements per 32×32 image against 0.33 million for ResNet-tiny, 16.5 times as many, with only 3.0 times the MACs. In a log–log regression over nine families, three resolutions and two GPUs, activation volume gives R² = 0.89 and 0.97, against 0.34 and 0.45 for MACs, and leave-one-family-out errors of 1.42 and 1.16 times against 2.29 and 1.85 (Fig. {{F:3}}). A kernel profile agrees: about 85 % of ECN's kernel time is spent in memory-bound categories (memory operations, depthwise convolution, element-wise operations and batch normalisation), whereas ResNet-tiny spends 69 % in dense convolution. The analysis was designed after the measurements and is exploratory; the relation is known for regular CNNs [21], and a blind prediction registered in advance has succeeded for two of two further families (one of two with MACs). The design consequence is direct: weight sharing is cheap only where each repetition writes few activations.

![Fig. {{F:3}}. Training-step time (batch 64) against MACs (left) and activation volume (right) for nine families at 32, 48 and 64 pixels on two GPUs; dashed lines: log–log fits. Blue: dense; yellow: depthwise; green: weight sharing; red open symbols: PLS-Net, not used in the fits.](docs/figures_paper/fig2_step_time_vs_volume.png){w=4.5}

### 4.3. Sharing weights where it is cheap: PLS-Net

**Against ECN at equal parameters.** Repeating the block at 8×8 instead of at full resolution removes most of the cost of sharing (Table {{T:18}}). The three variants first measured (v1, v4 and v12, 107,442 to 113,162 parameters against 108,762) need 24 to 34 times less time per training step than ECN (4.1 to 5.9 ms against 140.5 ms), 26 to 40 times less energy for 100 epochs (3.4 to 5.1 kJ against 136.2 kJ; ECN one seed), and have 5.6 to 8.7 times lower batch-1 GPU latency and 6.8 to 9.4 times lower single-thread CPU latency.

**Accuracy per training time.** On CIFAR-10, v1, v4 and v12 reach 89 % test accuracy in 0.52, 0.49 and 0.58 minutes, against 1.17 minutes for the fastest public family, RepNet, and 1.28 for ResNet-tiny (Fig. {{F:6}}). Between 0.4 and 0.8 minutes of training they are 1.5 to 1.9 points more accurate than the best public family at the same time, and with 200 epochs v1 reaches 90.73 %, 0.54 points above ResNet-tiny (95 % CI 0.39 to 0.70) in 0.60 of its time. This comparison was made after the first results and is exploratory.

**What produces the advantage.** Pre-specified controls separate two sources. The repetition itself pays at equal training time: v1 is 0.48 and 0.45 points more accurate than the same network without repetition at the 50- and 100-epoch schedules (the gain is not detectable at 200 epochs). Channel alignment, with widths that are multiples of eight, accounts for most of the speed advantage over dense networks, and v1 is still 1.23 and 1.00 points more accurate than an equally aligned dense network at equal time. The result is robust: with five new seeds v1 stays faster and more accurate than ResNet-tiny (+0.65 and +0.36 points at 50 and 200 epochs), it holds across learning rates and weight decays, and with ten seeds v1 is not less accurate than ResNet-tiny on nine of nine datasets while training in 0.53 to 0.62 of its time (Appendices {{S:4.12}} and {{S:4.20}}).

Table {{T:18}}. Cost axes on the RTX 5060 (CIFAR-10, deployed models, one session on an idle GPU). MMAC: millions of MACs; step: one training step (batch 256); operations: compute operations per step; GPU latency in fp32 eager mode / fp16 with a CUDA graph; energy of a 100-epoch run (three seeds unless noted).

{{ROWS:18}}

**Across model sizes.** {{PARAM_SHORT}}

### 4.4. Twenty datasets

The benchmark compares four PLS-Net variants and eight baselines on all twenty datasets with the same recipe and without per-dataset tuning (Table {{T:46}}; accuracy and training time of every model on every dataset are in Appendix {{S:4.23}}). With this shared recipe PLS-Net v2028 has the highest mean accuracy, 80.81 %, ahead of ECN (80.54 %), ResNet-tiny (80.17 %), RepNet (80.13 %) and ResNet-8 (79.31 %); the lead over ECN is not significant (Section 4.6). v2002 has the lowest total training time, 9.5 minutes over the twenty datasets against 10.4 for ResNet-8, 22.4 for v2028 and 332.3 for ECN, and is the fastest model on 18 of the 20 datasets. Taking accuracy and training time together, the three PLS-Net variants v2002, v2006 and v2028 form the front of non-dominated models: ECN is dominated by v2028 and ResNet-8 by v2002 (Fig. {{F:15}}; two axes only, post hoc).

Table {{T:46}}. Twenty-dataset summary (RTX 5060, recipe R0, 50 epochs): mean accuracy; total training time and geometric mean of the time relative to v2002; GPU and CPU latency, MACs and parameters from the CIFAR-10 session (descriptive).

{{ROWS:46}}

![Fig. {{F:15}}. Mean accuracy over the twenty datasets against total training time (log scale) for the twelve models. Dashed line: non-dominated front (tolerance 0.20 points and 2 %), formed by PLS-Net v2002, v2006 and v2028 (red). Two axes only; post hoc.](results/figures_pls/en/fig10_pareto_acc_waktu.png){w=4.8}

Dataset by dataset (Fig. {{F:14}}; accuracy of every model on every dataset in Tables {{T:42}} and {{T:43}} of Appendix {{S:4.23}}), with Welch intervals, v2028 is significantly ahead of the seven non-ECN baselines in 82 of 140 comparisons, tied in 58 and behind in none, which meets the claim fixed in advance (at least 126 of 140 without a loss). On the hardest added set, Tiny-ImageNet, it reaches 46.05 %, against 38.19 % for ResNet-8, 41.52 % for ResNet-tiny and 41.89 % for RepNet. Against ECN, v2028 is ahead on one, tied on 13 and behind on two of the 16 datasets with at least two ECN seeds.

{{FIG:14}}

### 4.5. Which differences are statistically supported

A family of 72 paired tests (three PLS-Net variants, eight baselines, accuracy, training time and peak training memory, twenty datasets) summarises what is supported (Fig. {{F:16}}; all p-values in Table {{T:47}} of Appendix {{S:4.24}}). Of the 72 tests, 54 have p < 0.05; PLS-Net is ahead in 46 of these and behind in eight, and after Holm's correction 36 wins and two losses remain. v2028 is more accurate than each of the seven non-ECN baselines (+0.64 to +3.61 points; five of seven after correction) but not shown to differ from ECN (+0.27 points, p = 0.71), against which it trains 13.9 times faster (geometric mean of the per-dataset time ratios, 0.072; faster on all twenty datasets and significant after Holm's correction). v2002 is significantly cheaper than all eight baselines in training time and peak memory. On CIFAR-10 the choice of the train/validation split adds almost nothing to the variance between seeds (standard deviation 0 to 0.09 against 0.15 to 0.32 points; five splits; Appendix {{S:4.31}}). This analysis is post hoc, and p-values are reported with effects and not as the basis of a claim.

![Fig. {{F:16}}. Significance map of the 72 tests (two-sided Wilcoxon over twenty datasets). Red: PLS-Net better; blue: PLS-Net worse; gray: not shown to differ. Dark: survives Holm's correction; light: nominal p < 0.05 only. Accuracy as difference in points, time and memory as ratio PLS-Net ÷ baseline.](results/figures_pls/en/fig11_mapa_significancia.png){w=5.6}

### 4.6. Does the accuracy claim survive further tests?

The lead of v2028 over ECN in Section 4.4 is small, so we tested it three more ways (protocols and predictions in the log before the data; Appendices {{S:4.27}} to {{S:4.32}}). *Design and confirmation sets.* The lead comes entirely from the eleven datasets that took no part in design selection (+0.73 points, 95 % CI −0.32 to +1.98, p = 0.413); on the nine design datasets ECN is more accurate (−0.30 points, p = 0.016), so neither network is shown to be ahead overall (Table {{T:SUR}}). The leads over the five weakest baselines are confirmed on the new datasets (+1.40 to +4.60 points, Holm p from 0.008 to 0.039); those over ResNet-tiny (+0.49) and RepNet (+0.61) are not. *Equal tuning.* All models were tuned with the same search on CIFAR-10 validation data (15 trials; 10 for ECN, which kept R0) and trained again on the twenty datasets. Tuning did not raise the baselines (mean change −0.15 points, from −0.73 to +0.25) and lowered v2028 from 80.81 % to 80.53 %, level with ECN (80.54 %; −0.02 points, 95 % CI −0.63 to +0.79, Holm p = 0.593). After tuning v2028 is more accurate than five of the seven non-ECN baselines (+1.18 to +3.78 points, Holm p < 0.001) but not shown to differ from ResNet-tiny (+0.40) or RepNet (+0.29). *Longer training.* PLS-Net trained for 200 epochs is not significantly more accurate than ECN trained for 50: v2528, built with no more parameters than ECN on any dataset, is +0.81 points (Holm p = 0.648) and v2028 +0.96 (Holm p = 0.281), and the gain rests largely on Oxford-IIIT Pets (without it +0.26 and +0.43 points). Both need 0.27 to 0.28 of the training time of ECN, on 20 of 20 datasets. ECN was not trained for 200 epochs (about 66 GPU hours), so equal epochs are not compared. The tests support a mean accuracy level with ECN at a small fraction of its training cost, not a higher one.

Table {{T:SUR}}. PLS-Net v2028 against ECN and ResNet-tiny in each analysis (mean difference in test accuracy, points; 95 % bootstrap interval in parentheses; Wilcoxon p across datasets, Holm-corrected where marked).

| Analysis | v2028 minus ECN | v2028 minus ResNet-tiny |
|---|---|---|
| Recipe R0, twenty datasets | +0.27 (−0.34 to 1.04); p = 0.709 | +0.64 (0.14 to 1.25); Holm 0.038 |
| Recipe R0, design set (9 datasets) | −0.30 (−0.48 to −0.12); p = 0.016 | +0.82 (0.27 to 1.55); Holm 0.031 |
| Recipe R0, confirmation set (11 datasets) | +0.73 (−0.32 to 1.98); p = 0.413 | +0.49 (−0.20 to 1.43); Holm 0.826 |
| Every model tuned, twenty datasets | −0.02 (−0.63 to 0.79); Holm 0.593 | +0.40 (−0.30 to 1.05); Holm 0.593 |
| PLS-Net at 200 epochs, ECN at 50, twenty datasets | +0.96 (0.09 to 2.29); Holm 0.281 | +0.55 (post hoc; both at 200 epochs) |

**Recipe and tuning of PLS-Net alone.** The final recipe (distillation, CutMix and the validation images) lifts v2028 on CIFAR-10 from 91.16 % to 92.36 %, so that it exceeds ECN trained without the recipe (+0.50 points, 95 % CI 0.08 to 0.92) in about a fifth of its training time, and tuning v2028 alone with Optuna did not improve it on new seeds (−0.16 points, 95 % CI −0.60 to 0.29); both are in Appendices {{S:4.6}} to {{S:4.8}}, {{S:4.19}} and {{S:4.25}}.

### 4.7. Resolution, hardware and inference

At 64×64 (Tiny-ImageNet, three seeds, no significance test) the speed advantage of PLS-Net over dense networks was 4.7 times in a first pilot, but the dense networks had no stride-2 stem; when ResNet-tiny and ResNet-8 get the same stem, v2028 and v2002 train in 0.89 and 0.88 of their time, and the advantage that remains is accuracy (+3.93 and +2.72 points; Appendix {{S:4.30}}). The same is seen at 32×32 on an idle GPU: one training step of PLS-Net takes 0.95 to 0.98 times that of ResNet-tiny, with 1.49 times its peak memory, whereas ECN needs 15.5 to 16.4 times the step time of each of the other models and 4.6 to 4.8 times the peak memory of PLS-Net (Appendix {{S:4.29}}). On a laptop CPU (ONNX Runtime, batch 1, one thread, fp32) ECN needs 5.57 times the latency of ResNet-tiny (2.33 against 0.418 ms); PLS-Net v2002 is faster than ResNet-tiny (ratio 0.64), v2028 is equal (0.92) and v2006 is slower (1.29). Static int8 quantisation cost at most 0.44 points of accuracy on CIFAR-10 for all eleven networks but did not make inference faster on this CPU (ratio of int8 to fp32 time 0.96 to 2.41), so here its only benefit is file size (Appendix {{S:4.33}}).

### 4.8. Conditions and limits of the findings

The findings hold under these conditions. ECN is our reconstruction and was tuned with 10 trials against 15 for the others; images are 28×28 or 32×32, with one pilot at 64×64; tuning used CIFAR-10 only and one seed per trial; most cells have three seeds and the intervals understate the total variance; the cost was measured on two consumer GPUs and two CPUs, and on one laptop CPU for the int8 tests; the speed advantage over dense networks needs a GPU with tensor cores and is largely a matter of channel alignment (it disappears on the GTX 1650); ECN is the most accurate model on 11 of the 20 datasets; PLS-Net was designed after the first results; and the tests across datasets are post hoc. The full list, with every claim that was not supported, is in Appendix {{S:5}}.

## 5. Contributions and discussion

**Contributions.** The measurements of Section 4 support five contributions.

1. **Parameters are not cost.** On two GPUs and two CPUs, our reconstruction of ECN needs 3.4 to 9.7 times more training time and 4.6 to 6.1 times more batch-1 GPU latency than dense networks of the same accuracy. ResNet-8 and MobileNetV3-small do not pay this penalty, so it belongs to the design and is not a law of efficient networks (Section 4.1).
2. **A mechanism.** Training-step time follows the volume of activations written, not multiply–accumulate operations (MACs), for the whole training step of tiny and weight-shared networks; kernel profiles place the time in memory-bound operations (Section 4.2).
3. **A design that shares weights where it is cheap.** PLS-Net repeats one block only at the lowest resolution. At equal parameters its first variants train 24 to 34 times faster per step than ECN. Across twenty datasets, v2028 has the highest mean accuracy with the shared recipe, 80.81 % against 80.54 % for ECN, and is level with ECN after equal tuning (80.53 %), while training 13.9 times faster; v2002 is the fastest to train on 18 datasets. Controls separate the effect of the repetition from that of channel alignment (Sections 4.3 to 4.6).
4. **A broad and checkable evaluation.** Twelve networks on twenty datasets under one recipe (838 runs), rules and predictions fixed before the data, a family of 72 paired tests, and a record of what failed (Sections 4.4 and 4.5 and Appendices A to F).
5. **Tests of the weak points of the findings.** The cost penalty of ECN is not an artifact of our implementation; the accuracy edge of v2028 over ECN does not survive the separation of design and confirmation datasets or equal tuning of all models, and v2028 remains more accurate than five of seven tuned non-ECN baselines; at 64×64 with an equal stem the speed advantage of PLS-Net over dense networks disappears and an accuracy advantage remains; PLS-Net trained for 200 epochs needs 0.27 to 0.28 of the training time of ECN at 50 epochs without a significant accuracy lead (Sections 4.6 and 4.7).

**Implications for design.** For tiny networks, count activations before parameters: a recursion that saves parameters by repeating a block at full resolution pays for it in time and latency. If weight sharing is used, place it at the lowest resolution, where it is cheapest, and align channel widths to the hardware, which on GPUs with tensor cores matters as much as the architecture. PLS-Net is a case study of this rule, not a claim of a new most accurate network: the rule is what the evidence supports best.

**What the evidence supports.** Parameter count does not predict the cost of weight-shared designs (pre-specified rules met), and the penalty belongs to the design, not to efficient networks in general. Training-step time follows activation volume, not MACs. PLS-Net trains much faster than ECN, on 20 of 20 datasets, at a mean accuracy that is level with that of ECN. In post hoc tests v2028 is more accurate than five of seven non-ECN baselines after equal tuning (seven with the shared recipe), v2002 is the cheapest to train and to hold in memory, and the final recipe helps networks of 219 k parameters and more. The limits of these findings, and every claim that was not supported, are set out in Appendix {{S:5}}.

## 6. Conclusion

Parameter count is a poor proxy for cost. A weight-sharing network can need an order of magnitude more training time than a dense network of equal accuracy, because it writes many more activations. Moving the shared block to the lowest resolution keeps the idea while removing most of its cost: the first PLS-Net variants train 24 to 34 times faster per step than ECN, and across twenty datasets the variants form the accuracy and training-time front: v2028 matches the mean accuracy of ECN (80.81 % against 80.54 % with a shared recipe, 80.53 % after equal tuning of all models; differences not significant) at 1/13.9 of ECN's training time, and v2002 has the lowest training time. These findings come from a protocol fixed in advance, with every run, every prediction and every failed rule on record (Section 5 and Appendices E and F).

{{DECLARATIONS}}

{{REFERENCES}}
