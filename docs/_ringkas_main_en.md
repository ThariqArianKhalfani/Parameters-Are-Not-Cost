TITLE: Parameters Are Not Cost: Where to Share Weights in Tiny Convolutional Networks, Evaluated on Twenty Datasets
AUTHORS: Thariq Arian Khalfani¹,*
AFFIL: ¹ Master's Program in Informatics Engineering (Magister Teknik Informatika), Institut Teknologi Sepuluh Nopember, Surabaya, Indonesia
CORR: * Corresponding author: [corresponding author e-mail: see the manuscript]
STATUS: Preprint, draft v2.1 (condensed), 2026-12-02. Not peer reviewed. Main text with the complete protocol and results in Appendices A to E; no experiment or number differs from the full manuscript (version 1.4).
ABSTRACT: Parameter count is the usual proxy for the efficiency of compact image classifiers, but it hides what a network costs to train and to run. In a pre-specified study of networks of about 117,000 parameters on two GPUs we show three things. First, weight sharing at full resolution is expensive: at equal accuracy, our reconstruction of the weight-sharing network ECN has 2.1 times fewer parameters than dense CNNs but needs 3.4 to 9.7 times more training time and 4.6 to 6.1 times more GPU latency. Second, training-step time follows activation volume (R² 0.89 and 0.97), not multiply–accumulate operations (0.34 and 0.45). Third, moving the repetition to the lowest resolution pays: PLS-Net, our design that shares one block only there, trains 24 to 34 times faster per step than ECN (first three variants, CIFAR-10). Across twenty datasets (838 runs, twelve networks), its variant v2028 reaches the highest mean accuracy, 80.81 %, and is more accurate than each of seven non-ECN baselines (p < 0.05; five after Holm's correction). Against ECN its accuracy is not shown to differ (+0.27 points, p = 0.71), yet it trains 13.9 times faster (geometric mean; all twenty datasets), and v2002 is the fastest to train on 18 datasets. The advantage has limits: ECN remains the most accurate model on more datasets (11 against five), PLS-Net is not faster at inference than dense baselines, v2028 needs 2.29 times the training time of ResNet-8, and its pre-specified leadership and dominance rules failed.
KEYWORDS: tiny neural networks; parameter efficiency; training cost; inference latency; weight sharing; knowledge distillation; pre-specified evaluation; multi-dataset benchmark; green AI
HIGHLIGHTS:
- Full-resolution weight sharing costs 3.4–9.7× training time at equal accuracy
- Step time follows activation volume (R² 0.89–0.97), not MACs
- Sharing only at low resolution trains 24–34× faster per step than ECN (CIFAR-10)
- v2028 is not shown to differ from ECN in accuracy, at 1/14 of the training time
- v2028 beats 7 non-ECN baselines in accuracy (5 after Holm); limits reported

## 1. Introduction

Efficient computing for vision is usually discussed in terms of parameters and floating-point operations. Weight sharing makes the gap between these proxies and real cost particularly large: a block applied three times has the parameters of one block but three times the activations. ThriftyNets [1] and ECN [2] use this to reach strong accuracy per parameter at budgets of a few thousand to a few hundred thousand parameters. What a practitioner needs to know is what those parameters cost in training time and inference latency, on the hardware at hand, compared with alternatives that were not designed around parameter count.

Evidence on proxies for cost concerns mostly inference and larger networks [3,4,20,21]. Controlled comparisons of tiny networks that include weight-shared designs, training time and energy are scarce, and many small-model papers report a single figure per model, choose the best checkpoint on the test set or copy baseline numbers from other protocols (Section 2). We therefore ask three questions: does parameter count predict cost for tiny networks; if not, why; and does moving the shared computation to where it is cheap give a better trade-off between accuracy and cost? Our contributions are the following.

1. **Parameters are not cost.** On two GPUs and two CPUs, our reconstruction of ECN needs 3.4 to 9.7 times more training time and 4.6 to 6.1 times more batch-1 GPU latency than dense networks of the same accuracy. Matched comparisons with other efficient designs show that the penalty belongs to this design and is not a law of efficient networks (Section 4.1).
2. **A mechanism.** Training-step time follows the volume of activations written, not multiply–accumulate operations (MACs), also for the whole training step of tiny and weight-shared networks, and kernel profiles locate the time in memory-bound operations (Section 4.2).
3. **A design that shares weights where it is cheap.** PLS-Net repeats one block only at the lowest resolution. At equal parameters its first variants train 24 to 34 times faster per step than ECN; across twenty datasets the mean accuracy of v2028 is not shown to differ from that of ECN (+0.27 points) at 1/13.9 of the training time; and control experiments separate the effect of the repetition from that of channel alignment (Sections 4.3 to 4.5).
4. **A broad and checkable evaluation.** Twelve networks on twenty datasets under one recipe (838 runs), rules and predictions fixed before the data, a family of 72 paired tests, and a record of what failed (Sections 4.4 to 4.6 and Appendices A to E).

## 2. Related work

**Proxies for cost.** ShuffleNet V2 [3] argues that FLOPs ignore memory access cost, parallelism and platform and recommends direct measurement. For regular CNNs scaled in width, depth and resolution, GPU runtime is strongly predicted by the number of activations and weakly by FLOPs or parameters [20,21], and no single cost indicator is reliable [22]; neither parameters nor FLOPs predict the energy of multilayer perceptrons [4]. Recent comparisons of lightweight CNNs either fine-tune pretrained models at high resolution [5] or vary only the width within a family [6]. We therefore do not present activation volume as a new explanatory variable. We test it where these works did not: for the whole training step of networks below 120 k parameters, for weight-shared recursive networks, and through a blind prediction on families whose measurement was announced in advance.

**Compact networks and weight sharing.** ResNet [7], RepVGG [8], MobileNetV2 and V3 [9,10], ShuffleNetV2 [3] and GhostNet [11] are our dense and depthwise baselines; ResNet-8 follows the CIFAR ResNet pattern and the MLPerf Tiny reference model [27]. Reusing weights across layers is an old way of cutting parameters: ShaResNet [32], recurrent residual networks with step-specific normalisation [33], the iterative refinement of late residual blocks [34], iterative and recursive reuse of modules [13,43,44,45] and, at tiny budgets, ThriftyNets [1] and ECN [2]. These works judge designs by parameters and accuracy, although ignoring the repetition of weights can mislead comparisons [46]. To our reading, none of them confines the repetition to the lowest resolution because few activations are written there, and none reports training time and energy across datasets and GPUs; a search of this size cannot show that no such study exists.

**Training speed and tuning.** Time to accuracy is the metric of DAWNBench [25] and MLPerf Training [26]; the fastest CIFAR-10 training recipes reach 94 % without a parameter limit [15], and EfficientNetV2 searches for training speed at ImageNet scale [24]. Random search [57] and the Tree-structured Parzen Estimator [56], implemented in Optuna [55], are standard tuning tools; we test tuning separately, with selection on validation data and confirmation on new seeds.

## 3. Method

### 3.1. Data

We use twenty public image-classification datasets (Table {{T:1}}). Nine were used throughout the study (CIFAR-10 and CIFAR-100, Fashion-MNIST, MNIST, KMNIST, SVHN, EuroSAT, GTSRB and BloodMNIST); eleven were added afterwards to test generality and were not used in any design selection (seven MedMNIST sets and four sets of natural images). All images are 28×28 or 32×32 pixels. Augmentation is a random crop and a horizontal flip, with the flip switched off where mirroring changes the meaning; normalisation uses training images only. Splits and preparation are given in Appendix {{S:3.1}}.

Table {{T:1}}. The twenty datasets: group (original: used throughout; MedMNIST and natural: added for the benchmark), classes, input (channels × side²), images for training, validation and test, horizontal flip, and parameter limit of the models.

{{ROWS:1}}

### 3.2. Models

All networks are compared at a common budget of at most 117,450 parameters, the size of a published ECN configuration, on ten-class data (129,060 for CIFAR-100 and 133,272 for Tiny-ImageNet in the benchmark, the sizes of ECN with 100 and 200 classes). The baselines are three dense networks (ResNet-tiny, RepNet, which merges to plain convolutions at inference, and ResNet-8), four depthwise networks (MobileNetV3-small, MobileNetV2, ShuffleNetV2 and GhostNet, rewritten for small images) and ECN, *our reconstruction*, whose structure was decoded from 108 published parameter counts and matches all of them; to our knowledge no official code exists.

**PLS-Net** (Pyramid, Late-Share; Fig. {{F:AR}}) puts the repeated computation where it writes few activations. A 3×3 stem and n₁ residual blocks work at the input resolution; one block with stride 2 and a convolution with stride 2 reduce it by four; a single residual block at the lowest resolution is then applied three times with one set of convolution weights, separate batch-normalisation parameters for each iteration and a zero-initialised last scale, followed by global average pooling and a linear classifier. One iteration at 8×8 writes a sixteenth of the activations of one iteration at 32×32 with the same number of channels. The shared block is a basic block or an inverted residual block with expansion four. Four variants are evaluated (Table {{T:2}}), all chosen using CIFAR-10 only: v1 is the first design, and v2002, v2006 and v2028 come from a random search (Appendix {{S:4.18}}); v2002 has the same configuration as an earlier variant, v4, which the search drew again.

![Fig. {{F:AR}}. PLS-Net. One residual block with a single set of convolution weights is applied three times at the lowest resolution, where each iteration writes few activations (dimensions for v2028-type designs; widths c₁, c₂, c₃ and the number of stage-1 blocks n₁ are given in Table {{T:2}}).](results/figures_pls/en/fig0_arquitetura.png){w=6.2}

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

Designs, decision rules and predictions were written to a time-stamped protocol log before the corresponding data; the log was not deposited with an external registry. Comparisons use Welch 95 % intervals; a model counts as faster with comparable accuracy only if the time ratio is at least 2.0 (lower bound 1.5) and its accuracy is at most 1.0 point lower (lower bound −1.5). Across datasets we use two-sided Wilcoxon signed-rank tests [52,47] with Holm's correction [51] over the whole family; these tests are post hoc, and "not significant" is not read as equivalence [53]. Details are in Appendix {{S:3.5}}.

## 4. Results

### 4.1. Equal parameters do not mean equal cost

Across 16 pairs of ECN and dense networks whose accuracies differ by at most 1.0 point (one seed; threshold fixed after viewing these data), the dense networks train 3.4 to 9.7 times faster (median 5.5 on CIFAR-10) and run batch-1 inference 4.6 times (CIFAR-10) to 6.1 times (CIFAR-100) faster at the median, with 2.15 times more parameters (Fig. {{F:1}}). Four of eight ECN configurations on CIFAR-10 and seven of nine on CIFAR-100 are dominated by a dense network on the plane of training time and accuracy. At the common budget with three seeds (Table {{T:4}}), ECN is the most accurate model, 1.81 points above ResNet-tiny (95 % CI 1.41 to 2.22), but it needs 11.6 times its training time and 10.9 times its energy: under the pre-specified rule this is a trade-off, as predicted. On one CPU thread ECN is 7.5 to 7.8 times slower than ResNet-tiny.

The penalty is design-specific. The dense networks are not faster to train than ResNet-8 or MobileNetV3-small (time ratios 0.70 to 0.79) nor than ShuffleNetV2 or GhostNet (0.98 to 1.21), and are 0.8 to 2.7 points more accurate than these four; their speed advantage holds against ECN and MobileNetV2 only. Where parameters are very scarce the recursion buys accuracy: at about 10 k parameters ECN is 7.5 points more accurate than ResNet-tiny, at 6.6 times its training time. On a second GPU a time-to-accuracy benchmark shows that ECN's advantage lies above 90 % on CIFAR-10 (91.35 % after 20.8 minutes, a level that no dense family reached in 200 epochs), and the cost penalty is replicated on Tiny-ImageNet, where ECN is about five points more accurate and needs 14.9 times the training time of ResNet-tiny (Appendices {{S:4.1}} to {{S:4.8}}).

![Fig. {{F:1}}. Training time against test accuracy for dense networks (blue) and ECN (green) on CIFAR-10 and CIFAR-100 (GTX 1650, 200 epochs, one seed per point; budgets from 15 k to 129 k parameters).](docs/figures_paper/fig1_time_vs_accuracy.png){w=5.6}

Table {{T:4}}. Test accuracy, training time and energy at the common budget (GTX 1650, fp32, CIFAR-10, 200 epochs; accuracy mean ± SD over three seeds; energy of the GPU board).

{{ROWS:4}}

### 4.2. Why: training time follows activation volume

Neither launch overhead nor operation count explains the gap. CUDA graphs leave ECN's step time unchanged, and although ECN executes 7.6 times more operations per training step than ResNet-tiny, MobileNetV3-small, MobileNetV2, ShuffleNetV2 and GhostNet execute 4.7 to 8.2 times more and are much faster. Activation volume does explain it: ECN writes 5.45 million elements per 32×32 image against 0.33 million for ResNet-tiny, 16.5 times as many, with only 3.0 times the MACs. In a log–log regression over nine families, three resolutions and two GPUs, activation volume gives R² = 0.89 and 0.97, against 0.34 and 0.45 for MACs, and leave-one-family-out errors of 1.42 and 1.16 times against 2.29 and 1.85 (Fig. {{F:3}}). A kernel profile agrees: about 85 % of ECN's kernel time is spent in memory-bound categories (memory operations, depthwise convolution, element-wise operations and batch normalisation), whereas ResNet-tiny spends 69 % in dense convolution. The analysis was designed after the measurements and is exploratory; the relation is known for regular CNNs [21], and a blind prediction registered in advance has succeeded for two of two further families (one of two with MACs). The design consequence is direct: weight sharing is cheap only where each repetition writes few activations.

![Fig. {{F:3}}. Training-step time (batch 64) against MACs (left) and activation volume (right) for nine families at 32, 48 and 64 pixels on two GPUs; dashed lines: log–log fits. Blue: dense; yellow: depthwise; green: weight sharing; red open symbols: PLS-Net, not used in the fits.](docs/figures_paper/fig2_step_time_vs_volume.png){w=5.0}

### 4.3. Sharing weights where it is cheap: PLS-Net

**Against ECN at equal parameters.** Repeating the block at 8×8 instead of at full resolution removes most of the cost of sharing (Table {{T:18}}). The three variants first measured (v1, v4 and v12, 107,442 to 113,162 parameters against 108,762) need 24 to 34 times less time per training step than ECN (4.1 to 5.9 ms against 140.5 ms), 26 to 40 times less energy for 100 epochs (3.4 to 5.1 kJ against 136.2 kJ; ECN one seed), and have 5.6 to 8.7 times lower batch-1 GPU latency and 6.8 to 9.4 times lower single-thread CPU latency.

**Accuracy per training time.** On CIFAR-10, v1, v4 and v12 reach 89 % test accuracy in 0.52, 0.49 and 0.58 minutes, against 1.17 minutes for the fastest public family, RepNet, and 1.28 for ResNet-tiny (Fig. {{F:6}}). Between 0.4 and 0.8 minutes of training they are 1.5 to 1.9 points more accurate than the best public family at the same time, and with 200 epochs v1 reaches 90.73 %, 0.54 points above ResNet-tiny (95 % CI 0.39 to 0.70) in 0.60 of its time. This comparison was made after the first results and is exploratory.

**What produces the advantage.** Pre-specified controls separate two sources. The repetition itself pays at equal training time: v1 is 0.48 and 0.45 points more accurate than the same network without repetition at the 50- and 100-epoch schedules, although the gain is not detectable at 200 epochs on CIFAR-10. Most of the speed advantage over dense networks, however, is channel alignment: an aligned dense network trains in 0.50 of the time of ResNet-tiny, widths that are multiples of eight are much faster per activation, and v1 is still 1.23 and 1.00 points more accurate than that aligned network at equal time. With five new seeds v1 stays faster and more accurate than ResNet-tiny (+0.65 and +0.36 points at 50 and 200 epochs), the result is robust to the learning rate and weight decay, and with ten seeds v1 is not less accurate than ResNet-tiny on nine of nine datasets while training in 0.53 to 0.62 of its time. The speed advantage over dense networks depends on the hardware: on the GTX 1650, which has no tensor cores, it disappears (ratio 1.00), while v1 remains 11.7 times faster than ECN and 1.57 points less accurate (Appendices {{S:4.12}} and {{S:4.20}}).

Table {{T:18}}. Cost axes on the RTX 5060 (CIFAR-10, deployed models, one session on an idle GPU). MMAC: millions of MACs; step: one training step (batch 256); operations: compute operations per step; GPU latency in fp32 eager mode / fp16 with a CUDA graph; energy of a 100-epoch run (three seeds unless noted).

{{ROWS:18}}

![Fig. {{F:6}}. Test accuracy against training time on CIFAR-10 (RTX 5060; 25, 50, 100 and 200 epochs; mean ± SD over three seeds, ECN one seed). PLS-Net variants in red; dashed black line: non-dominated front of the means; open symbols: control networks. Post hoc and exploratory.](docs/figures_paper/fig6_accuracy_per_time.png){w=5.3}

**Across model sizes.** {{PARAM_TXT}}

{{FIG:9}}

### 4.4. Twenty datasets

The benchmark compares four PLS-Net variants and eight baselines on all twenty datasets with the same recipe and without per-dataset tuning (Table {{T:46}}; accuracy and training time of every model on every dataset are in Appendix {{S:4.23}}). PLS-Net v2028 has the highest mean accuracy, 80.81 %, ahead of ECN (80.54 %), ResNet-tiny (80.17 %), RepNet (80.13 %) and ResNet-8 (79.31 %). v2002 has the lowest total training time, 9.5 minutes over the twenty datasets against 10.4 for ResNet-8, 22.4 for v2028 and 332.3 for ECN, and is the fastest model on 18 of the 20 datasets. Taking accuracy and training time together, the three PLS-Net variants v2002, v2006 and v2028 form the front of non-dominated models: ECN is dominated by v2028 and ResNet-8 by v2002 (Fig. {{F:15}}; two axes only, post hoc).

Table {{T:46}}. Twenty-dataset summary (RTX 5060, recipe R0, 50 epochs): mean accuracy; total training time and geometric mean of the time relative to v2002; GPU and CPU latency, MACs and parameters from the CIFAR-10 session (descriptive).

{{ROWS:46}}

![Fig. {{F:15}}. Mean accuracy over the twenty datasets against total training time (log scale) for the twelve models. Dashed line: non-dominated front (tolerance 0.20 points and 2 %), formed by PLS-Net v2002, v2006 and v2028 (red). Two axes only; post hoc.](results/figures_pls/en/fig10_pareto_acc_waktu.png){w=5.3}

Dataset by dataset (Table {{T:SEL}}, Fig. {{F:14}}), with Welch intervals, v2028 is significantly ahead of the seven non-ECN baselines in 82 of 140 comparisons, tied in 58 and behind in none, which meets the claim fixed in advance (at least 126 of 140 without a loss). On the hardest added set, Tiny-ImageNet, it reaches 46.05 %, against 38.19 % for ResNet-8, 41.52 % for ResNet-tiny and 41.89 % for RepNet (ECN 47.91 %, one seed). Against ECN the picture is balanced: v2028 is ahead on one, tied on 13 and behind on two of the 16 datasets with at least two ECN seeds, ECN is the most accurate model on 11 datasets and v2028 on five, and the mean advantage of v2028 depends on RetinaMNIST and Oxford-IIIT Pets (without them it is −0.17 points). The two other claims fixed in advance failed: a PLS-Net design leads the mean rank over five axes (v2002: 3.23 against 4.00 for ResNet-8, margin 0.77; Table {{T:45}}) but not over four axes without memory (margin −0.125), and no variant dominates more than one other model on seven axes.

Table {{T:SEL}}. Test accuracy (%) on the twenty datasets for the two PLS-Net variants discussed most and four baselines (mean ± SD over the seeds; * one seed; 50 epochs, recipe R0, RTX 5060). Bold: the highest mean of all twelve networks on that dataset; the other six networks are in Tables {{T:42}} and {{T:43}} of Appendix {{S:4.23}}.

{{ROWS:SEL}}

{{FIG:14}}

{{TAB:45}}

### 4.5. Which differences are statistically supported

A family of 72 paired tests (three PLS-Net variants, eight baselines, accuracy, training time and peak training memory, twenty datasets) summarises what is supported (Fig. {{F:16}}; all p-values in Table {{T:47}} of Appendix {{S:4.24}}). Of the 72 tests, 54 have p < 0.05; PLS-Net is ahead in 46 of these and behind in eight, and after Holm's correction 36 wins and two losses remain. v2028 is more accurate than each of the seven non-ECN baselines (+0.64 to +3.61 points; five of seven after correction) but not shown to differ from ECN (+0.27 points, p = 0.71), against which it trains 13.9 times faster (geometric mean of the per-dataset time ratios, 0.072; faster on all twenty datasets and significant after Holm's correction). v2002 is significantly cheaper than all eight baselines in training time and peak memory, at the price of lower accuracy than ECN (−0.69 points, p = 0.014). The two losses that survive correction are training time against ResNet-8 (v2028 needs 2.29 times and v2006 1.80 times as long). No variant is significantly ahead of all baselines in both accuracy and training time. Latency, MACs and parameters have one value per model and cannot be tested this way; on them PLS-Net does not win. This analysis is post hoc, and p-values are reported with effects and not as the basis of a claim.

![Fig. {{F:16}}. Significance map of the 72 tests (two-sided Wilcoxon over twenty datasets). Red: PLS-Net better; blue: PLS-Net worse; gray: not shown to differ. Dark: survives Holm's correction; light: nominal p < 0.05 only. Accuracy as difference in points, time and memory as ratio PLS-Net ÷ baseline.](results/figures_pls/en/fig11_mapa_significancia.png){w=6.2}

### 4.6. Training recipe and automatic tuning

The final recipe gives large networks substantially more accuracy: on CIFAR-100 it raises ECN with 445 k parameters from 73.22 % to 77.48 %, level with its ResNet-18 teacher, and ResNet-tiny with 582 k parameters from 71.54 % to 74.97 %; ECN with 219 k parameters reaches 75.25 ± 0.68 % against a published 73.70 % (the pre-specified rule is met, across protocols). On CIFAR-10 (Table {{T:38}}, Fig. {{F:10}}) it lifts v2028 from 91.16 % to 92.36 %, and by 0.86 points on the same training data, so that v2028 exceeds ECN trained without the recipe (+0.50 points, 95 % CI 0.08 to 0.92) in about a fifth of its training time, while remaining below ECN trained with the same recipe (one seed). The recipe lowers the accuracy of small networks (5 k to 128 k parameters on CIFAR, and on Tiny-ImageNet), a negative result we report in full (Appendices {{S:4.6}} to {{S:4.8}} and {{S:4.19}}). Tuning five training hyperparameters of v2028 with Optuna (31 trials, selection on validation data) did not improve it on new seeds (−0.16 points, 95 % CI −0.60 to 0.29), so the shared recipe was not shown to be suboptimal for it (Appendix {{S:4.25}}).

{{TAB:38}}

{{FIG:10}}

## 5. Discussion and limitations

**Implications for design.** For tiny networks, count activations before parameters: a recursion that saves parameters by repeating a block at full resolution pays for it in time and latency. If weight sharing is used, place it at the lowest resolution, where it is cheapest, and align channel widths to the hardware, which on GPUs with tensor cores matters as much as the architecture. Table {{T:CL}} states what the evidence supports and what it does not.

Table {{T:CL}}. Claims, evidence and status (details in Appendix {{S:5}}).

| Claim | Evidence | Status |
|---|---|---|
| Parameter count does not predict the cost of weight-shared designs | 3.4–9.7× training time and 4.6–6.1× GPU latency at equal accuracy | Supported (pre-specified rules) |
| The penalty is design-specific | ResNet-8 and MobileNetV3-small do not pay it | Supported (descriptive) |
| Step time follows activation volume, not MACs | R² 0.89 and 0.97 against 0.34 and 0.45 | Supported (exploratory) |
| PLS-Net trains much faster than ECN | 24–34× per step; faster on 20 of 20 datasets | Supported (design post hoc) |
| v2028 is more accurate than seven non-ECN baselines | +0.64 to +3.61 points; no loss in 140 comparisons | Supported (post hoc tests) |
| v2002 is the cheapest to train and to hold in memory | lower than all eight baselines; 6 % over ResNet-8 in time | Supported (small margin over ResNet-8) |
| The recipe helps networks of 219 k parameters and more | CIFAR-100, ECN and ResNet-tiny | Supported (one family per size) |
| v2028 is more accurate than ECN | +0.27 points, p = 0.71; ECN best on 11 datasets, v2028 on 5 | Not supported |
| v2028 is cheap to train | 2.29× the time of ResNet-8 | Not supported |
| PLS-Net leads the rankings or dominates other networks | five axes yes, four axes no; dominates at most one model | Not supported |
| PLS-Net is faster at inference | slower than ResNet-tiny, RepNet and ResNet-8 | Not supported |
| A design inside the cost box of ResNet-8 beats it | none of 64 designs at 200 epochs | Not supported |
| Automatic tuning improves v2028 | −0.16 points on new seeds | Not supported |

**Limitations.** PLS-Net was designed after the first results and is exploratory; its variants were chosen on CIFAR-10. Images are 28×28 or 32×32, and there is no ImageNet-scale or edge-device test. Cost was measured on two consumer GPUs and two CPUs, and the speed advantage over dense networks is specific to the GPU with tensor cores. ECN is our reconstruction. Most cells have three seeds (one for ECN on four datasets), only the training seed varies, so the intervals understate the total variance [54], the tests across datasets are post hoc, and training times of a few seconds on the smallest datasets are noisy. Baselines share one recipe and were not tuned individually. Of the 120 predictions scored in the later stages of the project, 54 were met (Appendix {{S:4.26}}).

## 6. Conclusion

Parameter count is a poor proxy for cost. A weight-sharing network can need an order of magnitude more training time than a dense network of equal accuracy, because it writes many more activations. Moving the shared block to the lowest resolution keeps the idea while removing most of its cost: the first PLS-Net variants train 24 to 34 times faster per step than ECN, and across twenty datasets the variants form the accuracy and training-time front: v2028 has the highest mean accuracy, not shown to differ from that of ECN (+0.27 points) while taking 1/13.9 of its training time, and v2002 has the lowest training time. It is not a single dominant network, since ECN remains more often the most accurate, dense networks remain faster at inference, and ResNet-8 is cheaper to train than v2028. These findings come from a protocol fixed in advance in which failed predictions are part of the record.

{{DECLARATIONS}}

{{REFERENCES}}
