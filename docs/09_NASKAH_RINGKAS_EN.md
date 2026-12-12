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

The gap is large and easy to measure. ResNet-tiny (109,260 parameters) and our reconstruction of ECN (108,762 parameters) have the same size. On the same GPU, ECN is 1.81 points more accurate, yet it needs 11.6 times the training time and 10.9 times the energy (GTX 1650, CIFAR-10, 200 epochs; Table 4). Parameter count predicted neither cost.

Evidence on proxies for cost concerns mostly inference and larger networks [3–6]; controlled comparisons of tiny networks that include weight-shared designs, training time and energy are scarce, and many small-model papers report a single figure per model, choose the best checkpoint on the test set or copy baseline numbers from other protocols (Section 2). This raises three questions: does parameter count predict cost for tiny networks; if not, why; and does placing the shared computation where it is cheap give a better trade-off between accuracy and cost? Section 3 describes the networks and the protocol, Section 4 answers these questions with measurements, and Section 5 states the contributions that those measurements support.

## 2. Related work

**Proxies for cost.** ShuffleNet V2 [3] argues that FLOPs ignore memory access cost, parallelism and platform and recommends direct measurement. For regular CNNs scaled in width, depth and resolution, GPU runtime is strongly predicted by the number of activations and weakly by FLOPs or parameters [5,6], and no single cost indicator is reliable [7]; neither parameters nor FLOPs predict the energy of multilayer perceptrons [4]. Recent comparisons of lightweight CNNs either fine-tune pretrained models at high resolution [8] or vary only the width within a family [9]. We therefore do not present activation volume as a new explanatory variable. We test it where these works did not: for the whole training step of networks below 120 k parameters, for weight-shared recursive networks, and through a blind prediction on families whose measurement was announced in advance.

**Compact networks and weight sharing.** ResNet [10], RepVGG [11], MobileNetV2 and V3 [12,13], ShuffleNetV2 [3] and GhostNet [14] are our dense and depthwise baselines; ResNet-8 follows the CIFAR ResNet pattern and the MLPerf Tiny reference model [15]. Reusing weights across layers is an old way of cutting parameters: ShaResNet [16], recurrent residual networks with step-specific normalisation [17], the iterative refinement of late residual blocks [18], iterative and recursive reuse of modules [19–22] and, at tiny budgets, ThriftyNets [1] and ECN [2]. These works judge designs by parameters and accuracy, although ignoring the repetition of weights can mislead comparisons [23]. To our reading, none of them confines the repetition to the lowest resolution because few activations are written there, and none reports training time and energy across datasets and GPUs; a search of this size cannot show that no such study exists.

**Training speed and tuning.** Time to accuracy is the metric of DAWNBench [24] and MLPerf Training [25]; the fastest CIFAR-10 training recipes reach 94 % without a parameter limit [26], and EfficientNetV2 searches for training speed at ImageNet scale [27]. Random search [28] and the Tree-structured Parzen Estimator [29], implemented in Optuna [30], are standard tuning tools; we test tuning separately, with selection on validation data and confirmation on new seeds.

Table 1 places this study among these lines of work. Its columns are five research questions: the three questions of Section 1 and two about the strength of the evidence. RQ1: does parameter count predict training and inference cost for tiny networks, and is a gap a property of weight sharing in general or of particular designs? RQ2: does activation volume explain that cost? RQ3: where in the network should shared weights be placed? RQ4: are the differences supported across twenty datasets under rules fixed in advance? RQ5: do a training recipe or automatic tuning change the picture?

Table 1. Scientific question coverage and positioning of the present study.

| Line of work | RQ1: cost vs parameters | RQ2: mechanism | RQ3: where to share | RQ4: twenty datasets, rules in advance | RQ5: recipe and tuning |
|---|---|---|---|---|---|
| Tiny weight-shared and recursive networks [1,2,16–23] | ◐ | – | ◐ | – | – |
| Cost proxies beyond FLOPs and parameters [3,5–7] | ✓ | ✓ | – | ◐ | – |
| Energy of deep neural networks [4] | ◐ | – | – | – | – |
| Comparisons of lightweight CNNs [8,9] | ◐ | – | – | ◐ | ◐ |
| Efficient dense and depthwise designs [11–14,27] | ◐ | – | – | ◐ | – |
| Benchmarks of training or inference speed [15,24–26] | ◐ | – | – | ◐ | ◐ |
| Distillation and augmentation for small networks [31–34] | – | – | – | – | ✓ |
| Hyper-parameter tuning [28–30] | – | – | – | – | ✓ |
| Statistics for multi-dataset comparisons [35–37] | – | – | – | ✓ | – |
| **Present study** | **✓** | **✓** | **✓** | **✓** | **✓** |

*Notes:* ✓ the cited evidence addresses the question within its own domain and setting; ◐ it provides partial evidence; – the question is left unmeasured. Symbols represent coverage of questions, not novelty, and a count of check marks is not a measure of contribution. The marks are our reading of the cited works.

## 3. Method

### 3.1. Data

We use twenty public image-classification datasets (Table 2). Nine were used throughout the study (the design set: CIFAR-10 and CIFAR-100, Fashion-MNIST, MNIST, KMNIST, SVHN, EuroSAT, GTSRB and BloodMNIST); eleven were added afterwards to test generality and were not used in any design selection (the confirmation set: seven MedMNIST sets and four sets of natural images). All images are 28×28 or 32×32 pixels. Augmentation is a random crop and a horizontal flip, with the flip switched off where mirroring changes the meaning; normalisation uses training images only. Splits and preparation are given in Appendix A.1.

Table 2. The twenty datasets: group (original: used throughout; MedMNIST and natural: added for the benchmark), classes, input (channels × side²), images for training, validation and test, horizontal flip, and parameter limit of the models.

| Dataset | Group | Classes | Input | Train | Val. | Test | Flip | Limit |
|---|---|---|---|---|---|---|---|---|
| CIFAR-10 [38] | original | 10 | 3×32² | 45,000 | 5,000 | 10,000 | yes | 117,450 |
| CIFAR-100 [38] | original | 100 | 3×32² | 45,000 | 5,000 | 10,000 | yes | 129,060 |
| Fashion-MNIST [39] | original | 10 | 1×28² | 54,000 | 6,000 | 10,000 | yes | 117,450 |
| MNIST [40] | original | 10 | 1×28² | 54,000 | 6,000 | 10,000 | no | 117,450 |
| KMNIST [41] | original | 10 | 1×28² | 54,000 | 6,000 | 10,000 | no | 117,450 |
| SVHN [42] | original | 10 | 3×32² | 66,257 | 7,000 | 26,032 | no | 117,450 |
| EuroSAT [43] | original | 10 | 3×32² | 19,440 | 2,160 | 5,400 | yes | 117,450 |
| GTSRB [44] | original | 43 | 3×32² | 23,976 | 2,664 | 12,630 | no | 117,450 |
| BloodMNIST [45,46] | original | 8 | 3×28² | 11,959 | 1,712 | 3,421 | yes | 117,450 |
| RetinaMNIST [45] | MedMNIST | 5 | 3×28² | 1,080 | 120 | 400 | yes | 117,450 |
| DermaMNIST [45] | MedMNIST | 7 | 3×28² | 7,007 | 1,003 | 2,005 | yes | 117,450 |
| OrganCMNIST [45] | MedMNIST | 11 | 1×28² | 12,975 | 2,392 | 8,216 | no | 117,450 |
| OrganSMNIST [45] | MedMNIST | 11 | 1×28² | 13,932 | 2,452 | 8,827 | no | 117,450 |
| OCTMNIST [45] | MedMNIST | 4 | 1×28² | 97,477 | 10,832 | 1,000 | yes | 117,450 |
| PathMNIST [45] | MedMNIST | 9 | 3×28² | 89,996 | 10,004 | 7,180 | yes | 117,450 |
| TissueMNIST [45] | MedMNIST | 8 | 1×28² | 165,466 | 23,640 | 47,280 | yes | 117,450 |
| Oxford-IIIT Pets [47] | natural | 37 | 3×32² | 3,312 | 368 | 3,669 | yes | 117,450 |
| STL-10 [48] | natural | 10 | 3×32² | 4,500 | 500 | 8,000 | yes | 117,450 |
| Imagenette [49] | natural | 10 | 3×32² | 8,522 | 947 | 3,925 | yes | 117,450 |
| Tiny-ImageNet [50] | natural | 200 | 3×32² | 90,000 | 10,000 | 10,000 | yes | 133,272 |

### 3.2. Models

All networks are compared at a common budget of at most 117,450 parameters, the size of a published ECN configuration, on ten-class data (129,060 for CIFAR-100 and 133,272 for Tiny-ImageNet in the benchmark, the sizes of ECN with 100 and 200 classes). The baselines are three dense networks (ResNet-tiny, RepNet, which merges to plain convolutions at inference, and ResNet-8), four depthwise networks (MobileNetV3-small, MobileNetV2, ShuffleNetV2 and GhostNet, rewritten for small images) and ECN, *our reconstruction*, whose structure was decoded from 108 published parameter counts and matches all of them; to our knowledge no official code exists.

**PLS-Net** (Pyramid, Late-Share; Fig. 1) puts the repeated computation where it writes few activations. A 3×3 stem and n₁ residual blocks work at the input resolution; one block with stride 2 and a convolution with stride 2 reduce it by four; a single residual block at the lowest resolution is then applied three times with one set of convolution weights, separate batch-normalisation parameters for each iteration and a zero-initialised last scale, followed by global average pooling and a linear classifier. One iteration at 8×8 writes a sixteenth of the activations of one iteration at 32×32 with the same number of channels. The shared block is a basic block or an inverted residual block with expansion four. Four variants are evaluated (Table 3), all chosen using CIFAR-10 only: v1 is the first design, and v2002, v2006 and v2028 come from a random search (Appendix D.9); v2002 has the same configuration as an earlier variant, v4, which the search drew again.

![Fig. 1. PLS-Net. One residual block with a single set of convolution weights is applied three times at the lowest resolution, where each iteration writes few activations (dimensions for v2028-type designs; widths c₁, c₂, c₃ and the number of stage-1 blocks n₁ are given in Table 3).](results/figures_pls/en/fig0_arquitetura.png){w=5.6}

Table 3. Models at the common budget (CIFAR-10 shape). MACs and activation volume are per 32×32 image; widths of the PLS-Net variants as c₁/c₂/c₃ and n₁.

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

All models share recipe R0: SGD with Nesterov momentum 0.9, learning rate 0.4, weight decay 5·10⁻⁴, batch 256, a warm-up over 15 % of the steps followed by cosine decay, and the weights of the last epoch. The learning rate and weight decay were chosen once, on ResNet-tiny, before PLS-Net existed, so they were not tuned for it. The CIFAR studies use 200 epochs and the twenty-dataset benchmark 50 epochs. A final recipe adds distillation from a ResNet-18 teacher [32,34], CutMix [33] and the validation images.

Cost is measured on two GPU groups that are never mixed, a GTX 1650 (fp32) and an RTX 5060 Laptop (bf16), both with CUDA graphs. Training time is taken only from runs executed alone on an idle GPU, latency at batch size 1, and energy from the board power sampled during the run. *Activation volume* is the number of elements written by all non-view operations of one forward pass per image (Appendix A.4).

### 3.4. Pre-specification and statistics

Designs, decision rules and predictions were written to a time-stamped protocol log before the corresponding data; the log was not deposited with an external registry. Comparisons use Welch 95 % intervals; a model counts as faster with comparable accuracy only if the time ratio is at least 2.0 (lower bound 1.5) and its accuracy is at most 1.0 point lower (lower bound −1.5). Across datasets we use two-sided Wilcoxon signed-rank tests [35,51] with Holm's correction [36] over the whole family; these tests are post hoc, and "not significant" is not read as equivalence [52]. The tests of Sections 4.6 and 4.7 were written to the log on 9 to 12 December, before their data, except the 200-epoch comparison, which was added after the accuracy edge over ECN had been seen to be small; the analysis of the design and confirmation sets re-analyses data that had already been seen and is not a blind test. Details are in Appendix A.5.

## 4. Results

### 4.1. Equal parameters do not mean equal cost

Across 16 pairs of ECN and dense networks whose accuracies differ by at most 1.0 point (one seed; threshold fixed after viewing these data), the dense networks train 3.4 to 9.7 times faster (median 5.5 on CIFAR-10) and run batch-1 inference 4.6 times (CIFAR-10) to 6.1 times (CIFAR-100) faster at the median, with 2.15 times more parameters (Fig. 2). Four of eight ECN configurations on CIFAR-10 and seven of nine on CIFAR-100 are dominated by a dense network on the plane of training time and accuracy. At the common budget with three seeds (Table 4), ECN is the most accurate model, 1.81 points above ResNet-tiny (95 % CI 1.41 to 2.22), but it needs 11.6 times its training time and 10.9 times its energy: under the pre-specified rule this is a trade-off, as predicted. On one CPU thread ECN is 7.5 to 7.8 times slower than ResNet-tiny.

The penalty is design-specific. The dense networks are not faster to train than ResNet-8 or MobileNetV3-small (time ratios 0.70 to 0.79) nor than ShuffleNetV2 or GhostNet (0.98 to 1.21), and are 0.8 to 2.7 points more accurate than these four; their speed advantage holds against ECN and MobileNetV2 only. The cost penalty is replicated on a second GPU and on Tiny-ImageNet, where ECN needs 14.9 times the training time of ResNet-tiny for about five points more accuracy (Appendices B.1 to C.3). It is not an artifact of our implementation: one ECN training step took 12.3 (eager), 13.2 (CUDA graph) and 16.1 (CUDA graph, other memory layout) times that of ResNet-tiny, and 15.5 times on an idle GPU (140.31 against 9.03 ms); `torch.compile` could not be tested (Appendix F.3).

![Fig. 2. Training time against test accuracy for dense networks (blue) and ECN (green) on CIFAR-10 and CIFAR-100 (GTX 1650, 200 epochs, one seed per point; budgets from 15 k to 129 k parameters).](docs/figures_paper/fig1_time_vs_accuracy.png){w=5.0}

Table 4. Test accuracy, training time and energy at the common budget (GTX 1650, fp32, CIFAR-10, 200 epochs; accuracy mean ± SD over three seeds; energy of the GPU board).

| Model | Parameters | Test accuracy (%) | Training time (min) | Energy (kJ) |
|---|---|---|---|---|
| ResNet-tiny | 109,260 | 90.20 ± 0.18 | 20.0 | 89 |
| RepNet | 113,230 | 90.29 ± 0.26 | 22.1 | 99 |
| ResNet-8 | 75,050 | 89.22 ± 0.34 | 15.6 | 70 |
| MobileNetV3-small (0.2×) | 87,274 | 87.59 ± 0.32 | 15.8 | 71 |
| ECN (block 5, 32 ch., 7/8) | 108,762 | 92.01 ± 0.06 | 231.9 | 975 |
| MobileNetV2 (0.21×) | 116,074 | 90.63 ± 0.10 | 49.4 | 221 |
| ShuffleNetV2 (0.29×) | 115,420 | 89.35 ± 0.17 | 21.8 | 98 |
| GhostNet (0.16×) | 112,486 | 87.86 ± 0.33 | 24.1 | 107 |

### 4.2. Why: training time follows activation volume

Neither launch overhead nor operation count explains the gap. CUDA graphs leave ECN's step time unchanged, and although ECN executes 7.6 times more operations per training step than ResNet-tiny, MobileNetV3-small, MobileNetV2, ShuffleNetV2 and GhostNet execute 4.7 to 8.2 times more and are much faster. Activation volume does explain it: ECN writes 5.45 million elements per 32×32 image against 0.33 million for ResNet-tiny, 16.5 times as many, with only 3.0 times the MACs. In a log–log regression over nine families, three resolutions and two GPUs, activation volume gives R² = 0.89 and 0.97, against 0.34 and 0.45 for MACs, and leave-one-family-out errors of 1.42 and 1.16 times against 2.29 and 1.85 (Fig. 3). A kernel profile agrees: about 85 % of ECN's kernel time is spent in memory-bound categories (memory operations, depthwise convolution, element-wise operations and batch normalisation), whereas ResNet-tiny spends 69 % in dense convolution. The analysis was designed after the measurements and is exploratory; the relation is known for regular CNNs [6], and a blind prediction registered in advance has succeeded for two of two further families (one of two with MACs). The design consequence is direct: weight sharing is cheap only where each repetition writes few activations.

![Fig. 3. Training-step time (batch 64) against MACs (left) and activation volume (right) for nine families at 32, 48 and 64 pixels on two GPUs; dashed lines: log–log fits. Blue: dense; yellow: depthwise; green: weight sharing; red open symbols: PLS-Net, not used in the fits.](docs/figures_paper/fig2_step_time_vs_volume.png){w=4.5}

### 4.3. Sharing weights where it is cheap: PLS-Net

**Against ECN at equal parameters.** Repeating the block at 8×8 instead of at full resolution removes most of the cost of sharing (Table 5). The three variants first measured (v1, v4 and v12, 107,442 to 113,162 parameters against 108,762) need 24 to 34 times less time per training step than ECN (4.1 to 5.9 ms against 140.5 ms), 26 to 40 times less energy for 100 epochs (3.4 to 5.1 kJ against 136.2 kJ; ECN one seed), and have 5.6 to 8.7 times lower batch-1 GPU latency and 6.8 to 9.4 times lower single-thread CPU latency.

**Accuracy per training time.** On CIFAR-10, v1, v4 and v12 reach 89 % test accuracy in 0.52, 0.49 and 0.58 minutes, against 1.17 minutes for the fastest public family, RepNet, and 1.28 for ResNet-tiny (Fig. A4). Between 0.4 and 0.8 minutes of training they are 1.5 to 1.9 points more accurate than the best public family at the same time, and with 200 epochs v1 reaches 90.73 %, 0.54 points above ResNet-tiny (95 % CI 0.39 to 0.70) in 0.60 of its time. This comparison was made after the first results and is exploratory.

**What produces the advantage.** Pre-specified controls separate two sources. The repetition itself pays at equal training time: v1 is 0.48 and 0.45 points more accurate than the same network without repetition at the 50- and 100-epoch schedules (the gain is not detectable at 200 epochs). Channel alignment, with widths that are multiples of eight, accounts for most of the speed advantage over dense networks, and v1 is still 1.23 and 1.00 points more accurate than an equally aligned dense network at equal time. The result is robust: with five new seeds v1 stays faster and more accurate than ResNet-tiny (+0.65 and +0.36 points at 50 and 200 epochs), it holds across learning rates and weight decays, and with ten seeds v1 is not less accurate than ResNet-tiny on nine of nine datasets while training in 0.53 to 0.62 of its time (Appendices D.3 and D.11).

Table 5. Cost axes on the RTX 5060 (CIFAR-10, deployed models, one session on an idle GPU). MMAC: millions of MACs; step: one training step (batch 256); operations: compute operations per step; GPU latency in fp32 eager mode / fp16 with a CUDA graph; energy of a 100-epoch run (three seeds unless noted).

| Model | Parameters | MMAC | Step (ms) | Operations | Latency on GPU, fp32 eager / fp16 graph (ms) | Latency on CPU, one thread (ms) | Energy of 100 epochs (kJ) |
|---|---|---|---|---|---|---|---|
| ResNet-tiny | 109,260 | 17.5 | 11.1 | 121 | 1.02 / 0.14 | 1.05 | 8.8 ± 0.0 |
| RepNet | 113,230 | 15.3 | 9.5 | 167 | 0.68 / 0.09 | 0.71 | 8.8 ± 0.0 |
| ECN (one seed for energy) | 108,762 | 52.8 | 140.5 | 915 | 10.48 / 0.88 | 9.42 | 136.2 (n = 1) |
| PLS-Net v1 | 113,162 | 24.2 | 5.9 | 163 | 1.86 / 0.13 | 1.31 | 5.1 ± 0.0 |
| PLS-Net v2 (no repetition) | 112,650 | 14.7 | 5.4 | 123 | 0.84 / 0.10 | 0.92 | 4.2 ± 0.1 |
| PLS-Net v4 | 108,522 | 19.4 | 4.1 | 141 | 1.20 / 0.14 | 1.00 | 3.4 ± 0.0 |
| PLS-Net v12 | 107,442 | 25.4 | 5.2 | 183 | 1.67 / 0.17 | 1.38 | 4.7 ± 0.0 |
| Aligned ResNet (16, 32, 80) | 103,770 | 14.2 | 5.5 | 121 | 1.19 / 0.07 | 0.80 | 4.4 ± 0.0 |

**Across model sizes.** At 10 k, 15 k and 117 k parameters the best PLS-Net variant is 0.8 to 2.7 points more accurate than ResNet-tiny and RepNet (means of three seeds) at about their training time, and at the four sizes tested its training time is 16.0 to 20.4 times shorter than that of ECN (indicative at 5 k to 15 k; Appendices D.8 and D.9).

### 4.4. Twenty datasets

The benchmark compares four PLS-Net variants and eight baselines on all twenty datasets with the same recipe and without per-dataset tuning (Table 6; accuracy and training time of every model on every dataset are in Appendix E.2). With this shared recipe PLS-Net v2028 has the highest mean accuracy, 80.81 %, ahead of ECN (80.54 %), ResNet-tiny (80.17 %), RepNet (80.13 %) and ResNet-8 (79.31 %); the lead over ECN is not significant (Section 4.6). v2002 has the lowest total training time, 9.5 minutes over the twenty datasets against 10.4 for ResNet-8, 22.4 for v2028 and 332.3 for ECN, and is the fastest model on 18 of the 20 datasets. Taking accuracy and training time together, the three PLS-Net variants v2002, v2006 and v2028 form the front of non-dominated models: ECN is dominated by v2028 and ResNet-8 by v2002 (Fig. 4; two axes only, post hoc).

Table 6. Twenty-dataset summary (RTX 5060, recipe R0, 50 epochs): mean accuracy; total training time and geometric mean of the time relative to v2002; GPU and CPU latency, MACs and parameters from the CIFAR-10 session (descriptive).

| Model | Mean accuracy (%) | Total training time (min) | Training time relative to v2002 (geometric mean) | GPU latency (ms) | CPU latency (ms) | MACs (M) | Parameters |
|---|---|---|---|---|---|---|---|
| PLS-Net v2028 | 80.81 | 22.4 | 2.43 | 1.73 | 1.62 | 22.7 | 114,098 |
| ECN | 80.54 | 332.3 | 33.77 | 9.36 | 9.29 | 52.8 | 108,762 |
| ResNet-tiny | 80.17 | 23.5 | 2.53 | 0.76 | 1.21 | 17.5 | 109,260 |
| RepNet | 80.13 | 22.7 | 2.49 | 0.63 | 0.93 | 15.3 | 113,230 |
| PLS-Net v2006 | 80.09 | 17.5 | 1.91 | 1.47 | 1.77 | 29.1 | 111,138 |
| PLS-Net v2002 | 79.86 | 9.5 | 1.00 | 1.45 | 1.08 | 19.4 | 108,522 |
| PLS-Net v1 | 79.76 | 13.5 | 1.50 | 1.48 | 1.52 | 24.2 | 113,162 |
| ResNet-8 | 79.31 | 10.4 | 1.06 | 0.87 | 0.80 | 12.2 | 75,050 |
| MobileNetV2 | 78.85 | 39.6 | 4.49 | 3.71 | 2.48 | 6.6 | 116,074 |
| ShuffleNetV2 | 78.69 | 22.8 | 2.53 | 4.71 | 3.03 | 4.2 | 115,420 |
| GhostNet | 78.03 | 48.4 | 5.61 | 7.55 | 5.49 | 1.8 | 112,486 |
| MobileNetV3-small | 77.21 | 15.5 | 1.98 | 4.23 | 2.11 | 1.7 | 87,274 |

![Fig. 4. Mean accuracy over the twenty datasets against total training time (log scale) for the twelve models. Dashed line: non-dominated front (tolerance 0.20 points and 2 %), formed by PLS-Net v2002, v2006 and v2028 (red). Two axes only; post hoc.](results/figures_pls/en/fig10_pareto_acc_waktu.png){w=4.8}

Dataset by dataset (Fig. 5; accuracy of every model on every dataset in Tables A37 and A38 of Appendix E.2), with Welch intervals, v2028 is significantly ahead of the seven non-ECN baselines in 82 of 140 comparisons, tied in 58 and behind in none, which meets the claim fixed in advance (at least 126 of 140 without a loss). On the hardest added set, Tiny-ImageNet, it reaches 46.05 %, against 38.19 % for ResNet-8, 41.52 % for ResNet-tiny and 41.89 % for RepNet. Against ECN, v2028 is ahead on one, tied on 13 and behind on two of the 16 datasets with at least two ECN seeds.

![Fig. 5. Difference in test accuracy between PLS-Net v2028 and ECN, ResNet-8, RepNet and ResNet-tiny on the twenty datasets (50 epochs, RTX 5060, recipe R0; Welch 95 % intervals; three seeds per model, ten for ResNet-tiny on the first nine datasets; ECN has one seed on OCTMNIST, PathMNIST, TissueMNIST and Tiny-ImageNet, shown as diamonds without an interval). Filled red: PLS-Net ahead (interval above zero); open: tie; gray square: PLS-Net behind. Dotted lines separate the nine original datasets, the seven MedMNIST datasets and the four natural-image datasets.](results/figures_pls/en/fig9_floresta_20dataset.png){w=5.4}

### 4.5. Which differences are statistically supported

A family of 72 paired tests (three PLS-Net variants, eight baselines, accuracy, training time and peak training memory, twenty datasets) summarises what is supported (Fig. 6; all p-values in Table A41 of Appendix E.3). Of the 72 tests, 54 have p < 0.05; PLS-Net is ahead in 46 of these and behind in eight, and after Holm's correction 36 wins and two losses remain. v2028 is more accurate than each of the seven non-ECN baselines (+0.64 to +3.61 points; five of seven after correction) but not shown to differ from ECN (+0.27 points, p = 0.71), against which it trains 13.9 times faster (geometric mean of the per-dataset time ratios, 0.072; faster on all twenty datasets and significant after Holm's correction). v2002 is significantly cheaper than all eight baselines in training time and peak memory. On CIFAR-10 the choice of the train/validation split adds almost nothing to the variance between seeds (standard deviation 0 to 0.09 against 0.15 to 0.32 points; five splits; Appendix F.5). This analysis is post hoc, and p-values are reported with effects and not as the basis of a claim.

![Fig. 6. Significance map of the 72 tests (two-sided Wilcoxon over twenty datasets). Red: PLS-Net better; blue: PLS-Net worse; gray: not shown to differ. Dark: survives Holm's correction; light: nominal p < 0.05 only. Accuracy as difference in points, time and memory as ratio PLS-Net ÷ baseline.](results/figures_pls/en/fig11_mapa_significancia.png){w=5.6}

### 4.6. Does the accuracy claim survive further tests?

The lead of v2028 over ECN in Section 4.4 is small, so we tested it three more ways (protocols and predictions in the log before the data; Appendices F.1 to F.6). *Design and confirmation sets.* The lead comes entirely from the eleven datasets that took no part in design selection (+0.73 points, 95 % CI −0.32 to +1.98, p = 0.413); on the nine design datasets ECN is more accurate (−0.30 points, p = 0.016), so neither network is shown to be ahead overall (Table 7). The leads over the five weakest baselines are confirmed on the new datasets (+1.40 to +4.60 points, Holm p from 0.008 to 0.039); those over ResNet-tiny (+0.49) and RepNet (+0.61) are not. *Equal tuning.* All models were tuned with the same search on CIFAR-10 validation data (15 trials; 10 for ECN, which kept R0) and trained again on the twenty datasets. Tuning did not raise the baselines (mean change −0.15 points, from −0.73 to +0.25) and lowered v2028 from 80.81 % to 80.53 %, level with ECN (80.54 %; −0.02 points, 95 % CI −0.63 to +0.79, Holm p = 0.593). After tuning v2028 is more accurate than five of the seven non-ECN baselines (+1.18 to +3.78 points, Holm p < 0.001) but not shown to differ from ResNet-tiny (+0.40) or RepNet (+0.29). *Longer training.* PLS-Net trained for 200 epochs is not significantly more accurate than ECN trained for 50: v2528, built with no more parameters than ECN on any dataset, is +0.81 points (Holm p = 0.648) and v2028 +0.96 (Holm p = 0.281), and the gain rests largely on Oxford-IIIT Pets (without it +0.26 and +0.43 points). Both need 0.27 to 0.28 of the training time of ECN, on 20 of 20 datasets. ECN was not trained for 200 epochs (about 66 GPU hours), so equal epochs are not compared. The tests support a mean accuracy level with ECN at a small fraction of its training cost, not a higher one.

Table 7. PLS-Net v2028 against ECN and ResNet-tiny in each analysis (mean difference in test accuracy, points; 95 % bootstrap interval in parentheses; Wilcoxon p across datasets, Holm-corrected where marked).

| Analysis | v2028 minus ECN | v2028 minus ResNet-tiny |
|---|---|---|
| Recipe R0, twenty datasets | +0.27 (−0.34 to 1.04); p = 0.709 | +0.64 (0.14 to 1.25); Holm 0.038 |
| Recipe R0, design set (9 datasets) | −0.30 (−0.48 to −0.12); p = 0.016 | +0.82 (0.27 to 1.55); Holm 0.031 |
| Recipe R0, confirmation set (11 datasets) | +0.73 (−0.32 to 1.98); p = 0.413 | +0.49 (−0.20 to 1.43); Holm 0.826 |
| Every model tuned, twenty datasets | −0.02 (−0.63 to 0.79); Holm 0.593 | +0.40 (−0.30 to 1.05); Holm 0.593 |
| PLS-Net at 200 epochs, ECN at 50, twenty datasets | +0.96 (0.09 to 2.29); Holm 0.281 | +0.55 (post hoc; both at 200 epochs) |

**Recipe and tuning of PLS-Net alone.** The final recipe (distillation, CutMix and the validation images) lifts v2028 on CIFAR-10 from 91.16 % to 92.36 %, so that it exceeds ECN trained without the recipe (+0.50 points, 95 % CI 0.08 to 0.92) in about a fifth of its training time, and tuning v2028 alone with Optuna did not improve it on new seeds (−0.16 points, 95 % CI −0.60 to 0.29); both are in Appendices C.1 to C.3, D.10 and E.4.

### 4.7. Resolution, hardware and inference

At 64×64 (Tiny-ImageNet, three seeds, no significance test) the speed advantage of PLS-Net over dense networks was 4.7 times in a first pilot, but the dense networks had no stride-2 stem; when ResNet-tiny and ResNet-8 get the same stem, v2028 and v2002 train in 0.89 and 0.88 of their time, and the advantage that remains is accuracy (+3.93 and +2.72 points; Appendix F.4). The same is seen at 32×32 on an idle GPU: one training step of PLS-Net takes 0.95 to 0.98 times that of ResNet-tiny, with 1.49 times its peak memory, whereas ECN needs 15.5 to 16.4 times the step time of each of the other models and 4.6 to 4.8 times the peak memory of PLS-Net (Appendix F.3). On a laptop CPU (ONNX Runtime, batch 1, one thread, fp32) ECN needs 5.57 times the latency of ResNet-tiny (2.33 against 0.418 ms); PLS-Net v2002 is faster than ResNet-tiny (ratio 0.64), v2028 is equal (0.92) and v2006 is slower (1.29). Static int8 quantisation cost at most 0.44 points of accuracy on CIFAR-10 for all eleven networks but did not make inference faster on this CPU (ratio of int8 to fp32 time 0.96 to 2.41), so here its only benefit is file size (Appendix F.7).

### 4.8. Conditions and limits of the findings

The findings hold under these conditions. ECN is our reconstruction and was tuned with 10 trials against 15 for the others; images are 28×28 or 32×32, with one pilot at 64×64; tuning used CIFAR-10 only and one seed per trial; most cells have three seeds and the intervals understate the total variance; the cost was measured on two consumer GPUs and two CPUs, and on one laptop CPU for the int8 tests; the speed advantage over dense networks needs a GPU with tensor cores and is largely a matter of channel alignment (it disappears on the GTX 1650); ECN is the most accurate model on 11 of the 20 datasets; PLS-Net was designed after the first results; and the tests across datasets are post hoc. The full list, with every claim that was not supported, is in Appendix E.6.

## 5. Contributions and discussion

**Contributions.** The measurements of Section 4 support five contributions.

1. **Parameters are not cost.** On two GPUs and two CPUs, our reconstruction of ECN needs 3.4 to 9.7 times more training time and 4.6 to 6.1 times more batch-1 GPU latency than dense networks of the same accuracy. ResNet-8 and MobileNetV3-small do not pay this penalty, so it belongs to the design and is not a law of efficient networks (Section 4.1).
2. **A mechanism.** Training-step time follows the volume of activations written, not multiply–accumulate operations (MACs), for the whole training step of tiny and weight-shared networks; kernel profiles place the time in memory-bound operations (Section 4.2).
3. **A design that shares weights where it is cheap.** PLS-Net repeats one block only at the lowest resolution. At equal parameters its first variants train 24 to 34 times faster per step than ECN. Across twenty datasets, v2028 has the highest mean accuracy with the shared recipe, 80.81 % against 80.54 % for ECN, and is level with ECN after equal tuning (80.53 %), while training 13.9 times faster; v2002 is the fastest to train on 18 datasets. Controls separate the effect of the repetition from that of channel alignment (Sections 4.3 to 4.6).
4. **A broad and checkable evaluation.** Twelve networks on twenty datasets under one recipe (838 runs), rules and predictions fixed before the data, a family of 72 paired tests, and a record of what failed (Sections 4.4 and 4.5 and Appendices A to F).
5. **Tests of the weak points of the findings.** The cost penalty of ECN is not an artifact of our implementation; the accuracy edge of v2028 over ECN does not survive the separation of design and confirmation datasets or equal tuning of all models, and v2028 remains more accurate than five of seven tuned non-ECN baselines; at 64×64 with an equal stem the speed advantage of PLS-Net over dense networks disappears and an accuracy advantage remains; PLS-Net trained for 200 epochs needs 0.27 to 0.28 of the training time of ECN at 50 epochs without a significant accuracy lead (Sections 4.6 and 4.7).

**Implications for design.** For tiny networks, count activations before parameters: a recursion that saves parameters by repeating a block at full resolution pays for it in time and latency. If weight sharing is used, place it at the lowest resolution, where it is cheapest, and align channel widths to the hardware, which on GPUs with tensor cores matters as much as the architecture. PLS-Net is a case study of this rule, not a claim of a new most accurate network: the rule is what the evidence supports best.

**What the evidence supports.** Parameter count does not predict the cost of weight-shared designs (pre-specified rules met), and the penalty belongs to the design, not to efficient networks in general. Training-step time follows activation volume, not MACs. PLS-Net trains much faster than ECN, on 20 of 20 datasets, at a mean accuracy that is level with that of ECN. In post hoc tests v2028 is more accurate than five of seven non-ECN baselines after equal tuning (seven with the shared recipe), v2002 is the cheapest to train and to hold in memory, and the final recipe helps networks of 219 k parameters and more. The limits of these findings, and every claim that was not supported, are set out in Appendix E.6.

## 6. Conclusion

Parameter count is a poor proxy for cost. A weight-sharing network can need an order of magnitude more training time than a dense network of equal accuracy, because it writes many more activations. Moving the shared block to the lowest resolution keeps the idea while removing most of its cost: the first PLS-Net variants train 24 to 34 times faster per step than ECN, and across twenty datasets the variants form the accuracy and training-time front: v2028 matches the mean accuracy of ECN (80.81 % against 80.54 % with a shared recipe, 80.53 % after equal tuning of all models; differences not significant) at 1/13.9 of ECN's training time, and v2002 has the lowest training time. These findings come from a protocol fixed in advance, with every run, every prediction and every failed rule on record (Section 5 and Appendices E and F).

## Declarations

**Data and code availability.** Code, the time-stamped protocol log, per-run results and a hash manifest are provided as supplementary material in the file `Paper_Supplementary.zip`, including the scripts that build the twenty-dataset tables (Sections A.1, A.3 and E.2), those of Sections E.3 and E.4 and those of Sections F.1 to F.8 (`make_revision_tables.py`, `build_full_v16.py`) and the script that assembles this condensed version. The SHA-256 hash of the contents of the Tiny-ImageNet 32×32 array (images in lexicographic file order) is a72615e60f6fb0e973f6183db017a503408c580d49593dcd31f99617697fe370. **CRediT authorship contribution statement.** Thariq Arian Khalfani: Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Writing – original draft, Writing – review and editing, Visualization, Project administration. **Competing interests.** The author declares no competing interests: no financial interests or personal relationships that could have influenced the work reported in this paper. **Funding.** This research received no specific grant from any funding agency in the public, commercial or not-for-profit sectors. All experiments were run on the author's own computers (a laptop with an NVIDIA RTX 5060 GPU and a desktop with an NVIDIA GTX 1650 GPU). **Declaration of generative AI and AI-assisted technologies in the manuscript preparation process.** During the preparation of this work, the author used Claude (Anthropic; Claude Sonnet 5.5, model identifier claude-sonnet-5-5, and, for a small number of delegated steps, Claude Opus 5.5, claude-opus-5-5) through Claude Code to write and run the experiment code and the statistical analysis scripts, to generate the tables and figures from the logged results, and to draft and edit the text of the manuscript, all under the direction of the author. After using this tool, the author reviewed and edited the content as needed and takes full responsibility for the content of the published article. No generative model was used to create or alter any image, and no language model forms part of the experiments. Model versions are taken from the logs of the Claude Code session that produced the final analyses and manuscript; earlier working sessions may have used other versions. **Acknowledgements.** None.

## References

[1] G. Coiffier, G. Boukli Hacene, V. Gripon, ThriftyNets: Convolutional neural networks with tiny parameter budget, arXiv:2007.10106 (2020).
[2] C. Ye, C. Devaraj, M. Maynord, C. Fermüller, Y. Aloimonos, Evenly cascaded convolutional networks, arXiv:1807.00456 (2018).
[3] N. Ma, X. Zhang, H.-T. Zheng, J. Sun, ShuffleNet V2: Practical guidelines for efficient CNN architecture design, in: European Conference on Computer Vision (ECCV), 2018 (arXiv:1807.11164).
[4] C. E. Tripp, J. Perr-Sauer, J. Gafur, A. Nag, A. Purkayastha, S. Zisman, E. A. Bensen, Measuring the energy consumption and efficiency of deep neural networks: An empirical analysis and design recommendations, arXiv:2403.08151 (2024).
[5] I. Radosavovic, R. P. Kosaraju, R. Girshick, K. He, P. Dollár, Designing network design spaces, in: CVPR, 2020 (arXiv:2003.13678).
[6] P. Dollár, M. Singh, R. Girshick, Fast and accurate model scaling, in: CVPR, 2021 (arXiv:2103.06877).
[7] M. Dehghani, A. Arnab, L. Beyer, A. Vaswani, Y. Tay, The efficiency misnomer, arXiv:2110.12894 (2021).
[8] T. Shahriar, Do newer lightweight CNNs perform better under resource constraints? A controlled multigenerational study of architecture, initialization, training budget, and efficiency, arXiv:2607.01984 (2026), preprint.
[9] M. Alnemari, R. Qureshi, N. Begrazadah, Scaling laws in the tiny regime: How small models change their mistakes, arXiv:2603.07365 (2026).
[10] K. He, X. Zhang, S. Ren, J. Sun, Deep residual learning for image recognition, in: IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2016 (arXiv:1512.03385).
[11] X. Ding, X. Zhang, N. Ma, J. Han, G. Ding, J. Sun, RepVGG: Making VGG-style ConvNets great again, in: CVPR, 2021 (arXiv:2101.03697).
[12] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, L.-C. Chen, MobileNetV2: Inverted residuals and linear bottlenecks, in: CVPR, 2018 (arXiv:1801.04381).
[13] A. Howard, M. Sandler, G. Chu, L.-C. Chen, B. Chen, M. Tan, W. Wang, Y. Zhu, R. Pang, V. Vasudevan, Q. V. Le, H. Adam, Searching for MobileNetV3, in: IEEE/CVF International Conference on Computer Vision (ICCV), 2019 (arXiv:1905.02244).
[14] K. Han, Y. Wang, Q. Tian, J. Guo, C. Xu, C. Xu, GhostNet: More features from cheap operations, in: CVPR, 2020 (arXiv:1911.11907).
[15] C. Banbury, V. J. Reddi, P. Torelli, J. Holleman, N. Jeffries, C. Kiraly, P. Montino, D. Kanter, S. Ahmed, D. Pau, U. Thakker, A. Torrini, et al., MLPerf Tiny benchmark, in: NeurIPS Datasets and Benchmarks Track, 2021 (arXiv:2106.07597).
[16] A. Boulch, ShaResNet: Reducing residual network parameter number by sharing weights, arXiv:1702.08782 (2017).
[17] Q. Liao, T. Poggio, Bridging the gaps between residual learning, recurrent neural networks and visual cortex, arXiv:1604.03640 (2016).
[18] S. Jastrzębski, D. Arpit, N. Ballas, V. Verma, T. Che, Y. Bengio, Residual connections encourage iterative inference, in: International Conference on Learning Representations (ICLR), 2018 (arXiv:1710.04773).
[19] A.-C. Akazan, A. Koroko, V. R. Mbingui, C. Arinloye, H. Fifen, R. Bandolo, Vision Tiny Recursion Model (ViTRM): Parameter-efficient image classification via recursive state refinement, arXiv:2603.19503 (2026).
[20] S. Leroux, P. Molchanov, P. Simoens, B. Dhoedt, T. Breuel, J. Kautz, IamNN: Iterative and adaptive mobile neural network for efficient image classification, arXiv:1804.10123 (2018).
[21] W. Kang, D. Kim, Deeply shared filter bases for parameter-efficient convolutional neural networks, arXiv:2006.05066 (2020).
[22] S. L. Pintea, Y. Liu, J. C. van Gemert, Recurrent knowledge distillation, arXiv:1805.07170 (2018).
[23] A. Chavan, U. Bamba, R. Tiwari, D. Gupta, Rescaling CNN through learnable repetition of network parameters, arXiv:2101.05650 (2021).
[24] C. Coleman, D. Kang, D. Narayanan, L. Nardi, T. Zhao, J. Zhang, P. Bailis, K. Olukotun, C. Ré, M. Zaharia, Analysis of DAWNBench, a time-to-accuracy machine learning performance benchmark, arXiv:1806.01427 (2018).
[25] P. Mattson, C. Cheng, C. Coleman, G. Diamos, P. Micikevicius, D. Patterson, H. Tang, G.-Y. Wei, P. Bailis, V. Bittorf, D. Brooks, D. Chen, et al., MLPerf training benchmark, in: Conference on Machine Learning and Systems (MLSys), 2020 (arXiv:1910.01500).
[26] K. Jordan, 94% on CIFAR-10 in 3.29 seconds on a single GPU, arXiv:2404.00498 (2024).
[27] M. Tan, Q. V. Le, EfficientNetV2: Smaller models and faster training, in: International Conference on Machine Learning (ICML), 2021 (arXiv:2104.00298).
[28] J. Bergstra, Y. Bengio, Random search for hyper-parameter optimization, Journal of Machine Learning Research 13 (2012) 281–305.
[29] J. Bergstra, R. Bardenet, Y. Bengio, B. Kégl, Algorithms for hyper-parameter optimization, in: Advances in Neural Information Processing Systems (NIPS), 2011.
[30] T. Akiba, S. Sano, T. Yanase, T. Ohta, M. Koyama, Optuna: A next-generation hyperparameter optimization framework, in: ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD), 2019 (arXiv:1907.10902).
[31] F. Zager, H. A. A. Gardi, GhostNetV3-Small: A tailored architecture and comparative study of distillation strategies for tiny images, arXiv:2509.12380 (2025).
[32] G. Hinton, O. Vinyals, J. Dean, Distilling the knowledge in a neural network, arXiv:1503.02531 (2015).
[33] S. Yun, D. Han, S. J. Oh, S. Chun, J. Choe, Y. Yoo, CutMix: Regularization strategy to train strong classifiers with localizable features, in: ICCV, 2019 (arXiv:1905.04899).
[34] L. Beyer, X. Zhai, A. Royer, L. Markeeva, R. Anil, A. Kolesnikov, Knowledge distillation: A good teacher is patient and consistent, in: CVPR, 2022 (arXiv:2106.05237).
[35] J. Demšar, Statistical comparisons of classifiers over multiple data sets, Journal of Machine Learning Research 7 (2006) 1–30.
[36] S. Holm, A simple sequentially rejective multiple test procedure, Scandinavian Journal of Statistics 6 (2) (1979) 65–70.
[37] X. Bouthillier, P. Delaunay, M. Bronzi, et al., Accounting for variance in machine learning benchmarks, in: Conference on Machine Learning and Systems (MLSys), 2021 (arXiv:2103.03098).
[38] A. Krizhevsky, Learning multiple layers of features from tiny images, Technical report, University of Toronto, 2009.
[39] H. Xiao, K. Rasul, R. Vollgraf, Fashion-MNIST: A novel image dataset for benchmarking machine learning algorithms, arXiv:1708.07747 (2017).
[40] Y. LeCun, L. Bottou, Y. Bengio, P. Haffner, Gradient-based learning applied to document recognition, Proceedings of the IEEE 86 (11) (1998) 2278–2324.
[41] T. Clanuwat, M. Bober-Irizar, A. Kitamoto, A. Lamb, K. Yamamoto, D. Ha, Deep learning for classical Japanese literature, arXiv:1812.01718 (2018).
[42] Y. Netzer, T. Wang, A. Coates, A. Bissacco, B. Wu, A. Y. Ng, Reading digits in natural images with unsupervised feature learning, in: NIPS Workshop on Deep Learning and Unsupervised Feature Learning, 2011.
[43] P. Helber, B. Bischke, A. Dengel, D. Borth, EuroSAT: A novel dataset and deep learning benchmark for land use and land cover classification, IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing 12 (7) (2019) 2217–2226 (arXiv:1709.00029).
[44] J. Stallkamp, M. Schlipsing, J. Salmen, C. Igel, Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition, Neural Networks 32 (2012) 323–332.
[45] J. Yang, R. Shi, D. Wei, Z. Liu, L. Zhao, B. Ke, H. Pfister, B. Ni, MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification, Scientific Data 10 (2023) 41 (arXiv:2110.14795).
[46] A. Acevedo, A. Merino, S. Alférez, Á. Molina, L. Boldú, J. Rodellar, A dataset of microscopic peripheral blood cell images for development of automatic recognition systems, Data in Brief 30 (2020) 105474.
[47] O. M. Parkhi, A. Vedaldi, A. Zisserman, C. V. Jawahar, Cats and dogs, in: IEEE Conference on Computer Vision and Pattern Recognition (CVPR) (2012) 3498–3505.
[48] A. Coates, H. Lee, A. Y. Ng, An analysis of single-layer networks in unsupervised feature learning, in: Proceedings of the 14th International Conference on Artificial Intelligence and Statistics (AISTATS), PMLR 15 (2011) 215–223.
[49] J. Howard, Imagenette, fast.ai, https://github.com/fastai/imagenette (2019).
[50] Y. Le, X. Yang, Tiny ImageNet visual recognition challenge, CS 231N course project, Stanford University, 2015.
[51] F. Wilcoxon, Individual comparisons by ranking methods, Biometrics Bulletin 1 (6) (1945) 80–83.
[52] R. L. Wasserstein, N. A. Lazar, The ASA statement on p-values: Context, process, and purpose, The American Statistician 70 (2) (2016) 129–133.
[53] P. Goyal, P. Dollár, R. Girshick, P. Noordhuis, L. Wesolowski, A. Kyrola, A. Tulloch, Y. Jia, K. He, Accurate, large minibatch SGD: Training ImageNet in 1 hour, arXiv:1706.02677 (2017).
[54] I. Loshchilov, F. Hutter, SGDR: Stochastic gradient descent with warm restarts, in: International Conference on Learning Representations (ICLR), 2017 (arXiv:1608.03983).
[55] J. Yuan, FastBoost: Progressive attention with dynamic scaling for efficient deep learning, arXiv:2511.01026 (2025).
[56] S. Williams, A. Waterman, D. Patterson, Roofline: An insightful visual performance model for multicore architectures, Communications of the ACM 52 (4) (2009) 65–76.
[57] R. George, S. Nishankar, S. Thuseethan, R. G. Ragel, UtVAA: Ultra-tiny vision transformer with affix attention for mobile image classification, arXiv:2606.14735 (2026).

\pagebreak

## Appendix A. Extended protocol and related work

The appendices contain the complete protocol, all results and all tables and figures of the study; the main text summarises them. Numbers of sections, tables and figures with a letter refer to the appendices.

### A.1. Data

CIFAR-10 and CIFAR-100 [38] are split into 45,000 training, 5,000 validation and 10,000 test images with a fixed permutation (seed 2026). Tiny-ImageNet [50] (200 classes) is reduced from 64×64 to 32×32 pixels by 2×2 averaging (Pillow BOX filter); its 100,000 labelled training images are split into 90,000 for training and 10,000 for validation (seed 2026), and the 10,000 labelled images of the official validation set serve as test set because the official test set carries no labels. Because of the reduced resolution, accuracies on this dataset are not comparable with published 64×64 results and are used only to compare families with each other. Augmentation is random crop with reflection padding of 4 pixels and random horizontal flip.

**The twenty-dataset benchmark.** Sections E.1 to E.4 compare twelve networks on public image-classification datasets, twenty in Sections E.2 and E.3 (Table 2). Nine come from Section D.2 (CIFAR-10, CIFAR-100, Fashion-MNIST, MNIST, KMNIST, SVHN, EuroSAT, GTSRB and BloodMNIST); eleven were added afterwards (Section E.2): seven further MedMNIST sets [45] and four sets of natural images (Oxford-IIIT Pets [47], STL-10 [48], Imagenette [49] and Tiny-ImageNet [50]). All images are used at 28×28 or 32×32 pixels. For MedMNIST (the version 3 files at 28×28) the official training and validation images are pooled and re-split with a fixed permutation (seed 2026) into parts of the official sizes, and the official test set is kept. For Oxford-IIIT Pets (official trainval list), STL-10 (the 5,000 labelled training images; the unlabelled images are not used) and Imagenette (160-pixel version) 10 % of the official training pool is held out for validation, and the official test set (for Imagenette the official validation set) is the test set; Pets and Imagenette images are centre-cropped to a square and, like those of STL-10, resized to 32×32 with a Lanczos filter. EuroSAT has no official split (we drew a stratified 80/20 split) and is reduced from 64×64 by 2×2 averaging; GTSRB images are cropped to the annotated sign region and resized to 32×32. The normalisation statistics are computed on the training images only. Augmentation is a random crop with reflection padding of 4 pixels and a random horizontal flip; the flip is switched off where mirroring changes the meaning of the image (MNIST, KMNIST, SVHN, GTSRB, OrganCMNIST and OrganSMNIST). The benchmark uses recipe R0 for 50 epochs (Section A.2) on the RTX 5060, without per-dataset tuning, with three seeds per model and dataset; PLS-Net v1 and ResNet-tiny have ten seeds on the nine original datasets, and ECN has one seed on OCTMNIST, PathMNIST, TissueMNIST and Tiny-ImageNet because of its cost (838 runs in all). Accuracies at these resolutions are not comparable with published results at higher resolution.

### A.2. Training recipes

**Recipe R0** uses SGD with Nesterov momentum 0.9, learning rate 0.4, weight decay 5·10⁻⁴, batch size 256, a linear warm-up [53] over 15 % of the steps followed by cosine decay [54], 200 epochs, and the weights of the last epoch. The peak learning rate and the weight decay of R0 were chosen once, at the start of the project, on a baseline (ResNet-tiny, 30 epochs, one seed) from a grid of three learning rates (0.1, 0.2, 0.4) and two weight decays (10⁻⁴, 5·10⁻⁴) by validation accuracy, and were then used unchanged for every model, so that they were not tuned for PLS-Net, which did not yet exist; whether tuning would help PLS-Net is tested separately in Section E.4. **The final recipe** adds distillation from a ResNet-18 teacher trained for 150 epochs [32,34], CutMix [33], and training on the union of training and validation images (the validation accuracy is then meaningless and unused). The student minimises

$$ L = (1-α) · CE(y, σ(z_s)) + α T² · KL(σ(z_t/T) ‖ σ(z_s/T)) $$ (1)

with α = 0.7 and T = 4 (Eq. 1), where z_s and z_t are student and teacher logits and σ is the softmax; with CutMix the cross-entropy term is the usual λ-weighted sum over the two mixed labels.

### A.3. Models and parameter budgets

Parameters are counted on the deployed network (batch normalisation folded into convolutions). All models are compared at a common budget of at most 117,450 parameters, which is the parameter count of a published ECN configuration and a limit that none of our models may exceed on ten-class data (the benchmark uses 129,060 for CIFAR-100 and, in Section E.2, 133,272 for Tiny-ImageNet, the parameter counts of ECN at 100 and 200 classes; Table 2). Table 3 lists the families. ResNet-tiny follows the ResNet-8 topology (three stages, as in [10] and in the MLPerf Tiny reference model [15]) with wider stages (w, 2w, 4w) and projection shortcuts; RepNet is a RepVGG-style network that merges to plain 3×3 convolutions at inference. MobileNetV2, ShuffleNetV2 and GhostNet are rewritten for 32×32 inputs with a stride-1 stem, no max-pooling and a single width multiplier; at width 1.0 their parameter counts agree with the reference implementations (3,504,872; 2,278,604; 5.18 M). ECN is *our reconstruction*: the structure was decoded from 108 published parameter counts and matches all of them; to our knowledge no official code exists. Statements about ECN's cost therefore refer to this reconstruction.

**PLS-Net.** PLS-Net (Pyramid, Late-Share) is our exploratory design (Section D.1). A 3×3 convolution stem with stride 1 (c₁ channels, batch normalisation and ReLU) is followed, at the input resolution, by n₁ basic residual blocks of width c₁; then one basic residual block with stride 2 and a projection shortcut (c₂ channels); a 3×3 convolution with stride 2 to c₃ channels, with batch normalisation and ReLU; one residual block at the lowest resolution (8×8 for 32×32 inputs, 7×7 for 28×28) whose convolution weights are shared over three iterations, with separate batch-normalisation parameters for each iteration and the scale of the last normalisation of the block initialised to zero; global average pooling; and a linear classifier. The shared block is either a basic block (two 3×3 convolutions) or an inverted residual block (a 1×1 expansion by four, a 3×3 depthwise convolution and a 1×1 projection). The per-iteration normalisation parameters cannot be folded away and are counted as inference parameters. Table 3 lists the four variants of the benchmark. v1 is the first design (Section D.1). v2002, v2006 and v2028 come from the random search of Section D.9: v2028 was selection A on both GPUs, v2006 was selection B on the GTX 1650, and v2002 was added for the ranking of Section E.1 as a fast design; its configuration is the same as that of v4 of Section D.1, which the random search drew again. All variants were chosen using CIFAR-10 only. The activation volume of v2028 is about twice that of ResNet-tiny (Table 3) although its training time is about the same (Section E.3), which shows again that activation volume alone does not predict the training time of PLS-Net (Section E.6). In the figures, and in the tables that compare PLS-Net with other networks, PLS-Net is highlighted in red.

### A.4. Measuring cost

Two GPU groups are never mixed: a GTX 1650 (fp32, CUDA graph) and an RTX 5060 Laptop (bf16, CUDA graph). Training time is taken only from runs executed alone on an idle GPU. Latency is measured at batch size 1 (FP16 and CUDA graph on GPU; fp32 with one and four threads on CPU). Energy is the integral of board power sampled at 1 Hz over the run and is compared only within one machine. We define the *activation volume* of a network as the number of elements written by all non-view operations of one forward pass, per image,

$$ V(f) = (1/B) Σ_{o ∈ O(f)} |y_o| $$ (2)

where O(f) is the set of non-view operators executed for a batch of B images and y_o is the output of operator o, a proxy for memory traffic. For a target accuracy A, the *time to accuracy* [24] of a model is obtained from the final test accuracies a_i at training lengths of 25, 50, 100 and 200 epochs (each with its own full schedule) and the corresponding training times t_i by linear interpolation in log time,

$$ t(A) = exp( ln t_i + (A − a_i)/(a_{i+1} − a_i) · (ln t_{i+1} − ln t_i) ), a_i < A ≤ a_{i+1} $$ (3)

and is undefined if the 200-epoch accuracy is below A.

### A.5. Pre-specification and statistical rules

The design, decision rules and predictions of each experiment were written to a time-stamped protocol log before its data were collected (Supplementary material). We say "pre-specified" and not "pre-registered" because the log is a text file kept with the code, its entries carry local-clock times, and it was not deposited with an external registry; the ordering of protocol and data therefore rests on the file itself and on the hash manifest of the supplementary material. A model A is declared faster to train with a comparable result than B only if the training-time ratio ρ = t_B/t_A has a Welch 95 % interval (on log time) with lower bound at least 1.5 and ρ ≥ 2.0, and the accuracy difference Δ = acc_A − acc_B is at least −1.0 with lower bound at least −1.5 (three seeds per side):

$$ ρ ≥ 2.0 ∧ ρ_lo ≥ 1.5 ∧ Δ ≥ −1.0 ∧ Δ_lo ≥ −1.5 $$ (4)

A model is superior when Δ ≥ 0.5 and the lower bound of the Welch interval is above zero. Multiple comparisons among the primary pairs are controlled with the Holm procedure. Standard deviations (SD) and 95 % confidence intervals (CI) are always labelled.

**Tests across datasets.** For the twenty-dataset analyses (Sections E.2 and E.3) the unit is the dataset. For each pair of models and each axis we take the per-dataset difference in mean test accuracy (points) or the log ratio of training time or of peak training memory, and apply the two-sided Wilcoxon signed-rank test over the datasets [35,51], reporting the effect (mean difference or geometric-mean ratio) beside p. Because the family contains many tests (72 in Section E.3), p is reported nominally (p < 0.05) and after Holm's step-down correction [36] over the whole family. "Not significant" is read as "not shown to differ", not as "equivalent", because three seeds give low power. These tests ignore the seed-to-seed variation within a dataset, treat datasets as exchangeable (several MedMNIST datasets are related) and use times and memory from different sessions, so they are labelled post hoc and supporting. Following the statement of the American Statistical Association [52], p-values are never the only criterion: effects are reported with them, and a selection of only the significant cells is shown as a summary and not as a basis for a claim (Section E.3).

### A.6. Extended related work

**Proxies for cost.** ShuffleNet V2 [3] argues that FLOPs ignore memory access cost, parallelism and platform, and recommends direct measurement. For regular CNNs scaled in width, depth and resolution, Dollár et al. [6] show that GPU runtime is strongly predicted by the number of activations (the sizes of the convolution outputs) and only weakly by FLOPs or parameters; Radosavovic et al. [5] report RegNets that are up to five times faster than EfficientNets on GPUs at comparable FLOPs, and compare models at fixed activations because these strongly influence accelerator runtime; Dehghani et al. [7] argue more generally that no single cost indicator (parameters, FLOPs, throughput) is reliable and that several should be reported. We therefore do not present activation volume as a new explanatory variable. We test it where these works did not: for the whole training step (forward, backward and optimiser update) of networks below 120 k parameters, where launch overhead and small tensors could dominate; for weight-shared recursive networks, which lie outside the design spaces studied in [5,6]; and through a blind prediction on model families whose measurement was announced in advance. We also quantify the memory-traffic account with kernel profiles. Tripp et al. [4] measure the energy of 63,527 training runs of multilayer perceptrons and find non-linear relations between energy and both parameters and FLOPs; convolutional networks on images are not covered. Shahriar [8] compares nine lightweight CNNs on CIFAR-10, CIFAR-100 and Tiny-ImageNet, starting from ImageNet-pretrained checkpoints fine-tuned at 224 px and measuring training time and latency, without matching parameters and without weight-sharing networks. Alnemari et al. [9] train a plain CNN family and MobileNetV2 from scratch on CIFAR-100 between 22 k and 19.8 M parameters with five seeds and final-epoch evaluation, which is the closest in rigor to our protocol; to our reading it reports neither training time nor weight-sharing networks.

**Compact networks.** ThriftyNets [1] and ECN [2] are the weight-sharing designs that we compare. ResNet [10], RepVGG [11], MobileNetV2 [12], MobileNetV3 [13], ShuffleNetV2 [3] and GhostNet [14] provide dense and depthwise baselines. ResNet-8 follows the three-stage CIFAR ResNet pattern of [10] and of the image-classification reference model of MLPerf Tiny [15]. Several recent small-model papers report a single figure for their main results (FastBoost, 0.44 M parameters, 74.85 % on CIFAR-100 [55]) or choose the checkpoint with the best accuracy on the test set, which the paper calls the validation set (ViTRM [19]). GhostNetV3-Small [31] also reports the best test accuracy during training and finds that distillation lowers accuracy on CIFAR-10, which agrees with our small-model result (Section C.1).

**Weight sharing across layers.** Reusing the weights of a block several times is an old way of cutting parameters. ShaResNet [16] shares one convolution among the residual blocks of each stage; recurrent and iterative readings of residual networks tie the weights across depth, with batch normalisation specific to each step [17], and show that the late blocks of a ResNet refine features iteratively while naive sharing can hurt accuracy [18]; IamNN [20] reuses a module in every block with an adaptive number of iterations; deeply shared filter bases [21] share bases inside each residual block; recurrent knowledge distillation [22] ties weights across time steps; ThriftyNets [1] and ECN [2] push sharing to one convolution or a few cascaded blocks at budgets of tens of thousands of parameters; and the most recent recursive vision models [19] apply one small shared block repeatedly. The criterion in these works is the number of parameters together with accuracy, and Chavan et al. [23] note that ignoring the repetition of weights can lead to erroneous conclusions when models are compared. To our reading, none of them confines the repetition to the stage of lowest resolution because the activations written per iteration are few there, and none reports training time and energy across datasets and GPUs; a search of this size cannot show that no such study exists.

**Training speed.** Time to accuracy is the metric of DAWNBench [24] and MLPerf Training [25]. The CIFAR-10 target of DAWNBench and of airbench [26] is 94 %, reached in seconds to minutes without a parameter limit, a level that none of our models below 120 k parameters reaches. EfficientNetV2 [27] searches for training speed explicitly, with Fused-MBConv blocks in its search space, but at ImageNet scale. We therefore define a same-GPU time-to-accuracy benchmark of our own (Eq. 3) and state its scope.

**Hyperparameter optimisation.** Random search is a strong baseline for hyperparameters [28], and sequential model-based methods such as the Tree-structured Parzen Estimator [29], implemented in frameworks such as Optuna [30], can reach good configurations in few trials. Benchmarks that compare models after tuning each of them gain accuracy at the cost of confounding the model with the search effort, and the best of many noisy trials is optimistic; we therefore compare all models under one shared recipe and test the effect of tuning separately, for the most accurate PLS-Net variant only, with the selection made on validation data and the confirmation made on new seeds (Section E.4). Differences between models that are small compared with the variation due to initialisation, data order and splits need that variation to be measured [37]; we vary the training seed only (Section E.6).

## Appendix B. Cost of tiny networks and its mechanism

### B.1. Equal accuracy, different cost

Across 16 pairs of ECN and dense models whose accuracies differ by at most 1.0 point (a threshold fixed after viewing these data; one seed; GTX 1650), the dense networks train 3.4 to 9.7 times faster (median 5.5 on CIFAR-10; 4.2 to 7.4 on CIFAR-100), run batch-1 inference 4.6 (CIFAR-10) to 6.1 (CIFAR-100) times faster at the median and up to 26 times faster, with 2.15 times more parameters (Fig. 2). Four of eight ECN configurations on CIFAR-10 and seven of nine on CIFAR-100 are dominated on the (training time, accuracy) plane by a dense model. For each pair the ratio of training times is the product of the ratio of MACs (median 1.65 on CIFAR-10, ECN higher) and the ratio of time per MAC (median 3.94), an arithmetic identity that locates the penalty in the time per operation (Section B.5). The one weight-sharing exception is our ThriftyNets-style network, which is not faster than ECN (0.95 to 1.65 times on CIFAR-10).

### B.2. Equal parameters

Table 4 compares the families at the 117 k budget (GTX 1650, 200 epochs, CIFAR-10). The training-time differences between seeds are below 0.1 min, so the ratios are stable.

Under rule (4), our dense networks are **not** faster to train than ResNet-8 or MobileNetV3-small (Table A1: time ratios of 0.70 to 0.79), nor than ShuffleNetV2 or GhostNet (0.98 to 1.21), and they are 0.8 to 2.7 points more accurate than these four. They are faster and comparable only against MobileNetV2 (time ratios 2.47 and 2.23; accuracy differences −0.44 and −0.34 points) and, with a trade-off in accuracy, against ECN. A training-speed advantage of our dense networks is therefore limited to ECN and MobileNetV2. With three seeds per side, ECN at this budget is 1.81 points more accurate than ResNet-tiny (95 % CI 1.41 to 2.22) and needs 11.6 times the training time (CI 11.58 to 11.65); against RepNet the figures are 1.72 points (1.10 to 2.33) and 10.5 times. Under rule (4) the dense networks are faster to train but the accuracy criterion fails (the lower bounds of the difference, −2.22 and −2.33, are below the limit of −1.5), so the result is a trade-off and not a dominance, as predicted before the data (Table A10).

Table A1. Pre-specified verdicts for the 12 primary pairs (GTX 1650, CIFAR-10, n = 3 on both sides; ρ = training time of B / training time of A; Δ = accuracy of A − accuracy of B, in points; 95 % CI in parentheses; p: Welch test for Δ, Holm-adjusted over the 12 pairs).

| A | B | ρ (95 % CI) | Δ (95 % CI) | p (Holm) | Verdict |
|---|---|---|---|---|---|
| ResNet-tiny | ResNet-8 | 0.78 (0.78–0.78) | +0.98 (+0.28 to +1.68) | 0.063 | A not faster |
| ResNet-tiny | MobileNetV3-small | 0.79 (0.79–0.79) | +2.60 (+1.95 to +3.25) | 0.008 | A not faster |
| ResNet-tiny | MobileNetV2 | 2.47 (2.46–2.48) | −0.44 (−0.81 to −0.06) | 0.066 | A faster, comparable |
| ResNet-tiny | ShuffleNetV2 | 1.09 (1.09–1.09) | +0.84 (+0.44 to +1.24) | 0.030 | A not faster |
| ResNet-tiny | GhostNet | 1.21 (1.20–1.21) | +2.34 (+1.65 to +3.02) | 0.014 | A not faster |
| ResNet-tiny | ECN | 11.61 (11.58–11.65) | −1.81 (−2.22 to −1.41) | 0.014 | A faster, B more accurate |
| RepNet | ResNet-8 | 0.70 (0.70–0.71) | +1.08 (+0.37 to +1.78) | 0.056 | A not faster |
| RepNet | MobileNetV3-small | 0.71 (0.71–0.72) | +2.70 (+2.03 to +3.37) | 0.005 | A not faster |
| RepNet | MobileNetV2 | 2.23 (2.22–2.24) | −0.34 (−0.90 to +0.22) | 0.140 | A faster, comparable |
| RepNet | ShuffleNetV2 | 0.98 (0.98–0.99) | +0.94 (+0.41 to +1.47) | 0.048 | A not faster |
| RepNet | GhostNet | 1.09 (1.08–1.09) | +2.43 (+1.74 to +3.13) | 0.008 | A not faster |
| RepNet | ECN | 10.48 (10.46–10.51) | −1.72 (−2.33 to −1.10) | 0.035 | A faster, B more accurate |

The speed comparison was repeated at about 10 k parameters (the S10 slot: ECN 9,972 parameters, ThriftyRes 10,390, RepNet 7,390, ResNet-tiny 7,900; GTX 1650, CIFAR-10, 200 epochs, three seeds per family) under the same rule (Table A2). At this size the pattern changes in accuracy but not in time. ECN is 7.5 points more accurate than ResNet-tiny (85.88 ± 0.25 % against 78.40 ± 0.17 % at 200 epochs) and needs 6.6 times its training time (41.8 against 6.3 minutes); ThriftyRes needs 14.6 times the time of ResNet-tiny for 5.2 points more accuracy, and is both slower than ECN and 2.3 points less accurate. The dense networks therefore meet the speed criterion of the rule at every slot, but its accuracy criterion fails by 5 to 8 points (Table A2): where parameters are scarce, the recursion buys accuracy, at a cost in training time that grows with the number of iterations. The ordering is the same at 25, 50 and 100 epochs (ECN 82.8, 84.3 and 85.6 %; ResNet-tiny 74.2, 76.4 and 77.7 %; RepNet 74.0, 76.1 and 77.5 %; ThriftyRes 80.3, 82.2 and 83.3 %).

Table A2. Pre-specified verdicts at the 10 k-parameter slot (GTX 1650, CIFAR-10, 200 epochs, n = 3 on both sides; ρ = training time of B / training time of A; Δ = accuracy of A − accuracy of B, in points; 95 % CI in parentheses; p: unadjusted Welch test for Δ).

| A | B | ρ (95 % CI) | Δ (95 % CI) | p (unadjusted) | Verdict |
|---|---|---|---|---|---|
| RepNet | ECN | 6.15 (6.14–6.16) | −8.15 (−9.34 to −6.96) | <0.001 | A faster, B more accurate |
| RepNet | ThriftyRes | 13.58 (13.55–13.61) | −5.89 (−7.08 to −4.69) | <0.001 | A faster, B more accurate |
| ResNet-tiny | ECN | 6.60 (6.59–6.62) | −7.48 (−8.00 to −6.97) | <0.001 | A faster, B more accurate |
| ResNet-tiny | ThriftyRes | 14.58 (14.55–14.61) | −5.22 (−6.26 to −4.18) | 0.001 | A faster, B more accurate |

### B.3. Time to accuracy

The 200-epoch comparison of Section B.2 favours small models that train quickly per epoch, whereas a model with more parameters may reach a given accuracy in fewer epochs. We therefore measured the time needed to reach a target accuracy (Eq. 3) for seven families on the RTX 5060, with full schedules of 25, 50, 100 and 200 epochs, three seeds each, and ECN with one seed (Table A3, Fig. A1). Because parameter counts differ (75 k to 116 k), the outcome is stated as "among the evaluated families with at most 117,450 parameters, on this GPU and recipe" and not as a statement about parameter efficiency.

Table A3. Training time in minutes (mean ± SD over three seeds) to reach a test accuracy of 85, 88, 89 and 90 % (Eq. 3; RTX 5060, bf16, CIFAR-10, recipe R0). "–": not reached by every seed within 200 epochs. ECN: one seed. "≤": the 25-epoch schedule already reaches the target, so the time is an upper bound.

| Model | Parameters | 85 % | 88 % | 89 % | 90 % | Accuracy at 200 epochs (%) |
|---|---|---|---|---|---|---|
| ResNet-tiny | 109,260 | ≤ 0.7 ± 0.0 | 0.9 ± 0.0 | 1.3 ± 0.1 | 2.9 ± 0.8 | 90.18 ± 0.08 |
| RepNet | 113,230 | ≤ 0.7 ± 0.0 | 0.8 ± 0.1 | 1.2 ± 0.1 | 2.5 ± 0.7 | 90.16 ± 0.12 |
| ResNet-8 | 75,050 | ≤ 0.3 ± 0.0 | 0.8 ± 0.1 | 1.9 ± 0.3 | – | 89.18 ± 0.12 |
| MobileNetV3-small (0.2×) | 87,274 | 0.9 ± 0.1 | – | – | – | 87.65 ± 0.14 |
| MobileNetV2 (0.21×) | 116,074 | ≤ 1.3 ± 0.1 | 1.8 ± 0.2 | 2.6 ± 0.3 | 4.8 ± 0.8 | 90.42 ± 0.46 |
| ShuffleNetV2 (0.29×) | 115,420 | ≤ 0.7 ± 0.0 | 1.4 ± 0.3 | 2.6 ± 0.5 | – | 89.53 ± 0.16 |
| GhostNet (0.16×) | 112,486 | 1.9 ± 0.2 | – | – | – | 88.16 ± 0.24 |
| ECN (block 5, 32 ch., 7/8; n = 1) | 108,762 | ≤ 10.5 | ≤ 10.5 | ≤ 10.5 | 12.5 | 91.84 |

A family is called fastest to a target only if all its seeds reach it, its mean time is the smallest and the lower bound of the Welch 95 % interval of the log time ratio to the closest competitor is above zero. Five of the seven families already reach 85 % with the 25-epoch schedule, so their times at this target are upper bounds (marked ≤) and the order among them, with ResNet-8 first at 0.3 min against 0.7 min for ResNet-tiny, reflects the cost of the shortest schedule and not a measured time to accuracy. At 88 % and 89 % RepNet has the smallest mean (0.8 and 1.2 min) but is statistically tied with ResNet-8 and ResNet-tiny (lower bounds 0.76 and 0.93 for the ratio to the closest competitor), so no family is called fastest at these targets. At 90 % only RepNet (2.5 min), ResNet-tiny (2.9 min) and MobileNetV2 (4.8 min) arrive within 200 epochs with all three seeds, again without a decisive difference between RepNet and ResNet-tiny (ratio 1.17, lower bound 0.62). MobileNetV3-small and GhostNet do not reach 88 % with all seeds, and ShuffleNetV2 and ResNet-8 do not reach 90 %. ECN (one seed) already exceeds 89 % with the 25-epoch schedule (89.55 % after 10.5 min), so its times at 85, 88 and 89 % are upper bounds of 10.5 min, against 0.3, 0.8 and 1.2 min for the family with the smallest mean time, and at 90 % it needs 12.5 min (interpolated between the 25- and 50-epoch schedules) against 2.5 min for RepNet. Its advantage lies above 90 %: after 50 epochs (20.8 min) ECN reaches 91.35 %, a level that none of the seven dense families attains within 200 epochs (best: MobileNetV2, 90.42 %). Because ECN has a single seed, no verdict on the fastest family is attached to it.

![Fig. A1. Test accuracy against training time for the seven families at four training lengths (25, 50, 100 and 200 epochs, each a full schedule; RTX 5060, bf16, CIFAR-10, recipe R0; mean ± SD over three seeds, ECN one seed). Dotted lines mark the four target accuracies. The three PLS-Net variants (red, filled) were added post hoc (Section D.1); they are not part of the pre-specified analysis of Table A3.](docs/figures_paper/fig5_time_to_accuracy.png){w=6.0}

The 200-epoch runs of this experiment replicate the equal-parameter comparison of Section B.2 on the second GPU (Table A4). Training times relative to ResNet-tiny (5.39 min) are 0.46 for ResNet-8, 0.60 for MobileNetV3-small, 1.01 for ShuffleNetV2, 1.79 for MobileNetV2 and 2.00 for GhostNet, and RepNet takes 1.00, so the direction agrees with the first GPU (Table A1), although the advantage of ResNet-8 and MobileNetV3-small is larger here (0.46 and 0.60 against 0.78 and 0.79). These ratios lie within 8 % of the graph-step ratios of Section B.5 for all six families. Under rule (4) ResNet-tiny is faster and comparable for exactly one of the five baselines, GhostNet (ρ = 2.005, 95 % CI 2.000 to 2.010; Δ = +2.02 points), and this verdict sits on the threshold: RepNet misses the same threshold against GhostNet by 0.003 (ρ = 1.997). Against MobileNetV2 the dense networks are 1.78 to 1.79 times faster with comparable accuracy (Δ = −0.24 and −0.26, intervals including zero) but do not reach the threshold of 2.0, and ResNet-8 and MobileNetV3-small are faster than both dense networks on this GPU as well.

Table A4. Replication of Table A1 on the second GPU: pre-specified verdicts for the 10 pairs at 200 epochs (RTX 5060, bf16, CIFAR-10, recipe R0, n = 3 on both sides; ρ = training time of B / training time of A; Δ = accuracy of A − accuracy of B, in points; 95 % CI in parentheses; p: Welch test for Δ, Holm-adjusted over the 10 pairs).

| A | B | ρ (95 % CI) | Δ (95 % CI) | p (Holm) | Verdict |
|---|---|---|---|---|---|
| ResNet-tiny | ResNet-8 | 0.46 (0.46–0.46) | +1.00 (+0.75 to +1.25) | 0.006 | A not faster |
| ResNet-tiny | MobileNetV3-small | 0.60 (0.60–0.60) | +2.54 (+2.26 to +2.82) | <0.001 | A not faster |
| ResNet-tiny | MobileNetV2 | 1.79 (1.78–1.79) | −0.24 (−1.34 to +0.87) | 0.869 | A not faster |
| ResNet-tiny | ShuffleNetV2 | 1.01 (1.01–1.01) | +0.65 (+0.31 to +0.99) | 0.029 | A not faster |
| ResNet-tiny | GhostNet | 2.00 (2.00–2.01) | +2.02 (+1.48 to +2.56) | 0.012 | A faster, comparable |
| RepNet | ResNet-8 | 0.46 (0.46–0.46) | +0.98 (+0.70 to +1.25) | 0.005 | A not faster |
| RepNet | MobileNetV3-small | 0.60 (0.60–0.60) | +2.51 (+2.22 to +2.80) | <0.001 | A not faster |
| RepNet | MobileNetV2 | 1.78 (1.78–1.78) | −0.26 (−1.32 to +0.80) | 0.869 | A not faster |
| RepNet | ShuffleNetV2 | 1.01 (1.00–1.01) | +0.63 (+0.29 to +0.96) | 0.029 | A not faster |
| RepNet | GhostNet | 2.00 (1.99–2.00) | +2.00 (+1.50 to +2.50) | 0.007 | A not faster |

### B.4. Inference

Batch-1 FP16 GPU latency is lower for dense models by a median of 4.6 times (CIFAR-10) and 6.1 times (CIFAR-100) against accuracy-matched ECN (Section B.1). On CPU, ECN is 7.5 to 7.8 times slower than ResNet-tiny at one thread and the depthwise-based families are 2 to 5 times slower than the dense ones (Table A5).

Table A5. Batch-1 CPU latency (ms, fp32, one thread, median of 200 repetitions, 32×32 input) at the common budget.

| Model | Ryzen 7 260 (laptop) | Ryzen 7 5700G (desktop) |
|---|---|---|
| ResNet-tiny | 0.99 | 0.85 |
| RepNet | 0.62 | 0.68 |
| ResNet-8 | 0.68 | 0.67 |
| MobileNetV3-small | 2.08 | 1.64 |
| MobileNetV2 | 2.29 | 1.94 |
| ShuffleNetV2 | 2.41 | 2.21 |
| GhostNet | 4.62 | 3.85 |
| ThriftyRes (33 k parameters) | 5.84 | 5.17 |
| ECN | 7.73 | 6.37 |

### B.5. Why ECN is slow: memory traffic, not operations or launches

*Launch overhead and operation count do not explain the gap.* On the RTX 5060, CUDA graphs leave ECN's step time unchanged (eager over graph: 1.02 at batch 256). ECN executes 7.6 times more operations per training step than ResNet-tiny, but MobileNetV3-small, MobileNetV2, ShuffleNetV2 and GhostNet execute 4.7 to 8.2 times more and are much faster (graph step times 5.5, 17.3, 10.4 and 18.5 ms against 140.5 ms for ECN and 9.8 ms for ResNet-tiny).

*Activation volume does.* ECN writes 5.45 M elements per 32×32 image against 0.33 M for ResNet-tiny (16.5 times) with only 3.0 times the MACs (Table 3). Regressing log step time on log MACs or log activation volume over nine families and three resolutions (Fig. 3; 27 points on the RTX 5060 and 26 on the GTX 1650, where ECN at 64 pixels did not fit in 4 GB) gives R² = 0.34 for MACs and 0.89 for volume on the RTX 5060, and 0.45 and 0.97 on the GTX 1650. With both predictors the MAC coefficient is −0.03 and 0.09 and the volume coefficient 0.97 and 0.83; leave-one-family-out errors are 1.42 and 1.16 times for volume against 2.29 and 1.85 times for MACs. This analysis was designed after the measurements, uses 26 or 27 non-independent points from nine families, and is exploratory; a blind test on further families was registered in advance and currently stands at two of two families predicted within a factor of 1.5 by volume (one of two by MACs).

*Kernel-level evidence.* A CUPTI profile of one training step on the GTX 1650 (batch 64; Fig. A2) shows that about 85 % of ECN's kernel time is spent in memory-bound categories (memory operations 25 %, depthwise convolution 23 %, element-wise 19 %, batch normalisation 18 %) and about 14 % in dense convolution, whereas ResNet-tiny spends 69 % in dense convolution and 30 % in the same four memory-bound categories. Categories are assigned from kernel names and are heuristic; "memory-bound" refers to low arithmetic intensity in the sense of the roofline model [56].

![Fig. A2. Share of kernel time per training step by category (GTX 1650, fp32, batch 64, CUPTI). Numbers are percentages; shares below 9 % are not labelled.](docs/figures_paper/fig3_kernel_shares.png){w=5.9}

## Appendix C. Training recipe, reproduction, replication and negative results

### C.1. A training recipe for tiny networks

On CIFAR-100 the final recipe raises ResNet-tiny (582 k parameters) from 71.54 % (n = 3) to 74.97 % (SD 0.33; 95 % CI ± 0.82; n = 3) and ECN (445 k parameters) from 73.22 % (n = 2) to 77.48 % (SD 0.05; ± 0.12; n = 3), and the student matches its ResNet-18 teacher (77.56 %). At 219 k parameters the recipe gives 75.25 % (SD 0.27; ± 0.68; n = 3; lower bound 74.57) against a published 73.70 %; the pre-specified verdict rule (lower bound above the published figure and above all other works found at that budget) is met (Fig. A3, Table A6). The comparisons are across protocols and use a teacher with 25 times more parameters than the student; they are therefore stated as "against reported figures, with our training recipe", and we make no claim of a new best architecture. ECN's own 2000-epoch figure (78.99 %) remains above ours. On CIFAR-10 with 5 to 15 k parameters the recipe lowers the accuracy of ECN at all three sizes tested, with three seeds each: by 4.78 points at 5.1 k parameters (95 % CI −5.53 to −4.03), by 1.80 at 10.0 k (−2.69 to −0.90) and by 1.01 at 15.1 k (−1.71 to −0.32; Table A7). This agrees with an earlier negative result for distillation at 40 k parameters and with [31], and means that the recipe helps the larger networks (445 k and 582 k parameters) and not the smallest ones. A factorial ablation of distillation, CutMix and the additional 5,000 images on CIFAR-100 is in Table A8.

![Fig. A3. CIFAR-100 test accuracy with and without the distillation and CutMix recipe, compared with published figures (our runs: filled circles with 95 % CI, n = 3; open circles: R0, our runs; orange markers: published ECN results).](docs/figures_paper/fig4_recipe.png){w=5.1}

Table A6. Reported CIFAR-100 accuracies at comparable parameter budgets. Figures from other works are read from the cited papers and were not re-run; protocols differ.

| Work | Parameters | Test accuracy (%) | Protocol as reported |
|---|---|---|---|
| ECN [2] (published) | 218,948 | 73.70 | 500 epochs, one figure |
| UtVAA-Tiny [57] | 204,670 | 64.59 | from scratch, up to 1000 epochs, one figure |
| Plain CNN, width 12 [9] | 175,336 | 62.91 ± 0.17 | 200 epochs, five seeds, last epoch |
| **ECN + our recipe (n = 3)** | **218,948** | **75.25 ± 0.68** | distillation, CutMix, 200 epochs |
| FastBoost-Tiny [55] | 440,000 | 74.85 | protocol not stated |
| ThriftyNets [1] | 600,000 | 74.37 | one figure |
| ECN [2] (published) | 444,900 | 76.80 / 78.99 | 500 / 2000 epochs |
| **ECN + our recipe (n = 3)** | **444,900** | **77.48 ± 0.12** | distillation, CutMix, 200 epochs |

Table A7. ECN (block 5) on CIFAR-10 at about 5 k, 10 k and 15 k parameters, trained with R0 and with the final recipe (RTX 5060, bf16, 200 epochs; test accuracy in %, mean ± SD, n = 3; Δ = recipe − R0 with 95 % CI).

| Parameters | R0 | Final recipe | Δ (95 % CI) |
|---|---|---|---|
| 5,136 | 82.04 ± 0.21 | 77.26 ± 0.37 | −4.78 (−5.53 to −4.03) |
| 9,972 | 85.84 ± 0.06 | 84.04 ± 0.38 | −1.80 (−2.69 to −0.90) |
| 15,102 | 87.72 ± 0.01 | 86.70 ± 0.28 | −1.01 (−1.71 to −0.32) |

Under the pre-specified rule (a size counts as improved only if the difference is at least +0.5 points and the lower bound of the Welch 95 % interval is above zero) the recipe improves none of the three sizes: the difference is negative at all three and its interval excludes zero.

Table A8. Factorial ablation of the recipe on CIFAR-100 (ResNet-tiny, 128,260 parameters, RTX 5060, bf16, 200 epochs; test accuracy in %, mean ± SD over three seeds; Δ against R0 with 95 % CI, Holm-adjusted over five contrasts). KD: distillation from the ResNet-18 teacher; images: training images used.

| Cell | KD | CutMix | Images | Test accuracy (%) | Δ against R0 (95 % CI) | p (Holm) |
|---|---|---|---|---|---|---|
| R0 | no | no | 45,000 | 65.85 ± 0.26 | – | – |
| KD only | yes | no | 45,000 | 62.46 ± 0.32 | −3.38 (−4.06 to −2.70) | <0.001 |
| CutMix only | no | yes | 45,000 | 62.80 ± 0.16 | −3.04 (−3.58 to −2.50) | <0.001 |
| KD + CutMix | yes | yes | 45,000 | 59.40 ± 0.10 | −6.44 (−7.01 to −5.87) | <0.001 |
| Extra images only | no | no | 50,000 | 66.17 ± 0.23 | +0.32 (−0.25 to +0.89) | 0.192 |
| Full recipe | yes | yes | 50,000 | 59.79 ± 0.18 | −6.06 (−6.60 to −5.52) | <0.001 |

No component helps under the pre-specified rule (a component helps if its Δ is at least 0.5 points and the lower bound of the interval is above zero). Distillation alone lowers the accuracy by 3.38 points (95 % CI −4.06 to −2.70; Holm-adjusted p < 0.001), CutMix alone by 3.04 (−3.58 to −2.50; p < 0.001) and the two together by 6.44 (−7.01 to −5.87; p < 0.001). The two effects add up: the interaction, (KD + CutMix) minus the sum of the two single effects, is −0.02 points (95 % CI −0.68 to +0.65), so there is no sign that one component compensates for the other. The 5,000 extra images are the only component with a positive sign, and they stay below the threshold: +0.32 points (95 % CI −0.25 to +0.89; Holm p = 0.19) under R0 and +0.39 (0.01 to 0.76) under the full recipe. The full recipe is therefore 6.06 points below R0 (−6.60 to −5.52). Of the five predictions recorded before the data, two were met (the extra images between 0 and +1.0 points, and an absolute interaction below 1.0) and three failed: distillation alone at least +0.5, CutMix alone at least +0.5, and the full recipe between +2.5 and +4.5 points above R0. A possible reason, which we did not test, is capacity: a network of 128 k parameters on 100 classes underfits already under R0, and both a harder task (CutMix) and a teacher it cannot imitate (distillation) widen the gap. This agrees with Table A7, where the recipe lowers ECN at 5 k to 15 k parameters on CIFAR-10, and with the gains of the 445 k-parameter ECN and the 582 k-parameter ResNet-tiny above; we did not test sizes between 130 k and 445 k, so we cannot say where the recipe starts to help. At the 117 k budget used elsewhere in this paper the recipe is therefore not a general tool; the exception we measured is PLS-Net on CIFAR-10 (Section D.3).

### C.2. Reproduction audit

The reconstruction matches 108 of 108 published parameter counts. Trained under a common 200-epoch recipe on the GTX 1650 (one seed each), eight of the nine ECN configurations trained on CIFAR-10 (17 to 117 k parameters) come within ±0.6 points of the published figure; the ninth (block 6, 32 channels, 3/4 repetitions, 117,450 parameters) reaches 92.27 % against 93.36 % published (−1.09). On CIFAR-100 three of the ten configurations trained do; the other seven are 0.82 to 3.15 points below the published figure (furthest −3.15 at 72.8 k parameters; the largest, 129,060 parameters, reaches 69.25 % against 71.34 %, −2.09). The largest configuration did not fit in the 4 GB of the GTX 1650 in the first attempt; it was trained in a last attempt in the eager mode with expandable memory segments (228.7 and 228.3 minutes). Reproducibility therefore depends on the dataset and the size, and we report the discrepancy and not an adjusted number.

### C.3. Replication on Tiny-ImageNet (32×32)

The comparison was repeated on a second dataset with 200 classes (Section A.1) and on the RTX 5060 (bf16, recipe R0, 200 epochs, three seeds per family). Parameter counts differ slightly from Table 3 because the classifier has 200 outputs. Table A9 gives accuracy, training time and the ratio to ResNet-tiny. ECN is the most accurate (48.48 %, SD 0.19) and needs 154.2 minutes, 14.9 times the 10.3 minutes of ResNet-tiny (43.36 %, SD 0.05); RepNet equals ResNet-tiny (43.49 %; 12.3 minutes, 1.19 times); ResNet-8 (41.19 %) trains in 0.49 and MobileNetV3-small (37.77 %) in 0.60 of the time of ResNet-tiny. Of the six primary pairs under rule (4) the two against ECN fall in the class “the dense network is faster, ECN is more accurate”: ResNet-tiny against ECN has a time ratio of 14.93 (95 % CI 14.72 to 15.15) and an accuracy difference of −5.12 points (−5.54 to −4.69); RepNet against ECN 12.54 (12.38 to 12.69) and −4.99 points (−5.43 to −4.55). The four pairs against ResNet-8 and MobileNetV3-small fall in “the dense network is not faster” (ratios 0.41 to 0.60), the dense network being 2.17 to 5.72 points more accurate. The cost penalty of ECN seen on CIFAR-10 therefore holds at 200 classes, with a larger accuracy advantage for ECN (about 5 points against 1.8 on CIFAR-10 at the same budget). PLS-Net v1 exceeds the parameter limit at 200 classes (125,512 parameters, because the classifier grows from 650 to 13,000 parameters), so it was not used. We trained a narrowed variant instead (variant 55, widths 16, 48 and 48; 106,280 parameters), chosen before any result only as the largest aligned width that fits the limit. It reaches 42.68 % (SD 0.39) in 7.3 minutes (0.70 of the time of ResNet-tiny; Table A9): against ResNet-tiny the difference is −0.69 points (95 % CI −1.64 to +0.26) at 1.42 times less training time (class T of rule K1: faster, with a possible accuracy loss beyond 0.5 points), against RepNet −0.81 (−1.62 to 0.00) at 1.69 times less, against ResNet-8 +1.48 (+0.53 to +2.44) at 1.43 times more (ResNet-8 is faster), against MobileNetV3-small +4.90 (+4.10 to +5.71) at 1.18 times more, and against ECN −5.80 (−6.62 to −4.99) at 21.2 times less. Of the eight predictions recorded before the data (README 30.71), six were met and two failed (class D or D+ against ResNet-tiny; a lower bound above zero). The variant is not v1 and was tested on this one dataset, so it does not extend the result of rule K2 (Section D.2). Of the five predictions recorded before the data, two were met (the time ratio of ECN to ResNet-tiny between 5 and 15, at 14.93; ResNet-8 1 to 5 points less accurate, at 2.17) and three failed (ECN 0 to 3 points more accurate than ResNet-tiny and RepNet, at 5.12 and 4.99; the time of ResNet-8 0.6 to 1.5 times that of ResNet-tiny, at 0.49; the time of MobileNetV3-small 3 to 10 times, at 0.60). The final recipe does not help on this dataset either. ResNet-tiny trained with it reaches 32.98 % (SD 0.27, three seeds), 10.38 points below recipe R0 (95 % CI −11.03 to −9.73), and ECN (one seed, 199.4 minutes) reaches 43.44 %, 5.04 points below R0. Both predictions recorded before the data failed: a gain of at least +2.0 points for ResNet-tiny (60 % probability assigned) and a gain of at least +1.0 for ECN (55 %). The teacher, a ResNet-18 trained for 150 epochs, reaches 56.11 % on the test set; the loss is larger than on CIFAR-100 (Table A8), and a possible reason, which we did not test, is that a student of about 110 k parameters cannot imitate a teacher that far above it on 200 classes. Together with Table A7 and Table A8, this makes three settings, 5 k to 15 k parameters on CIFAR-10, 128 k parameters on CIFAR-100 and 110 k parameters on Tiny-ImageNet, in which the recipe lowers accuracy; it raised accuracy only for networks of 219 k parameters and more on CIFAR-100 and for PLS-Net on CIFAR-10 (Section D.3).

Table A9. Tiny-ImageNet at 32×32 (200 classes; RTX 5060, bf16, recipe R0, 200 epochs; mean ± SD over three seeds unless noted). The last column is the final recipe (distillation, CutMix, train+validation images).

| Model | Parameters | Test accuracy (%) | Training time (min) | Ratio to ResNet-tiny | Final recipe (%) |
|---|---|---|---|---|---|
| ResNet-tiny (w = 18) | 112,016 | 43.36 ± 0.05 | 10.3 | 1.00 | 32.98 ± 0.27 |
| RepNet (w = 19) | 116,898 | 43.49 ± 0.20 | 12.3 | 1.19 | – |
| ResNet-8 | 87,400 | 41.19 ± 0.45 | 5.1 | 0.49 | – |
| MobileNetV3-small (0.15×) | 80,872 | 37.77 ± 0.22 | 6.2 | 0.60 | – |
| ECN (block 5, 7/8, 29 ch.) | 109,431 | 48.48 ± 0.19 | 154.2 | 14.93 | 43.44 (n = 1) |
| PLS-Net, variant 55 (16/48/48; narrowed to fit 200 classes) | 106,280 | 42.68 ± 0.39 | 7.3 | 0.70 | – |

### C.4. Negative results and failed predictions

Eleven modifications of ECN screened at 10 k parameters did not pass confirmation; 400 epochs raised ECN by +0.41 (interval −0.01 to +0.83, unresolved); distillation did not help a 40 k-parameter network; the final recipe lowered ECN's accuracy at 5 to 15 k parameters (Table A7). Table A10 lists pre-specified predictions and their outcomes.

Table A10. Selected pre-specified predictions and their outcomes.

| Prediction (recorded before the data) | Outcome |
|---|---|
| MobileNetV3-small trains 3 to 10 times slower than the dense models | **Failed**: 0.79 times |
| ResNet-8 is not slower than the dense models (0.6 to 1.5 times) | Met: 0.78 times |
| ResNet-8 is 1 to 3 points less accurate than ResNet-tiny | Missed by 0.02: 0.98 points |
| CUDA graphs remove less than 30 % of ECN's eager time at batch 256 | Met: eager/graph 1.02 |
| CUDA graphs remove more than 60 % of ResNet-tiny's time at batch 64 | Met by 0.008 on the RTX 5060 (2.51); **failed** on the GTX 1650 (1.00) |
| The ECN time-per-MAC penalty does not grow with resolution | **Failed**: it grew by 26 % |
| ECN executes at least 5 times more operations than ResNet-tiny | Met: 7.6 times |
| ECN is at least 5 times slower on CPU | Met: 7.8 and 7.5 times |
| The recipe lifts ECN at 219 k above the published figure (pre-specified rule) | Met: lower bound 74.57 against 73.70 |
| Volume-based blind prediction of epoch-time ratios within a factor of 1.5 | 2 of 2 so far; MACs 1 of 2 |
| ECN at 117 k parameters (three seeds): accuracy 91.9 ± 0.5 %, training time about 232 min ± 3 %, dense networks 1.2 to 1.9 points below ECN, so that the accuracy criterion of rule (4) fails while the speed criterion holds | Met: 92.01 %, 231.9 min, 1.81 and 1.72 points; accuracy criterion fails, speed criterion holds (ρ = 11.6 and 10.5) |
| Time to 85 %: ResNet-8 is fastest | Met by the rule (0.3 min against 0.7 min for ResNet-tiny), but the times at this target are upper bounds set by the 25-epoch schedule |
| Time to 88 %: ResNet-tiny or RepNet is fastest and ResNet-8 second | Met in the point ordering (RepNet 0.8, ResNet-8 0.8, ResNet-tiny 0.9 min); the differences are within noise and no family is called fastest |
| Only ResNet-tiny and RepNet (and ECN) reach 90 % in 200 epochs; MobileNetV3-small does not reach 88 %; MobileNetV2, ShuffleNetV2 and GhostNet do not reach 90 % | **Partly failed**: MobileNetV2 reaches 90.42 % with all seeds; the other statements were met |
| Training-time ratios to ResNet-tiny at 200 epochs on the RTX 5060 lie within a factor 1.5 of the graph-step ratios for at least five of six families | Met: six of six, within 8 % |
| Screening of seven PLS-Net variants at 25 epochs (eight predictions on the time of v1, the speed order of v4, v5 and v6, the validation accuracy of v1, the benefit of sharing, the loss from the space-to-depth stem and the two best variants) | Met: seven of eight; **failed**: a bottleneck or space-to-depth variant was not among the two best on validation (they were v1 and v4) |
| Second round and confirmation of PLS-Net (ten predictions, among them a 200-epoch accuracy of the top variant at least 0.5 points above ResNet-tiny) | Met: six of ten; **failed**: the three accuracy thresholds at 200 epochs and the one at 100 epochs, all too optimistic (v12: 90.51 % at 200 epochs against the predicted 90.68 % or more) |
| Controls of PLS-Net (XN5; eight predictions: time ratio of v1 to v2, alignment explaining the time gap, repetition paying, v1 and v12 against the aligned dense network, accuracy of the aligned network and of v1 at 200 epochs) | Met: six of eight; **failed**: the time ratio of v1 to v2 was 1.12 at 25 epochs (predicted 1.2 to 1.5 at every schedule); v12 was partly ahead of the aligned network (the most likely prediction was not ahead) |
| Other cost axes of PLS-Net (six predictions: batch-1 GPU latency, CPU latency, step time, number of operations, energy against time, step time against activation volume) | Met: five of six; **failed**: v1 executes 1.35 times as many compute operations as ResNet-tiny, not at least 1.4 times |
| Benchmark on eight further datasets (XW; eight predictions: the time ratio of PLS-Net v1 to ResNet-tiny, the time ratio of ECN, ResNet-8 as the fastest model, saturation on MNIST, the dominance classes of v1 and rule K2, the accuracy of ECN, the Friedman test with the ranks, balanced accuracy) | Met: six of eight; **partly failed**: prediction 6 (ECN more than 0.3 points above ResNet-tiny on CIFAR-100 and on six of eight datasets, as predicted, but 0.55 points ahead on KMNIST, not within 0.3 together with MNIST); **failed**: prediction 5 (v1 in class D or D+ on four of the eight datasets, not six; rule K2 partly and not fully supported; class T and not D+ on CIFAR-100) |
| Strengthening program (XQ, XW4, XC, XP, XS, XK, XF; 27 predictions: the width sweep, the controls on all datasets, the replication with new seeds, the position of the repetition, the robustness, the final recipe on PLS-Net and the replication on the GTX 1650) | Met: nineteen of twenty-seven; **failed**: rule K5 (v1 better than the aligned dense network on four of nine datasets, predicted at least six) and rule K6 (the repetition helps on three of nine, predicted at least five), both partly supported; the accuracy gain of the repetition at 200 epochs (XP: difference −0.01 against a predicted positive lower bound; verdict partly supported); a mean accuracy of at least 92.0 % for v1 with the final recipe (91.66 %); the three accuracy predictions of XF (v1 better than v2 and than the aligned dense network on the GTX 1650, a mean accuracy of at least 90.5 %: 90.44 %) |
| MobileNetV2, ShuffleNetV2 and GhostNet at 117 k on the GTX 1650 (lower accuracy than ResNet-tiny by 0.5 to 4 points; slower by 2 to 8 times, and all three by more than 1.5 times; faster than ECN) | **Partly failed**: MobileNetV2 was 0.43 points above ResNet-tiny (the other two were 0.85 and 2.34 below); the time ratios were 2.47, 1.09 and 1.21, so only MobileNetV2 was 2 to 8 times slower and the three were not all above 1.5; all three were faster than ECN |
| The 10 k slot on the GTX 1650 (RepNet and ResNet-tiny need 3 to 8 times less training time than ECN; their accuracy within 1.5 points of ECN, judged uncertain; ThriftyRes slower than ECN) | Met for the time ratios (6.15 and 6.60) and for ThriftyRes (2.2 times slower than ECN); **failed** for the accuracy condition (−8.15 and −7.48 points) |
| ECN (one seed) is the fastest family to no accuracy target in the time-to-accuracy experiment (97 %) | Met: a dense network was the fastest at every target (ResNet-8 at 85 %, RepNet at 88 %, 89 % and 90 %) |
| Tiny-ImageNet (five predictions: the time ratio of ECN to ResNet-tiny between 5 and 15; ECN 0 to 3 points above ResNet-tiny and RepNet; ResNet-8 at 0.6 to 1.5 times the time and 1 to 5 points lower; MobileNetV3-small at 3 to 10 times the time) | Met: two of five (14.93 times; ResNet-8 2.17 points lower); **failed**: ECN was 5.12 and 4.99 points above, ResNet-8 took 0.49 of the time and MobileNetV3-small 0.60 |
| The factorial ablation of the recipe (five predictions: distillation alone and CutMix alone at least +0.5; the full recipe +2.5 to +4.5; the extra images 0 to +1.0; an interaction below 1.0) | Met: two of five (the extra images +0.32; interaction −0.02); **failed**: distillation alone −3.38, CutMix alone −3.04 and the full recipe −6.06 points |
| The recipe on Tiny-ImageNet (ResNet-tiny at least +2.0; ECN at least +1.0) | **Failed** both: −10.38 and −5.04 points |
| PLS-Net v55 on Tiny-ImageNet (XD2; eight predictions: the time ratio to ResNet-tiny, the accuracy within one point of ResNet-tiny, class D or D+, a lower bound above zero, ECN at least 3 points above, and the margins over ResNet-8 and MobileNetV3-small) | Met: six of eight; **failed**: the class against ResNet-tiny was T, and the lower bound of the difference (−1.64) was below zero |
| Second search for a better PLS-Net (XJ1; seven predictions, of which one could be scored: a variant meets the selection rule, assigned 30 %) | **Failed**: no variant met the rule |
| Accuracy at equal training time on nine datasets (XW5; five predictions: rule E1 supported, rule E2 supported, the time of v1 inside the interval of the rival on every dataset, a difference of at most 0.2 points on MNIST, v1 ahead of ResNet-tiny on CIFAR-10 and CIFAR-100) | Met: two of five (MNIST −0.01 and +0.05; CIFAR-10 and CIFAR-100 ahead); **failed**: E1 and E2 were each ahead on five of nine datasets, not the seven required (partial support, which had been given 30 % and 35 %), and five comparisons could not be evaluated |
| PLS-Net narrowed to the 5 k-parameter slot (XU; seven predictions: accuracy of at least 78 % and of at least 80 %, within one point of ECN, above both dense networks, training time not above that of ResNet-tiny and below a fifth of that of ECN, at least six iterations in the selected variant) | Met: three of seven (time against ResNet-tiny, a tie in practice; time against ECN; six iterations); **failed**: 76.0 % was below 78 % and 80 %, 6.05 points below ECN, and tied with the dense networks (not above both) |

## Appendix D. PLS-Net: development, controls and extensions

### D.1. An exploratory design aimed at accuracy per training time (PLS-Net)

**Design.** Section B.5 explains ECN's cost by the activations written by its repeated shared block at full resolution: one iteration at 8×8 writes a sixteenth of the activations of one iteration at 32×32 with the same number of channels. We therefore built a design that repeats a block where repetition is cheap. PLS-Net (Pyramid, Late-Share) uses few channels at 32×32 and 16×16 and, at 8×8, one residual block whose weights are shared over n iterations, with separate batch-normalisation parameters for each iteration and a zero-initialised last scale [53]; widths are multiples of 16. Twelve variants with 103,898 to 113,882 inference parameters (all within the limit of 117,450) differ in the number of iterations (1 to 5), a block at 32×32, a space-to-depth stem, a bottleneck shared block, and sharing also at 16×16. The mechanism is not new: weight sharing between the residual blocks of a stage [16], recurrent residual networks with time-specific normalisation [17], the finding that late residual blocks refine features iteratively [18], iterative and recursive reuse of modules [19–22] and weight-shared tiny networks [1,2] are close relatives (Section A.6). We found no study that confines sharing to the lowest-resolution stage under a training-time budget, but a search of this size cannot show that none exists. PLS-Net is our own design and this section is exploratory.

**Protocol.** The study was specified in the project log after the XT results were known and before any PLS-Net run (pre-specified, not registered). Seven variants were screened at 25 epochs with one seed and ranked on validation accuracy; the two best (v1 and v4) were then run with three seeds at 25, 50 and 100 epochs. A second round of five variants was screened in the same way, and the variant with the highest validation accuracy over both rounds, excluding the space-to-depth variants that had already lost on validation (v12, 107,442 parameters; 88.84 % against 88.80 % for v1, a margin of 0.04 points that lies within the 0.04 to 0.38 points by which test accuracy changed when the same configuration and seed were repeated), was run with three seeds at 25, 50, 100 and 200 epochs. The comparators are the XT runs of Section B.3 (same GPU, recipe R0, data and schedules; three seeds, ECN one seed).

**Pre-specified outcomes.** Under the pre-specified "promising" rule (reach ResNet-tiny's mean accuracy at 50 epochs in at most 0.75 of its training time, or exceed it by 0.5 points at 100 epochs within 1.3 times its time), v1 and v12 pass the first condition (89.81 % and 89.43 % against 89.15 %, at 0.59 and 0.54 times the time), v4 misses it by 0.007 points, and no variant passes the second (+0.42, −0.05 and −0.47 points for v1, v12 and v4). v12, the variant chosen for confirmation, does not meet the pre-specified dominance rule at 200 epochs: its mean accuracy is 90.51 % against 90.18 % for ResNet-tiny (difference +0.33 points, 95 % CI −0.03 to +0.69), whereas the rule required +0.5 points, a positive lower bound and the same direction at 100 epochs, where the difference is −0.05 points; its training time is 0.54 times that of ResNet-tiny. Applied post hoc to v1, which was not the pre-specified variant, the rule is met at 200 epochs (+0.54 points, 95 % CI +0.39 to +0.70, 0.60 times the time, and +0.42 points at 100 epochs); because v1 was singled out among twelve variants after its test accuracy was known, this is a descriptive result and not a confirmation. Of the ten predictions recorded before the second round six were met; the four that failed were accuracy predictions at 100 and 200 epochs and all were too optimistic (Table A10).

Table A11. Exploratory design study (PLS-Net) against the XT comparators: test accuracy in % (training time in min) at four schedules, and time in min to reach 89 % and 90 % test accuracy (Eq. 3; mean ± SD over three seeds; RTX 5060, bf16, CIFAR-10, recipe R0). "–": not reached by every seed; "≤": the 25-epoch schedule already reaches the target; ECN: one seed; "not run": the schedule was not part of the pre-specified confirmation.

| Model | Parameters | 25 epochs | 50 epochs | 100 epochs | 200 epochs | Time to 89 % | Time to 90 % |
|---|---|---|---|---|---|---|---|
| ResNet-tiny | 109,260 | 87.38 (0.69) | 89.15 (1.35) | 90.04 (2.70) | 90.18 (5.39) | 1.28 ± 0.07 | 2.92 ± 0.79 |
| RepNet | 113,230 | 87.76 (0.70) | 89.37 (1.35) | 90.21 (2.71) | 90.16 (5.41) | 1.17 ± 0.09 | 2.52 ± 0.72 |
| ResNet-8 | 75,050 | 86.05 (0.32) | 87.68 (0.62) | 88.56 (1.24) | 89.18 (2.48) | 1.88 ± 0.28 | – |
| MobileNetV3-small | 87,274 | 82.85 (0.47) | 84.71 (0.81) | 86.26 (1.63) | 87.65 (3.25) | – | – |
| MobileNetV2 | 116,074 | 86.72 (1.26) | 88.88 (2.41) | 90.07 (4.82) | 90.42 (9.64) | 2.59 ± 0.27 | 4.82 ± 0.84 |
| ShuffleNetV2 | 115,420 | 85.91 (0.70) | 88.02 (1.36) | 89.05 (2.72) | 89.53 (5.45) | 2.65 ± 0.47 | – |
| GhostNet | 112,486 | 84.21 (1.44) | 85.95 (2.71) | 87.12 (5.41) | 88.16 (10.81) | – | – |
| ECN (one seed) | 108,762 | 89.55 (10.55) | 91.35 (20.77) | 91.64 (41.54) | 91.84 (83.03) | ≤ 10.55 | 12.50 |
| PLS-Net v1 | 113,162 | 88.48 (0.41) | 89.81 (0.79) | 90.45 (1.58) | 90.73 (3.22) | 0.52 ± 0.04 | 0.97 ± 0.16 |
| PLS-Net v4 | 108,522 | 87.98 (0.27) | 89.15 (0.53) | 89.57 (1.05) | not run | 0.49 ± 0.04 | – |
| PLS-Net v12 | 107,442 | 88.15 (0.37) | 89.43 (0.73) | 89.99 (1.45) | 90.51 (2.89) | 0.58 ± 0.03 | 1.56 ± 0.41 |
| PLS-Net v2 (no repetition) | 112,650 | 87.71 (0.37) | 89.14 (0.65) | 89.84 (1.31) | 90.39 (2.60) | 0.62 ± 0.05 | – |
| Aligned ResNet (16, 32, 80) | 103,770 | 86.99 (0.36) | 88.38 (0.68) | 89.30 (1.36) | 89.99 (2.72) | 1.08 ± 0.06 | – |

**Accuracy per training time.** We then asked, post hoc, how the variants compare with the XT families when training time is the budget (Tables A11 and A12, Fig. A4). To reach 89 % test accuracy, v1, v4 and v12 need 0.52, 0.49 and 0.58 min against 1.17 min for RepNet, the fastest of the XT families, and 1.28 min for ResNet-tiny (ratios 2.0 to 2.4; lower bounds of the Welch intervals for the log ratio 1.7 to 2.0). To reach 90 %, v1 needs 0.97 ± 0.16 min against 2.52 ± 0.72 min for RepNet (ratio 2.5, lower bound 1.4), v12 needs 1.56 ± 0.41 min (ratio 1.6, lower bound 0.8, not decisive) and v4 does not reach 90 %. At equal training time, between 0.4 and 0.8 min the variants are 1.5 to 1.9 points more accurate than the best XT family at that time (all intervals exclude zero), v1 and v4 are 0.8 to 0.9 points more accurate at about 1.0 to 1.6 min, and v12 is 0.3 to 0.5 points more accurate at 1.5 to 2.9 min with intervals that include zero. Ten of the eleven PLS-Net points lie on the non-dominated front of the measured means (the eleventh, v4 at 100 epochs, is dominated by v1 at 50 epochs) and no point of a dense XT family does; above 91 % only ECN appears (91.35 % after 20.8 min). With 200 epochs, v1 reaches 90.73 % in 3.22 min, 0.54 points above ResNet-tiny (95 % CI +0.39 to +0.70) in 0.60 times its time.

Table A12. Accuracy at equal training time (post hoc): PLS-Net accuracy minus the accuracy of the best XT family at the same time. Each seed's accuracy is interpolated linearly in log time between its schedules; differences are in percentage points with Welch 95 % intervals over three seeds; ECN is not a comparator at these times.

| PLS-Net variant | Epochs | Time (min) | Accuracy (%) | Best XT family at that time | Its accuracy (%) | Difference (95 % CI) |
|---|---|---|---|---|---|---|
| PLS-Net v1 | 25 | 0.41 | 88.48 | ResNet-8 | 86.65 | +1.83 (+1.09 to +2.57) |
| PLS-Net v1 | 50 | 0.79 | 89.81 | RepNet | 88.04 | +1.77 (+1.17 to +2.36) |
| PLS-Net v1 | 100 | 1.58 | 90.45 | RepNet | 89.56 | +0.90 (+0.37 to +1.42) |
| PLS-Net v1 | 200 | 3.22 | 90.73 | RepNet | 90.20 | +0.53 (−0.09 to +1.16) |
| PLS-Net v4 | 25 | 0.27 | 87.98 | no XT family covers this time | – | – |
| PLS-Net v4 | 50 | 0.53 | 89.15 | ResNet-8 | 87.28 | +1.87 (+1.31 to +2.43) |
| PLS-Net v4 | 100 | 1.05 | 89.57 | RepNet | 88.75 | +0.82 (+0.32 to +1.32) |
| PLS-Net v12 | 25 | 0.37 | 88.15 | ResNet-8 | 86.42 | +1.73 (+0.91 to +2.55) |
| PLS-Net v12 | 50 | 0.73 | 89.43 | ResNet-8 | 87.88 | +1.55 (+0.99 to +2.11) |
| PLS-Net v12 | 100 | 1.45 | 89.99 | RepNet | 89.45 | +0.54 (−0.10 to +1.18) |
| PLS-Net v12 | 200 | 2.89 | 90.51 | RepNet | 90.20 | +0.31 (−0.30 to +0.92) |

![Fig. A4. Test accuracy against training time as in Fig. A1 with PLS-Net v1, v4 and v12 added in red (RTX 5060, bf16, CIFAR-10, recipe R0; mean ± SD over three seeds, ECN one seed). The dashed line joins the non-dominated points of the measured means; no model lies between its points. Open symbols with thin dashed lines: the controls of Table A13 (PLS-Net without repetition, and the aligned dense network), which are not part of the front. Post hoc and exploratory.](docs/figures_paper/fig6_accuracy_per_time.png){w=6.0}

**What this does not show.** Two features limit what this result means. First, the PLS-Net widths are multiples of 16, whereas ResNet-tiny and RepNet use 19 and 20 channels, which are not multiples of 8 and may therefore miss the fast tensor-core kernels in bf16. In the XT data ResNet-tiny (19 channels) needs 2.17 times the training time of ResNet-8 (16 channels; its shortcuts differ) for 1.19 times the activation volume, and v1 has almost the activation volume of ResNet-tiny (0.337 against 0.326 million elements per image) but needs 0.59 times its time, so the activation-volume account of Section B.5 does not explain this speed advantage and channel alignment is a competing explanation (Table 5 supports it: an aligned dense network trains as fast as v1). Second, v1, v4 and v12 were selected among twelve variants on the validation accuracy of a single seed, the comparison with the XT families is post hoc, and everything rests on one dataset, one GPU and a recipe that was tuned for none of the models. The pre-specified control experiments of Table A13 address the first point: a variant with the same parameters and no repetition (v2), an aligned dense ResNet of 103,770 parameters with widths 16, 32 and 80, and v1 at 200 epochs. The controls, whose rules and predictions were recorded before the data, give the following. Repetition pays (K1: yes): at equal training time v1 is 0.48 points (95 % CI 0.14 to 0.81) more accurate than v2 at the 50-epoch schedule and 0.45 points (0.12 to 0.79) at the 100-epoch schedule, for 1.12 to 1.24 times the training time of v2 at the same schedule. The speed advantage over ResNet-tiny is mostly alignment (K3): the aligned dense network needs 0.50 times the time of ResNet-tiny at 100 epochs. At equal training time v1 is ahead of the aligned dense network (K2: +1.23 and +1.00 points, both intervals above zero) and v12 is partly ahead (+0.97 and +0.62 points; the second interval, −0.10 to +1.35, includes zero). The claim that we make is therefore limited: among the models tested, PLS-Net gives the best accuracy per training time up to 90.7 %, because it repeats a block where activations are few, whereas its speed advantage over ResNet-tiny and RepNet is mostly that of aligned widths and is not a property of weight sharing. Of the eight predictions recorded for these controls six were met; the time ratio of v1 to v2 was 1.12 at 25 epochs (predicted 1.2 to 1.5 at every schedule), and v12 was partly ahead (the most likely prediction was not ahead).

Table A13. Control experiments (XN5; pre-specified in the project log before the data): accuracy of A minus accuracy of B at equal training time, at the 50- and 100-epoch schedules of A (interpolation as in Table A12). K1: repetition at 8×8 pays when the lower bound of the interval is above zero at both schedules; K2: PLS-Net is ahead of the aligned dense network under the same condition.

| Comparison (A against B at equal training time) | A − B at 50 epochs (95 % CI) | A − B at 100 epochs (95 % CI) | Outcome of the pre-specified rule |
|---|---|---|---|
| PLS-Net v1 against v2, no repetition (rule K1) | +0.48 (+0.14 to +0.81) | +0.45 (+0.12 to +0.79) | yes (lower bound above zero at 2 of 2 schedules) |
| PLS-Net v1 against the aligned ResNet (rule K2) | +1.23 (+0.84 to +1.61) | +1.00 (+0.78 to +1.23) | ahead (lower bound above zero at 2 of 2 schedules) |
| PLS-Net v12 against the aligned ResNet (rule K2) | +0.97 (+0.48 to +1.45) | +0.62 (−0.10 to +1.35) | partly ahead (lower bound above zero at 1 of 2 schedules) |

**Other cost axes.** Table 5 adds the cost axes that the training experiments do not cover, measured in one session on the idle RTX 5060 (deployed models with random weights, 32×32 input). Against ECN at equal parameters (107,442 to 113,162 against 108,762), the three PLS-Net variants need 24 to 34 times less time per training step (CUDA graph, batch 256: 4.1 to 5.9 ms against 140.5 ms), 26 to 40 times less energy for 100 epochs (3.4 to 5.1 kJ against 136.2 kJ; ECN one seed), and have 5.6 to 8.7 times lower batch-1 GPU latency in fp32 eager mode, 5.2 to 6.8 times lower with fp16, channels-last and a CUDA graph, and 6.8 to 9.4 times lower single-thread CPU latency. Against the dense networks the picture reverses at inference: PLS-Net executes 1.35 times as many compute operations per training step as ResNet-tiny (163 against 121), its batch-1 GPU latency in eager mode is 1.2 to 1.8 times that of ResNet-tiny and 2.7 times that of RepNet for v1, and it is similar to ResNet-tiny with a CUDA graph (0.95 to 1.21 times), so PLS-Net is not faster to run than the dense networks. The aligned dense network of 103,770 parameters trains as fast as v1 (5.5 against 5.9 ms per step) and runs faster (0.80 against 1.31 ms on one CPU thread; 0.07 against 0.13 ms with a CUDA graph), and v2, which has the same widths and no repetition, needs 5.4 ms against 5.9 ms for v1: the three repetitions at 8×8 add about 9 % to a training step. The speed advantage of PLS-Net over ResNet-tiny therefore belongs to the aligned widths and not to weight sharing. The activation-volume account of Section B.5 does not predict it either: the measured step-time ratios to ResNet-tiny (0.54, 0.37 and 0.47 for v1, v4 and v12) are about half (0.48 to 0.55) of the ratios predicted from volume (1.03, 0.68 and 0.99), outside the factor of 1.5 used for the blind predictions of Section B.5. Six predictions about these axes were recorded before the measurements; five were met, and the sixth (at least 1.4 times as many compute operations as ResNet-tiny) was missed at 1.35.

### D.2. A benchmark on ten public image-classification datasets

A reader may fairly ask whether the findings of Sections B.2 to D.1 are a property of CIFAR-10. We therefore extended the benchmark to ten public datasets (Table A14): CIFAR-10 and CIFAR-100 [38], Tiny-ImageNet at 32×32 [50] (Section C.3), three grey-scale sets (MNIST [40], KMNIST [41] and Fashion-MNIST [39]), digits and traffic signs photographed in the street (SVHN [42] and GTSRB [44]), satellite images (EuroSAT [43]) and blood-cell micrographs (BloodMNIST, from MedMNIST v2 [45] and the blood-cell dataset of Acevedo et al. [46]). The datasets, the models, the recipe, the decision rules and the predictions were fixed in the project log before any run of this benchmark (pre-specified; Section A.5). The benchmark serves several purposes at once: it tests whether the cost penalty of ECN seen on CIFAR-10 holds on other data (rule K4), whether the advantage of PLS-Net over ResNet-tiny generalises (rules K1 and K2), and how the efficient families rank in accuracy (rule K3). The recipe is R0 of Section A.2 without tuning for any dataset. On each of eight datasets (all except CIFAR-10 and Tiny-ImageNet) the six core models of Section B.3 (ResNet-tiny, RepNet, PLS-Net v1 and v12, ResNet-8 and MobileNetV3-small) are trained for 50 epochs with three seeds, and ECN with one seed. The widths of the scalable families are the largest that fit the parameter limit of the dataset (117,450; 129,060 for CIFAR-100, as in the ablation of Section C.1), computed with the input channels and the number of classes of the dataset, and every model is within the limit. Horizontal flipping is switched off for MNIST, KMNIST, SVHN and GTSRB, because mirroring changes the meaning of digits, characters and signs. The values for CIFAR-10 are those of Sections B.3 and D.1 (same GPU and recipe). PLS-Net is not tested on Tiny-ImageNet, where both variants exceed the parameter limit at 200 classes (about 125 k and 118 k parameters); the extension of Section E.2 tests PLS-Net on Tiny-ImageNet under a limit raised to 133,272 parameters for that dataset.

Table A14. Public image-classification datasets of the benchmark: classes, input size, split, augmentation and parameter limit of the models. Validation sets are held out from the official training sets; test sets are official except for EuroSAT, which has no official split.

| Dataset | Classes | Input (C×H×W) | Train / validation / test | Augmentation | Parameter limit | Note |
|---|---|---|---|---|---|---|
| CIFAR-10 | 10 | 3×32×32 | 45,000 / 5,000 / 10,000 | crop + flip | 117,450 | – |
| CIFAR-100 | 100 | 3×32×32 | 45,000 / 5,000 / 10,000 | crop + flip | 129,060 | – |
| Tiny-ImageNet (32×32) | 200 | 3×32×32 | 90,000 / 10,000 / 10,000 | crop + flip | 117,450 | separate protocol (XD, XR) |
| Fashion-MNIST | 10 | 1×28×28 | 54,000 / 6,000 / 10,000 | crop + flip | 117,450 | – |
| MNIST | 10 | 1×28×28 | 54,000 / 6,000 / 10,000 | crop | 117,450 | – |
| KMNIST | 10 | 1×28×28 | 54,000 / 6,000 / 10,000 | crop | 117,450 | Japanese characters |
| SVHN | 10 | 3×32×32 | 66,257 / 7,000 / 26,032 | crop | 117,450 | no extra images; unbalanced (4,194 to 12,519 per class) |
| EuroSAT | 10 | 3×32×32 | 19,440 / 2,160 / 5,400 | crop + flip | 117,450 | no official split: stratified 80/20 (ours); 64 to 32 px |
| GTSRB | 43 | 3×32×32 | 23,976 / 2,664 / 12,630 | crop | 117,450 | 26,640 training images of the torchvision archive; sign region cropped; unbalanced (132 to 1,361) |
| BloodMNIST | 8 | 3×28×28 | 11,959 / 1,712 / 3,421 | crop + flip | 117,450 | MedMNIST v3 at 28×28; unbalanced (844 to 2,340) |

Rule K1 compares, on each dataset, a PLS-Net variant A with ResNet-tiny B at 50 epochs: Δ is the difference of the mean test accuracies with a Welch 95 % interval over the three seeds, and ρ the ratio of the mean training times with a Welch 95 % interval on the logarithm of the times. The class is D+ (dominates and is more accurate) if the upper bound of ρ is below 0.85 and the lower bound of Δ is above zero; D (dominates) if the upper bound of ρ is below 0.85 and the lower bound of Δ lies between −0.5 and 0; T (trade-off) if the upper bound of ρ is below 0.85 and the lower bound of Δ is below −0.5; and N (not faster) otherwise. Rule K2 calls the statement "PLS-Net v1 dominates ResNet-tiny across datasets" supported if v1 is in class D or D+ on at least seven of the nine datasets with PLS-Net data (the eight of the benchmark and CIFAR-10), partly supported on five or six, and not supported on four or fewer. Rule K3 is a Friedman test on the mean test accuracies of the six core models over the nine datasets with the Nemenyi critical difference (α = 0.05; k = 6; N = 9: 2.51 ranks). Rule K4 is descriptive: the ratio of the training time of ECN (one seed) to that of ResNet-tiny and the difference in accuracy. Balanced accuracy, the mean recall per class computed from the stored predictions, is reported for the unbalanced datasets (SVHN, GTSRB and BloodMNIST).

**Results at 50 epochs.** Training time follows the network and hardly the dataset (Table A16, Fig. A5). PLS-Net v1 needs 0.58 to 0.64 times the training time of ResNet-tiny on the nine datasets (0.59 on CIFAR-10) and v12 needs 0.54 to 0.58 times; ResNet-8 is the fastest model per epoch on all eight datasets of the benchmark.

Accuracy differences are small (Table A15). The mean difference between v1 and ResNet-tiny over the nine datasets is +0.32 points and it is not negative on eight of them (a descriptive summary that is not one of the decision rules). Rule K1 (Table A17) places v1 in class D+ on CIFAR-10 (Δ = +0.66 points, 95 % CI +0.28 to +1.03), KMNIST (+0.46; +0.20 to +0.73) and SVHN (+0.28; +0.15 to +0.41), and in class D on Fashion-MNIST (+0.20; −0.25 to +0.66) and MNIST (+0.01; −0.11 to +0.12). It is in class T on CIFAR-100 (+0.05; −1.76 to +1.87), EuroSAT (+0.50; −2.58 to +3.58) and GTSRB (+0.79; −0.51 to +2.10), and in class N on BloodMNIST (−0.05; −0.74 to +0.64). The class T of these three datasets reflects imprecision and not a lower mean: the point estimates are positive, and the lower bounds fall below −0.5 because the three seeds of ResNet-tiny scatter widely (standard deviation 1.25 points on EuroSAT, 0.75 on CIFAR-100 and 0.64 on GTSRB). The class N of BloodMNIST comes from timing noise: the runs last 10 to 20 s and the interval of ρ (0.64; 0.39 to 1.04) reaches 0.85. Under rule K2, v1 is in class D or D+ on five of the nine datasets, so the statement that PLS-Net v1 dominates ResNet-tiny across datasets is only partly supported; the rule required seven. For v12 the count is six of nine (descriptive).

Rule K3: the Friedman test on mean accuracy rejects equality (χ² = 27.29, p < 0.001). The mean ranks are 2.00 for v1, 2.11 for v12, 3.28 for ResNet-tiny and for RepNet, 4.56 for ResNet-8 and 5.78 for MobileNetV3-small. With a critical difference of 2.51 ranks, v1 differs from ResNet-8 and from MobileNetV3-small and v12 differs from MobileNetV3-small, whereas neither PLS-Net variant is separated from ResNet-tiny or RepNet (the rank difference between v1 and ResNet-tiny is 1.28). Balanced accuracy is below accuracy for every model on SVHN and on BloodMNIST (Table A15).

Rule K4 (descriptive; ECN has one seed): ECN needs 13.9 to 17.2 times the training time of ResNet-tiny on the nine datasets and is more accurate than ResNet-tiny by 0.06 points on MNIST, 0.26 on SVHN, 0.38 on BloodMNIST, 0.55 on KMNIST, 0.61 on Fashion-MNIST, 1.49 on EuroSAT, 1.92 on GTSRB, 2.20 on CIFAR-10 and 3.31 on CIFAR-100. Against PLS-Net v1 the accuracy margin of ECN is smaller, from −0.02 points on SVHN to +3.25 on CIFAR-100 (median +0.43), at 24 to 29 times the training time: on five of the nine datasets (Fashion-MNIST, MNIST, KMNIST, SVHN and BloodMNIST) PLS-Net v1 is within 0.45 points of ECN.

Of the eight predictions recorded before the data (Table A10), six were met: the time ratio of v1 to ResNet-tiny (between 0.45 and 0.75 on all eight datasets) and that of ECN (at least 8 on all of them), ResNet-8 as the fastest model per epoch, the saturation on MNIST, the Friedman test with the ranks, and balanced accuracy below accuracy. One was partly met: ECN exceeded ResNet-tiny by more than 0.3 points on CIFAR-100 and on six of eight datasets, as predicted, but it was 0.55 points ahead on KMNIST, outside the predicted 0.3 for MNIST and KMNIST. One failed, prediction 5: v1 reached class D or D+ on four of the eight datasets (the prediction was at least six), rule K2 was only partly supported, and v1 was in class T and not D+ on CIFAR-100.

**Reading and limits.** The speed ratio is the same on all datasets, as expected of a time that follows the network. It should not be credited to weight sharing: the aligned dense network of Section D.1 trains in 0.50 of the time of ResNet-tiny, and the benchmark compares v1 with ResNet-tiny and not with that network (the controls on these datasets are the subject of Section D.3). The accuracy of v1 is never more than 0.8 points above that of ResNet-tiny, and the rule calls the difference positive only on CIFAR-10, KMNIST and SVHN. The recipe was not tuned for any dataset, so absolute accuracies (99.66 % for ResNet-tiny on MNIST, for example) are not the best attainable, and the saturated datasets (MNIST, Fashion-MNIST and BloodMNIST) cannot separate the models. EuroSAT has no official split (we drew a stratified 80/20 split), and EuroSAT and GTSRB were reduced to 32×32. The validation split of GTSRB was drawn at random from the training images, presumably with consecutive frames of the same sign on both sides: its accuracy (99.8 % on average) is far above that on the test set (96.8 %), and it was used for no decision. Three seeds give wide intervals when a model scatters, and ECN has one seed.

**The 200-epoch comparison.** Table A18 repeats the comparison of v1 with ResNet-tiny at 200 epochs (three seeds per side; descriptive, no decision rule was recorded for this stage). The time ratio stays between 0.56 and 0.60 on all nine datasets. Rule K1, applied at 200 epochs, gives class D+ on four datasets (CIFAR-10 +0.54, KMNIST +0.49, SVHN +0.46 and GTSRB +1.32 points), class D on four (Fashion-MNIST, MNIST, EuroSAT and BloodMNIST, with differences between −0.06 and +0.20) and class T on CIFAR-100 (+0.07 points, 95 % CI −0.86 to +1.01). That is eight datasets in class D or D+, against five at 50 epochs. The count at 50 epochs is the one that rule K2 fixed, so the verdict of that rule stays partly supported; the count at 200 epochs describes a longer schedule and does not replace it. The accuracy difference never exceeds 1.4 points and is largest on GTSRB, and on CIFAR-100, the dataset with the most classes among the nine that v1 can fit, v1 is not more accurate than ResNet-tiny at either schedule.

**The depthwise baselines.** MobileNetV2, ShuffleNetV2 and GhostNet, scaled to the same parameter limit (three seeds, 50 epochs, the eight datasets other than CIFAR-10, which the earlier experiments cover; descriptive, no decision rule was recorded), take longer to train than PLS-Net v1 on every dataset: 2.99 to 3.46 times as long for MobileNetV2, 1.51 to 2.01 times for ShuffleNetV2 and 3.39 to 4.36 times for GhostNet. The time of PLS-Net v1 is that of its 50-epoch runs of Section D.6, made in the same state of the machine as the depthwise runs; with the times of the benchmark run before the restart of the computer on 12 November (Section D.3) the ratios would be 2.98 to 3.14, 1.47 to 1.82 and 3.31 to 3.96. In accuracy PLS-Net v1 is above MobileNetV2 on two datasets (Fashion-MNIST, +0.66 points, 95 % CI +0.20 to +1.12; BloodMNIST, +0.77, +0.59 to +0.95), above ShuffleNetV2 on three (Fashion-MNIST +0.81, EuroSAT +0.42 and BloodMNIST +0.51) and above GhostNet on five (CIFAR-100 +4.82, Fashion-MNIST +1.39, EuroSAT +0.71, KMNIST +0.38 and SVHN +0.21), and it is not distinguishable from them on the others. None of the 24 comparisons has a depthwise network significantly more accurate; the closest are ShuffleNetV2 on GTSRB (−0.51 points; −1.40 to +0.38) and MobileNetV2 on SVHN (−0.14; −0.29 to +0.01). The three networks are our implementations, scaled down from designs made for ImageNet. The result therefore says that at about 117 k parameters and on 28×28 and 32×32 images they are not a better choice than PLS-Net, and it does not say that the designs are poor.

Table A15. Test accuracy (%) of the benchmark at 50 epochs (RTX 5060, bf16, recipe R0; mean ± SD over three seeds, ECN one seed; balanced accuracy in the last rows).

| Dataset | ResNet-tiny | RepNet | PLS-Net v1 | PLS-Net v12 | ResNet-8 | MobileNetV3-small | ECN |
|---|---|---|---|---|---|---|---|
| CIFAR-10 | 89.15 ± 0.17 | 89.37 ± 0.23 | 89.81 ± 0.16 | 89.43 ± 0.06 | 87.68 ± 0.27 | 84.71 ± 0.17 | 91.35 (n = 1) |
| CIFAR-100 | 63.60 ± 0.75 | 62.54 ± 0.18 | 63.66 ± 0.11 | 62.76 ± 0.28 | 59.70 ± 0.28 | 58.18 ± 0.67 | 66.91 (n = 1) |
| Fashion-MNIST | 93.80 ± 0.06 | 93.80 ± 0.13 | 94.01 ± 0.20 | 93.69 ± 0.08 | 93.50 ± 0.15 | 92.57 ± 0.14 | 94.41 (n = 1) |
| MNIST | 99.66 ± 0.00 | 99.61 ± 0.02 | 99.67 ± 0.05 | 99.68 ± 0.03 | 99.67 ± 0.01 | 99.55 ± 0.06 | 99.72 (n = 1) |
| KMNIST | 98.19 ± 0.13 | 98.11 ± 0.08 | 98.65 ± 0.10 | 98.75 ± 0.08 | 98.07 ± 0.12 | 97.99 ± 0.07 | 98.74 (n = 1) |
| SVHN | 96.21 ± 0.03 | 96.09 ± 0.10 | 96.49 ± 0.06 | 96.58 ± 0.12 | 96.06 ± 0.06 | 95.83 ± 0.10 | 96.47 (n = 1) |
| EuroSAT | 96.66 ± 1.25 | 97.65 ± 0.11 | 97.16 ± 0.07 | 96.99 ± 0.13 | 97.12 ± 0.29 | 95.36 ± 0.17 | 98.15 (n = 1) |
| GTSRB | 96.59 ± 0.64 | 97.43 ± 0.18 | 97.38 ± 0.43 | 97.58 ± 0.31 | 95.25 ± 1.32 | 96.77 ± 0.55 | 98.51 (n = 1) |
| BloodMNIST | 97.28 ± 0.29 | 97.14 ± 0.24 | 97.23 ± 0.04 | 97.24 ± 0.04 | 96.98 ± 0.16 | 96.30 ± 0.95 | 97.66 (n = 1) |
| SVHN (balanced accuracy) | 95.98 | 95.85 | 96.36 | 96.48 | 95.81 | 95.48 | 96.40 |
| GTSRB (balanced accuracy) | 94.23 | 96.14 | 95.77 | 95.77 | 92.38 | 94.23 | 97.15 |
| BloodMNIST (balanced accuracy) | 97.13 | 96.98 | 97.12 | 97.14 | 96.68 | 95.80 | 97.52 |

Table A16. Training time (min) of the benchmark at 50 epochs (mean over three seeds; ECN one seed) and geometric mean of the ratio to ResNet-tiny over the nine datasets.

| Dataset | ResNet-tiny | RepNet | PLS-Net v1 | PLS-Net v12 | ResNet-8 | MobileNetV3-small | ECN |
|---|---|---|---|---|---|---|---|
| CIFAR-10 | 1.35 | 1.35 | 0.79 | 0.73 | 0.62 | 0.81 | 20.77 (n = 1) |
| CIFAR-100 | 1.30 | 1.37 | 0.81 | 0.75 | 0.63 | 0.82 | 20.65 (n = 1) |
| Fashion-MNIST | 1.24 | 1.26 | 0.74 | 0.70 | 0.58 | 0.82 | 17.33 (n = 1) |
| MNIST | 1.25 | 1.26 | 0.73 | 0.69 | 0.57 | 0.82 | 18.39 (n = 1) |
| KMNIST | 1.25 | 1.26 | 0.73 | 0.69 | 0.57 | 0.82 | 17.43 (n = 1) |
| SVHN | 2.00 | 2.01 | 1.17 | 1.09 | 0.92 | 1.22 | 30.40 (n = 1) |
| EuroSAT | 0.60 | 0.63 | 0.36 | 0.32 | 0.27 | 0.45 | 10.27 (n = 1) |
| GTSRB | 0.73 | 0.75 | 0.44 | 0.40 | 0.34 | 0.50 | 11.48 (n = 1) |
| BloodMNIST | 0.30 | 0.31 | 0.19 | 0.17 | 0.13 | 0.34 | 5.08 (n = 1) |
| Geometric mean of the ratio to ResNet-tiny | 1.00 | 1.03 | 0.60 | 0.55 | 0.46 | 0.70 | 15.41 |

Table A17. Pre-specified verdicts K1 of the benchmark: PLS-Net against ResNet-tiny at 50 epochs. Δ: accuracy of PLS-Net minus accuracy of ResNet-tiny, in points; ρ: training time of PLS-Net divided by that of ResNet-tiny; 95 % intervals in parentheses; class as defined in the text.

| Dataset | v1: Δ accuracy (95 % CI) | v1: ρ (95 % CI) | v1: class | v12: Δ accuracy (95 % CI) | v12: ρ (95 % CI) | v12: class |
|---|---|---|---|---|---|---|
| CIFAR-10 | +0.66 (+0.28 to +1.03) | 0.59 (0.58–0.59) | D+ | +0.28 (−0.10 to +0.66) | 0.54 (0.54–0.54) | D |
| CIFAR-100 | +0.05 (−1.76 to +1.87) | 0.62 (0.61–0.63) | T | −0.84 (−2.48 to +0.80) | 0.58 (0.57–0.59) | T |
| Fashion-MNIST | +0.20 (−0.25 to +0.66) | 0.59 (0.59–0.59) | D | −0.11 (−0.28 to +0.06) | 0.56 (0.56–0.56) | D |
| MNIST | +0.01 (−0.11 to +0.12) | 0.59 (0.59–0.59) | D | +0.02 (−0.05 to +0.09) | 0.56 (0.55–0.56) | D |
| KMNIST | +0.46 (+0.20 to +0.73) | 0.59 (0.58–0.59) | D+ | +0.56 (+0.30 to +0.82) | 0.55 (0.55–0.56) | D+ |
| SVHN | +0.28 (+0.15 to +0.41) | 0.58 (0.58–0.59) | D+ | +0.37 (+0.08 to +0.65) | 0.54 (0.54–0.55) | D+ |
| EuroSAT | +0.50 (−2.58 to +3.58) | 0.60 (0.48–0.76) | T | +0.33 (−2.72 to +3.37) | 0.54 (0.47–0.61) | T |
| GTSRB | +0.79 (−0.51 to +2.10) | 0.60 (0.54–0.66) | T | +1.00 (−0.33 to +2.32) | 0.55 (0.52–0.58) | D |
| BloodMNIST | −0.05 (−0.74 to +0.64) | 0.64 (0.39–1.04) | N | −0.04 (−0.73 to +0.65) | 0.56 (0.43–0.74) | T |

![Fig. A5. Benchmark on nine datasets at 50 epochs (RTX 5060, recipe R0): accuracy of each model minus that of ResNet-tiny (points; bars: Welch 95 % interval over three seeds) against its training time relative to ResNet-tiny (logarithmic scale), one panel per dataset (Tiny-ImageNet: Section C.3). PLS-Net in red. Green area: dominance region of rule K1 by the point estimates, that is, at least 15 % faster and not more than 0.5 points less accurate; the class itself uses the bounds of the intervals (Table A17). ECN has one seed.](docs/figures_paper/fig7_benchmark_datasets.png){w=6.2}

Table A18. 200-epoch comparison of ResNet-tiny and PLS-Net v1 on the benchmark datasets (three seeds; Δ and ρ as in Table A17; class from rule K1 applied at 200 epochs, descriptive).

| Dataset | ResNet-tiny (%) | PLS-Net v1 (%) | Δ accuracy (95 % CI) | ρ (95 % CI) | class |
|---|---|---|---|---|---|
| CIFAR-10 | 90.18 ± 0.08 | 90.73 ± 0.06 | +0.54 (+0.39 to +0.70) | 0.60 (0.57–0.63) | D+ |
| CIFAR-100 | 65.51 ± 0.24 | 65.58 ± 0.45 | +0.07 (−0.86 to +1.01) | 0.58 (0.57–0.59) | T |
| Fashion-MNIST | 94.25 ± 0.15 | 94.44 ± 0.12 | +0.20 (−0.12 to +0.51) | 0.60 (0.60–0.60) | D |
| MNIST | 99.64 ± 0.02 | 99.61 ± 0.02 | −0.03 (−0.06 to +0.01) | 0.60 (0.59–0.60) | D |
| KMNIST | 98.27 ± 0.08 | 98.77 ± 0.10 | +0.49 (+0.29 to +0.70) | 0.60 (0.59–0.60) | D+ |
| SVHN | 95.90 ± 0.05 | 96.37 ± 0.08 | +0.46 (+0.31 to +0.62) | 0.56 (0.56–0.56) | D+ |
| EuroSAT | 97.78 ± 0.14 | 97.95 ± 0.04 | +0.17 (−0.16 to +0.49) | 0.57 (0.53–0.61) | D |
| GTSRB | 96.85 ± 0.25 | 98.17 ± 0.33 | +1.32 (+0.63 to +2.00) | 0.57 (0.55–0.59) | D+ |
| BloodMNIST | 97.61 ± 0.18 | 97.55 ± 0.18 | −0.06 (−0.46 to +0.34) | 0.60 (0.53–0.69) | D |

### D.3. Testing the weak points of the PLS-Net claim

Sections D.1 and D.2 leave six weak points: the variant chosen by the pre-specified rule (v12) did not dominate ResNet-tiny and v1 does so only when the rule is applied after the data; most of the speed advantage over ResNet-tiny is channel alignment; the design principle (repeat where the activations are few) was supported only indirectly, through the comparison with ECN; the recipe was not tuned for any model; the accuracy remains below that of ECN; and everything rests on one GPU. We therefore recorded seven further experiments, with their decision rules and predictions, before collecting their data (Section A.5; all on CIFAR-10 unless stated). XQ measures the training-step time of networks whose widths differ by one channel, which isolates the effect of alignment. XW4 adds the aligned dense network and PLS-Net without repetition (v2) to the eight datasets of Section D.2 (rules K5 and K6). XP moves the repeated block to the three resolutions of the network, 32×32, 16×16 and 8×8, with identical widths and 111.5 k to 112.0 k parameters (variants P32, P16 and P8; P0 has no repetition; rules K7 and K8). XC repeats the comparison of v1 with ResNet-tiny with five new seeds (rule K9, the rule K1 at 50 and 200 epochs). XS varies the learning rate and the weight decay (rule K10). XK applies the final recipe of Section C.1 (distillation, CutMix and 50,000 images) to ResNet-tiny and v1 (rule K11). XF repeats the comparison on the GTX 1650, whose Turing architecture has no tensor cores (rules K12 to K15).

**Width sweep (XQ, Fig. A6).** The training-step time is not monotone in the width. ResNet-tiny with widths (16, 32, 64) needs 4.25 ms per step and with (17, 34, 68) 8.73 ms, twice as much for 6 % more activation volume; (24, 48, 96) needs 6.94 ms against 10.18 ms for (23, 46, 92) and 11.61 ms for (25, 50, 100). The time per million activation elements is 15.5 ms at width 16 and 16.8 ms at width 24, and 22 to 30 ms at the other widths (width 19, that of ResNet-tiny: 29.0 ms, 1.87 times that at width 16). PLS-Net v1 with c3 = 64 needs 5.35 ms per step, whereas c3 = 65, 66 and 68 need 7.87, 7.41 and 7.75 ms: alignment, not the number of channels, sets the time. The three predictions of this experiment were met (the aligned widths 16 and 24 have at least 20 % less time per volume than the mean of their neighbours, 0.58 and 0.65 of it; PLS-Net at c3 = 64 is at least 15 % faster than at 62, 63, 65 and 66, 0.79; width 19 costs more than 1.5 times width 16 per volume, 1.87).

**Controls on all datasets (XW4, Table A20).** Against the aligned dense ResNet (16, 32, 80) PLS-Net v1 is more accurate by 1.43 points on CIFAR-10 (95 % CI 0.93 to 1.92), 1.37 on CIFAR-100 (0.70 to 2.04), 0.41 on KMNIST (0.17 to 0.64) and 0.34 on SVHN (0.21 to 0.47), class A+ on four of nine datasets, so rule K5 is partly supported (six were required). On Fashion-MNIST, MNIST and BloodMNIST the two networks are indistinguishable (the differences are +0.37, +0.03 and −0.13 points), and on EuroSAT and GTSRB the point estimates are −0.15 and +0.01 with wide intervals. The training time of v1 is 1.12 to 1.20 times that of the aligned network. Against PLS-Net without repetition (v2; rule K6) v1 is more accurate by 0.67 points on CIFAR-10 (0.32 to 1.03), 1.00 on CIFAR-100 (0.73 to 1.26) and 0.36 on SVHN (0.15 to 0.57), class R+ on three of nine datasets, so the repetition helps on the harder natural-image sets and on SVHN but not detectably elsewhere (rule K6: partly supported; five were required).

**Replication with new seeds (XC, Table A21).** With five new seeds (3 to 7) PLS-Net v1 stays in class D+ against ResNet-tiny at both lengths: +0.65 points (0.19 to 1.10) at 50 epochs and +0.36 (0.08 to 0.64) at 200 epochs, at 0.59 and 0.58 times the time; rule K9: confirmed. Of the ten predictions of these three experiments eight were met; the two that failed are the thresholds of rules K5 and K6 (predicted at 60 % and 40 %).

**Position of the repetition (XP, Table A19).** With identical widths and 111.5 k to 112.0 k parameters, repeating the shared block three times costs more the higher the resolution: at 200 epochs the training time is 1.71 (95 % CI 1.68 to 1.74), 1.27 and 1.18 (1.15 to 1.20) times that of the variant without repetition when the repetition is at 32×32, 16×16 and 8×8 (rule K7: yes). The accuracy gain of the repetition is small and does not last. At 50 epochs the variants with repetition are 0.16 to 0.22 points above the variant without (89.57 %), whereas at 200 epochs the variant with repetition at 8×8 equals it (90.94 % against 90.95 %; difference −0.01, 95 % CI −0.60 to +0.58) and the variants with repetition at 32×32 and 16×16 are 0.26 and 0.20 points below (rule K8: no; overall verdict: partly supported). The repetition at 8×8 is therefore the cheapest way to add depth, and it helps at short schedules (Section D.1) and on the harder datasets (Table A20), but not at 200 epochs on CIFAR-10. Of the six predictions four were met; the two that failed concern the accuracy gain at 200 epochs.

**Robustness (XS, Table A21).** At learning rates 0.2 and 0.8 and weight decays 2.5×10⁻⁴ and 10⁻³ (50 epochs, three seeds), PLS-Net v1 stays in class D or D+ against ResNet-tiny in all four settings: +0.72 points (95 % CI 0.07 to 1.38; D+) at learning rate 0.2, +0.34 (−0.41 to +1.08; D) at 0.8, +0.60 (0.03 to 1.17; D+) at weight decay 2.5×10⁻⁴ and +0.81 (−0.06 to +1.68; D) at 10⁻³; no run diverged (rule K10: robust; the three predictions were met). The time ratios of these runs (0.49 to 0.50) are lower than those of the replication (0.58 to 0.59) because ResNet-tiny trained about 19 % more slowly in them (1.62 against 1.36 minutes for 50 epochs) after a restart of the computer, while the aligned networks did not change (0.80 against 0.78 minutes); both sides of each ratio were measured in the same state of the machine.

**The final recipe on PLS-Net (XK, Table A22).** With the final recipe of Section C.1 (distillation from a ResNet-18, CutMix and 50,000 images; 200 epochs), PLS-Net v1 reaches 91.66 % (± 0.20 SD, three seeds), 0.93 points above recipe R0 (95 % CI 0.48 to 1.38; rule K11a: the recipe helps), whereas ResNet-tiny does not benefit: 89.78 % against 90.18 % with R0 (−0.40 points; 95 % CI −0.57 to −0.24). Trained with the recipe, v1 is therefore 1.88 points above ResNet-tiny (95 % CI 1.44 to 2.32; descriptive), against 0.55 points with R0. Against ECN trained with R0 (92.01 %, three seeds) v1 with the recipe is 0.35 points lower (95 % CI −0.85 to +0.14), which is comparable under the pre-specified rule (K11b: yes). The comparison mixes two recipes and the teacher (an 11 M-parameter ResNet-18) is not counted in the parameters; ECN was not trained with the recipe at this size because one run in the eager mode with a teacher exceeds two hours. The training time with the recipe is 14.9 minutes for v1 on the RTX 5060, against 83.0 minutes for ECN with R0. Of the three predictions two were met; the third (a mean accuracy of at least 92.0 %) was missed at 91.66 %.

**Replication on the GTX 1650 (XF, Table A23).** On the GTX 1650, which has no tensor cores (fp32, 200 epochs, three seeds), the speed advantage of PLS-Net disappears: v1 needs 19.9 minutes against 20.0 for ResNet-tiny (ratio 1.00, 95 % CI 0.99 to 1.00; rule K12: lost), and the aligned dense network and v2 need 17.4 and 16.6 minutes, 13 % and 17 % less than v1. The accuracy differences are small and their intervals include zero: v1 is 0.25 points above ResNet-tiny (90.44 against 90.20 %; −0.23 to +0.72; rule K15, descriptive), 0.18 above v2 (−0.29 to +0.65; rule K13: not R+) and 0.49 above the aligned dense network (−0.15 to +1.13; rule K14: not A+). Against ECN trained in the same way (92.01 %, 231.9 minutes) v1 is 1.57 points less accurate and 11.7 times faster to train. The speed advantage seen on the RTX 5060 therefore belongs to a GPU with tensor cores and to aligned widths and not to the design itself, which is a finding about hardware dependence and not a failure of the protocol. Of the five predictions of this experiment two were met (the advantage is lost; the time of v1 is between 0.9 and 1.3 times that of ResNet-tiny); the three that failed were optimistic accuracy predictions (v1 better than v2 and than the aligned dense network, and a mean accuracy of at least 90.5 %, 90.44 %).

**How the weak points stand.** (1) The choice of v1 after the data: its advantage over ResNet-tiny holds with five new seeds at 50 and 200 epochs (rule K9), but v1 remains a post hoc choice. (2) The speed advantage is mostly channel alignment: confirmed by the width sweep (XQ) and by the loss of the advantage on the GTX 1650 (XF); it must be restricted to GPUs with tensor cores and aligned widths. (3) The design principle: the repetition is cheapest at low resolution (XP, rule K7) and helps at short schedules and on the harder datasets (XW4), but gives no detectable accuracy gain at 200 epochs on CIFAR-10 (XP, rule K8) or on the GTX 1650 (XF); only its cost half is supported at all schedules. (4) The untuned recipe: the advantage is robust to the learning rate and the weight decay (XS, rule K10). (5) The accuracy below ECN: with the final recipe v1 is comparable with ECN trained with R0 (XK), but ECN was not trained with the recipe, so the gap is not closed like for like. (6) The single GPU: the second GPU removes the speed advantage and leaves an accuracy advantage that is not significant, so the claims about PLS-Net are claims about an RTX 5060-class GPU.

Table A19. Position of the repeated block (XP; CIFAR-10, RTX 5060, recipe R0, three seeds; identical widths 16, 32 and 56): training time, test accuracy and the differences to the variant without repetition (P0) at 200 epochs.

| Variant (repeated block) | Parameters | Accuracy at 50 epochs (%) | Time at 50 epochs (min) | Accuracy at 200 epochs (%) | Time at 200 epochs (min) | ρ to P0 at 200 epochs (95 % CI) | Δ to P0 at 200 epochs (95 % CI) |
|---|---|---|---|---|---|---|---|
| P0 (no repetition) | 111,538 | 89.57 | 0.76 | 90.95 | 2.99 | 1.00 | – |
| P32 (stage 1, 32×32) | 111,666 | 89.79 | 1.28 | 90.69 | 5.12 | 1.71 (1.68–1.74) | −0.26 (−0.96 to +0.45) |
| P16 (stage 2, 16×16) | 111,794 | 89.76 | 0.95 | 90.75 | 3.79 | 1.27 (1.24–1.29) | −0.20 (−0.83 to +0.44) |
| P8 (stage 3, 8×8) | 111,986 | 89.73 | 0.88 | 90.94 | 3.52 | 1.18 (1.15–1.20) | −0.01 (−0.60 to +0.58) |

Table A20. Controls of the repetition across datasets (XW4; 50 epochs, three seeds): PLS-Net v1 against the aligned dense network (rule K5) and against PLS-Net without repetition (rule K6); Δ in points with Welch 95 % intervals.

| Dataset | v1 − aligned ResNet: Δ (95 % CI) | ρ (v1 / aligned) | K5 class | v1 − v2: Δ (95 % CI) | K6 class |
|---|---|---|---|---|---|
| CIFAR-10 | +1.43 (+0.93 to +1.92) | 1.16 | A+ | +0.67 (+0.32 to +1.03) | R+ |
| CIFAR-100 | +1.37 (+0.70 to +2.04) | 1.20 | A+ | +1.00 (+0.73 to +1.26) | R+ |
| Fashion-MNIST | +0.37 (−0.10 to +0.84) | 1.18 | A= | +0.11 (−0.33 to +0.54) | R0 |
| MNIST | +0.03 (−0.06 to +0.13) | 1.18 | A= | −0.02 (−0.13 to +0.09) | R0 |
| KMNIST | +0.41 (+0.17 to +0.64) | 1.18 | A+ | +0.28 (−0.00 to +0.56) | R0 |
| SVHN | +0.34 (+0.21 to +0.47) | 1.19 | A+ | +0.36 (+0.15 to +0.57) | R+ |
| EuroSAT | −0.15 (−0.53 to +0.22) | 1.15 | A- | +0.02 (−0.29 to +0.34) | R0 |
| GTSRB | +0.01 (−0.87 to +0.89) | 1.16 | A- | +0.21 (−0.77 to +1.18) | R0 |
| BloodMNIST | −0.13 (−0.39 to +0.14) | 1.12 | A= | +0.12 (−0.03 to +0.27) | R0 |

Table A21. Robustness of the advantage of PLS-Net v1 over ResNet-tiny (class of rule K1): the original seeds, five new seeds (XC) and four settings of the learning rate and the weight decay (XS; 50 epochs, three seeds).

| Setting | Δ accuracy (95 % CI) | ρ (95 % CI) | K1 class |
|---|---|---|---|
| Seeds 0–2, 50 epochs (Section D.1) | +0.66 (+0.28 to +1.03) | 0.59 (0.58–0.59) | D+ |
| Seeds 0–2, 200 epochs (Section D.1) | +0.54 (+0.39 to +0.70) | 0.60 (0.57–0.63) | D+ |
| New seeds 3–7, 50 epochs (XC) | +0.65 (+0.19 to +1.10) | 0.59 (0.57–0.60) | D+ |
| New seeds 3–7, 200 epochs (XC) | +0.36 (+0.08 to +0.64) | 0.58 (0.58–0.59) | D+ |
| Learning rate 0.2 (XS) | +0.72 (+0.07 to +1.38) | 0.50 (0.47–0.52) | D+ |
| Learning rate 0.8 (XS) | +0.34 (−0.41 to +1.08) | 0.49 (0.49–0.49) | D |
| Weight decay 2.5e-4 (XS) | +0.60 (+0.03 to +1.17) | 0.49 (0.49–0.49) | D+ |
| Weight decay 1e-3 (XS) | +0.81 (−0.06 to +1.68) | 0.49 (0.49–0.49) | D |

Table A22. The final recipe on CIFAR-10 (XK; 200 epochs; distillation from a ResNet-18, CutMix and 50,000 training images; three seeds) against recipe R0 and against ECN.

| Model and recipe | n | Test accuracy (%) | Training time (min) |
|---|---|---|---|
| ResNet-tiny, recipe R0 | 3 | 90.18 ± 0.08 | 5.4 |
| ResNet-tiny, final recipe | 3 | 89.78 ± 0.07 | 18.1 |
| PLS-Net v1, recipe R0 | 3 | 90.73 ± 0.06 | 3.2 |
| PLS-Net v1, final recipe | 3 | 91.66 ± 0.20 | 14.9 |
| ECN, recipe R0 (GTX 1650; Section B.2) | 3 | 92.01 ± 0.06 | 231.9 |
| ECN, recipe R0 (RTX 5060; Section B.3) | 1 | 91.84 | 83.0 |

Table A23. Replication on the GTX 1650 (XF; fp32, 200 epochs, CIFAR-10, three seeds; ResNet-tiny and RepNet from Section B.2): accuracy, training time and the ratio to ResNet-tiny with its 95 % interval.

| Model | n | Test accuracy (%) | Training time (min) | ρ to ResNet-tiny (95 % CI) |
|---|---|---|---|---|
| ResNet-tiny | 3 | 90.20 | 20.0 | 1.00 |
| PLS-Net v1 | 3 | 90.44 | 19.9 | 1.00 (0.99–1.00) |
| PLS-Net v2 (no repetition) | 3 | 90.26 | 16.6 | 0.83 (0.83–0.83) |
| Aligned ResNet (16, 32, 80) | 3 | 89.95 | 17.4 | 0.87 (0.87–0.87) |

![Fig. A6. Training-step time against the width of the network on the RTX 5060 (CUDA graph, batch 256, bf16): ResNet-tiny with widths (w, 2w, 4w) (left) and PLS-Net v1 with the width c3 of its last stage (right). PLS-Net in red; widths that are multiples of 8 are drawn with filled symbols.](docs/figures_paper/fig8_alignment.png){w=6.2}

### D.4. A search for a better PLS-Net

Because PLS-Net is our own design, we also asked whether a modest search could find a variant that is clearly better at the same parameter limit. The protocol, the decision rules and the predictions were recorded before the data were collected (Section A.5; study XI in the project log). Twelve variants of v1 (Table A24) each added one mechanism (channel attention by squeeze-and-excitation, a depthwise filter of its own for each iteration, SiLU, six iterations, multi-scale fusion of the pooled features of stages 2 and 3), reallocated the widths (a wider stage 2, a 1×1 expansion head, a wide inverted-residual shared block) or combined mechanisms; all were within the parameter limit on the nine datasets. The twelve variants and v1 were trained for 25 epochs with two seeds on CIFAR-10 with recipe R0. A variant was to be selected on validation accuracy alone if it exceeded v1 by at least 0.30 points at no more than 1.35 times its time per epoch; it would then have been confirmed with five new seeds and run on the nine datasets (rules K16 to K20, with the working definition of a much more significant improvement: confirmed on CIFAR-10, dominating ResNet-tiny on at least seven of nine datasets and 0.8 points better on average).

No variant met the rule, so the confirmation stages were not run. The largest validation gains came from the inverted-residual variants, +0.31 and +0.15 points over v1 at 1.45 and 1.33 times the time per epoch; the first is excluded by the time limit and the second is below the threshold. Squeeze-and-excitation, a depthwise filter per iteration and the combinations lowered validation accuracy by 0.5 to 1.0 points at 25 epochs, which may reflect the short schedule and was not tested at longer ones. Of the eight predictions recorded beforehand, two could be scored and both failed (a variant that meets the rule: predicted at 75 %; no inverted-residual variant above v1: predicted at 55 %). PLS-Net v1 therefore appears to sit near a local optimum of this design family at 117 k parameters and recipe R0. The result does not exclude better designs outside these twelve variants, and the test accuracy of the screening runs was never inspected.

Table A24. Screening of twelve variants of PLS-Net (XI; CIFAR-10, RTX 5060, recipe R0, 25 epochs, mean of two seeds). The validation accuracy is the only criterion of the selection rule; the time limit is 1.35 times the time per epoch of v1; the threshold is +0.30 points. No variant met the rule.

| Variant | Change to v1 | Parameters | Validation accuracy (%) | Δ to v1 (points) | Time per epoch (ratio to v1) | Within the time limit (≤ 1.35) |
|---|---|---|---|---|---|---|
| v1 | v1 (reference) | 113,162 | 89.09 | – | 1.00 | – |
| v31 | squeeze-and-excitation in the shared block | 115,290 | 88.36 | −0.73 | 1.06 | yes |
| v32 | depthwise filter of its own per iteration | 114,890 | 88.34 | −0.75 | 1.03 | yes |
| v33 | SiLU activation | 113,162 | 89.20 | +0.11 | 1.06 | yes |
| v34 | six iterations at 8×8 | 113,930 | 89.06 | −0.03 | 1.28 | yes |
| v35 | multi-scale fusion (pooled stage-2 and stage-3 features) | 113,482 | 89.04 | −0.05 | 1.03 | yes |
| v36 | wider stage 2 (16, 40, 56) | 103,914 | 88.55 | −0.54 | 1.14 | yes |
| v37 | control for 38 (16, 32, 56) | 93,394 | 88.57 | −0.52 | 0.99 | yes |
| v38 | 1×1 expansion head (56 to 96) | 99,266 | 89.04 | −0.05 | 1.03 | yes |
| v39 | inverted-residual shared block, c3 = 96, expansion 3 | 110,154 | 89.40 | +0.31 | 1.45 | no |
| v40 | inverted-residual shared block, c3 = 112, expansion 2 | 108,570 | 89.24 | +0.15 | 1.33 | yes |
| v41 | 36 + SE + depthwise per iteration + fusion | 107,690 | 88.11 | −0.98 | 1.26 | yes |
| v42 | 36 + head + SE + fusion | 112,050 | 89.10 | +0.01 | 1.27 | yes |

### D.5. A second search for a better PLS-Net

Because the first search found nothing, we tried a second round with mechanisms of a different kind (protocol locked before the data in the project log, 13 November). Five variants were screened on CIFAR-10 at 25 epochs with three seeds each and the validation accuracy as the only criterion: stages 1 and 2 as re-parameterisable blocks (v51), a single-convolution iteration with a wider last stage (v52), the average of the outputs of all iterations (v53), the combination of v51 and v53 (v54) and a width allocation that also fits 200 classes (v55). A variant would be selected if it was at least 0.30 points above v1 in validation accuracy, within 1.30 times the time per epoch of v1 and within 1.15 times its multiply–accumulate operations at inference; the test accuracy of the screening was not used. No variant met the rule (Table A25), so the confirmation stages were not run. The largest gain, +0.10 points for v51, is far below the threshold and costs 1.33 times the time per epoch; v52 and v53 lower the validation accuracy by 0.61 points and v54 by 0.31, and v55 equals v1 (+0.01) at 0.90 times the multiply–accumulate operations. Of the seven predictions recorded beforehand, one could be scored and it failed (a variant that meets the rule, assigned 30 %); the others concerned stages that were not run. PLS-Net v1 therefore stays in its current form after 33 variants, and the remaining differences to ECN, which needs about 15 times the training time, and to the dense networks at inference are not closed by these mechanisms.

Table A25. Second screening of PLS-Net (XJ1; CIFAR-10, RTX 5060, recipe R0, 25 epochs, mean of three seeds). The validation accuracy is the only criterion of the selection rule; the limits are 1.30 times the time per epoch and 1.15 times the multiply–accumulate operations of v1; the threshold is +0.30 points. No variant met the rule.

| Variant | Change to v1 | Parameters | Validation accuracy (%) | Δ to v1 (points) | Time per epoch (ratio to v1) | MACs (ratio to v1) | Within the limits (time / MACs) |
|---|---|---|---|---|---|---|---|
| v1 | v1 (reference) | 113,162 | 89.08 | – | 1.00 | 1.00 | – / – |
| v51 | stages 1 and 2 as re-parameterisable blocks (as in RepNet) | 112,618 | 89.18 | +0.10 | 1.33 | 0.99 | no / yes |
| v52 | one 3×3 convolution per iteration, four iterations, final width 80 | 101,690 | 88.47 | −0.61 | 1.10 | 1.04 | yes / yes |
| v53 | average of the outputs of all iterations | 113,162 | 88.47 | −0.61 | 1.02 | 1.00 | yes / yes |
| v54 | 51 + 53 | 112,618 | 88.77 | −0.31 | 1.35 | 0.99 | no / yes |
| v55 | widths (16, 48, 48) | 96,970 | 89.09 | +0.01 | 1.13 | 0.90 | yes / yes |

### D.6. Accuracy at equal training time on nine datasets (XW5)

Section D.1 found on CIFAR-10 that PLS-Net v1 is more accurate than dense networks at equal training time. We designed a further experiment to test this on the other datasets (protocol, rules and predictions recorded on 12 November, before the data). For each seed of the rival, its accuracy at the training time of v1 is interpolated linearly in the logarithm of the time between its own 25-epoch and 50-epoch schedules, and the difference is the accuracy of v1 minus that value, with a Welch 95 % interval over three seeds. Rule E1 compares v1 at 50 epochs with ResNet-tiny, and rule E2 compares v1 at 25 epochs with the aligned dense network. A dataset counts as ahead when the lower bound of the interval is above zero, as a tie when it lies between −0.5 and 0, and as behind below −0.5, and a rule is supported when at least seven of the nine datasets are ahead. A dataset cannot be evaluated when the time of v1 falls outside the interval spanned by the two schedules of the rival in at least one seed.

The experiment comprised 144 runs: three networks, two schedules, three seeds and the eight datasets other than CIFAR-10, for which the comparison comes from the earlier experiments (Section D.1). On 13 November it was interrupted after 75 runs, when the computer lost its mains power and the user session was closed, and it could not be restarted for about two hours because Windows Smart App Control blocked a library of PyTorch. It was then resumed with the 75 completed runs kept and finished with 144 of 144. Because the state of the machine changes training times (Section D.3), we checked that the interruption left no trace: the ratio of the training time of v1 to that of ResNet-tiny at 50 epochs was 0.58 to 0.62 on the four datasets completed before the interruption and 0.58 to 0.64 on the four completed afterwards.

Table A26 gives the result for each dataset. Against ResNet-tiny (rule E1) v1 is ahead on five of the nine datasets: CIFAR-10 (+2.05 points, 95 % CI +1.72 to +2.39), CIFAR-100 (+2.51, +1.59 to +3.43), Fashion-MNIST (+0.69, +0.43 to +0.94), KMNIST (+0.59, +0.41 to +0.78) and SVHN (+0.25, +0.17 to +0.34). On MNIST, where accuracy is saturated at 99.6 %, the two are tied (−0.01, −0.10 to +0.08). On GTSRB the point estimate is +0.63 but the interval is wide (−0.98 to +2.23), and the rule classes it as behind because the lower bound is below −0.5. EuroSAT and BloodMNIST cannot be evaluated. Against the aligned dense network (rule E2) v1 is ahead on the same five datasets (+1.20, +1.18, +0.32, +0.42 and +0.35 points, each with a lower bound above zero) and tied on MNIST (+0.05, −0.04 to +0.14), while EuroSAT, GTSRB and BloodMNIST cannot be evaluated. A comparison cannot be evaluated when the time of v1 falls outside the interval spanned by the two schedules of the rival in at least one seed; these three datasets are small, with runs of 0.1 to 0.7 minutes, and a difference of a few seconds is enough.

Table A26. Accuracy at equal training time on nine datasets (XW5; RTX 5060, bf16, recipe R0; three seeds; CIFAR-10 from the earlier experiments). E1: PLS-Net v1 at 50 epochs against ResNet-tiny; E2: v1 at 25 epochs against the aligned dense network, each at the training time of v1 (interpolation as in Table A12). Differences are in percentage points with Welch 95 % intervals. Ahead: lower bound above zero; tie: lower bound between −0.5 and 0; behind: lower bound below −0.5; not evaluable: the time of v1 outside the interval spanned by the rival in at least one seed. The GTSRB entry of E1 is classed as behind by the rule although its point estimate is positive.

| Dataset | E1: time of v1 (min) | E1: v1 minus ResNet-tiny (95 % CI) | E1 outcome | E2: time of v1 (min) | E2: v1 minus aligned dense network (95 % CI) | E2 outcome |
|---|---|---|---|---|---|---|
| CIFAR-10 | 0.79 | +2.05 (+1.72 to +2.39) | ahead | 0.41 | +1.20 (+0.44 to +1.96) | ahead |
| CIFAR-100 | 0.79 | +2.51 (+1.59 to +3.43) | ahead | 0.40 | +1.18 (+0.14 to +2.21) | ahead |
| Fashion-MNIST | 0.74 | +0.69 (+0.43 to +0.94) | ahead | 0.37 | +0.32 (+0.08 to +0.55) | ahead |
| MNIST | 0.75 | −0.01 (−0.10 to +0.08) | tie | 0.38 | +0.05 (−0.04 to +0.14) | tie |
| KMNIST | 0.74 | +0.59 (+0.41 to +0.78) | ahead | 0.41 | +0.42 (+0.15 to +0.69) | ahead |
| SVHN | 1.17 | +0.25 (+0.17 to +0.34) | ahead | 0.59 | +0.35 (+0.16 to +0.53) | ahead |
| EuroSAT | 0.34 | – | not evaluable | 0.18 | – | not evaluable |
| GTSRB | 0.42 | +0.63 (−0.98 to +2.23) | behind | 0.22 | – | not evaluable |
| BloodMNIST | 0.17 | – | not evaluable | 0.09 | – | not evaluable |

Neither rule reaches the seven datasets that it required, so both are supported in part (five of nine) and neither is supported. Of the five predictions recorded before the data, two were met and three failed. The first two predicted that the rules would be supported (probabilities of 60 % and 20 %); the outcome was partial support, to which we had assigned 30 % and 35 %. The third (the time of v1 inside the interval of the rival on every dataset and for both rivals, 80 %) failed, with five comparisons not evaluable. The fourth (a difference of at most 0.2 points on MNIST in both comparisons, 85 %) and the fifth (v1 ahead of ResNet-tiny on CIFAR-10 and CIFAR-100, 80 %) were met. The analysis script first scored the fourth as failed through a condition on the other datasets that is not in the recorded wording; we corrected the script and recorded the correction in the project log. At equal training time v1 is therefore ahead of ResNet-tiny on five datasets, by 2.1 and 2.5 points on CIFAR-10 and CIFAR-100 and by 0.25 to 0.69 points on Fashion-MNIST, KMNIST and SVHN, has no advantage on the saturated MNIST, and is undecided on GTSRB. For the three small datasets the evidence is the comparison at equal epochs of Section D.2 (Tables A17 and A18), in which v1 trains in 0.56 to 0.64 of the time of ResNet-tiny and is not less accurate on most of them.

### D.7. Where PLS-Net stands out and where it does not

Tables A27 and A28 compare PLS-Net v1 with each other network on CIFAR-10 at 200 epochs, on the RTX 5060 and on the GTX 1650 (three seeds per network; the ratios are the competitor over PLS-Net, so a ratio above one means that PLS-Net is faster; descriptive, no decision rule was recorded for this comparison). The latencies of the GTX 1650 were measured with random weights on the deployed networks, at batch size one in 32-bit precision, on the GPU and on one thread of an AMD Ryzen 7 5700G.

PLS-Net is both faster to train and significantly more accurate than ResNet-tiny, RepNet, ShuffleNetV2 and GhostNet on the RTX 5060, and than ShuffleNetV2 and GhostNet on the GTX 1650, where it is also faster at inference than ShuffleNetV2 and GhostNet (3.3 and 5.2 times in the eager GPU mode, 1.9 and 3.3 times on the CPU). Against MobileNetV2 its accuracy is tied (differences of +0.31 and −0.19 points with intervals that include zero), at 3.0 and 2.5 times less training time and, on the GTX 1650, 1.7 to 2.5 times lower inference latency. Against ECN, PLS-Net is 11.6 times faster to train and 5.6 to 6.7 times faster at inference on the GTX 1650, with 1.57 points less accuracy, which is a trade-off and not dominance.

Against the dense networks it does not stand out. On the GTX 1650 it trains in the same time as ResNet-tiny (ratio 1.00) with a difference of +0.25 points (−0.23 to +0.72), and it is 1.1 times faster than RepNet with +0.15 (−0.41 to +0.71), both within the noise. ResNet-8 trains faster on both GPUs (by 1.3 times) and is 1.2 to 1.5 points less accurate, and MobileNetV3-small trains 1.3 times faster on the GTX 1650 and is 2.9 points less accurate. At inference PLS-Net is slower than ResNet-tiny, RepNet and ResNet-8: 1.7 to 2.4 times in the eager GPU mode, 1.1 to 1.9 times in the graph mode and 1.4 to 1.7 times on the CPU. The latency depends little on the dataset: in the eager GPU mode it is the same on all ten datasets (0.72 ms for v1, 0.42 for ResNet-tiny and 4.8 for ECN), because launch overhead dominates, and on the CPU it falls by 12 to 18 % for the 28×28 inputs; the 142 combinations of dataset and network are in the supplementary material. On the RTX 5060 the speed advantage of PLS-Net over the dense networks is channel alignment (Section D.1), and it vanishes on the GTX 1650, which has no tensor cores.

Table A27. PLS-Net v1 against each other network on CIFAR-10 at 200 epochs on the RTX 5060 (bf16, recipe R0; three seeds each; time ratios as competitor over PLS-Net).

| Competitor | Accuracy (%) | PLS-Net v1 minus competitor (95 % CI) | Training time (min) | Time ratio, competitor / PLS-Net (95 % CI) | Reading |
|---|---|---|---|---|---|
| PLS-Net v1 (reference) | 90.73 | – | 3.2 | 1.00 | – |
| ResNet-tiny | 90.18 | +0.54 (+0.39 to +0.70) | 5.4 | 1.67 (1.60–1.75) | PLS-Net faster and more accurate |
| RepNet | 90.16 | +0.57 (+0.32 to +0.81) | 5.4 | 1.68 (1.61–1.76) | PLS-Net faster and more accurate |
| ResNet-8 | 89.18 | +1.54 (+1.28 to +1.80) | 2.5 | 0.77 (0.74–0.81) | PLS-Net slower, more accurate |
| MobileNetV3-small | 87.65 | +3.08 (+2.79 to +3.37) | 3.3 | 1.01 (0.96–1.06) | time tied, PLS-Net more accurate |
| MobileNetV2 | 90.42 | +0.31 (−0.82 to +1.43) | 9.6 | 2.99 (2.86–3.14) | PLS-Net faster, accuracy tied |
| ShuffleNetV2 | 89.53 | +1.19 (+0.84 to +1.55) | 5.4 | 1.69 (1.62–1.77) | PLS-Net faster and more accurate |
| GhostNet | 88.16 | +2.56 (+2.01 to +3.12) | 10.8 | 3.36 (3.21–3.52) | PLS-Net faster and more accurate |

Table A28. The same comparison on the GTX 1650 (fp32, recipe R0; three seeds each) with the batch-1 inference latency of the deployed networks.

| Competitor | Accuracy (%) | PLS-Net v1 minus competitor (95 % CI) | Training time (min) | Time ratio, competitor / PLS-Net (95 % CI) | Reading | Latency ratio, competitor / PLS-Net: GPU eager, GPU graph, CPU 1 thread |
|---|---|---|---|---|---|---|
| PLS-Net v1 (reference) | 90.44 | – | 19.9 | 1.00 | – | 1.00, 1.00, 1.00 |
| ResNet-tiny | 90.20 | +0.25 (−0.23 to +0.72) | 20.0 | 1.00 (1.00–1.01) | tied | 0.59, 0.88, 0.72 |
| RepNet | 90.29 | +0.15 (−0.41 to +0.71) | 22.1 | 1.11 (1.10–1.12) | PLS-Net faster, accuracy tied | 0.41, 0.53, 0.58 |
| ResNet-8 | 89.22 | +1.23 (+0.53 to +1.92) | 15.6 | 0.78 (0.78–0.79) | PLS-Net slower, more accurate | 0.59, 0.53, 0.58 |
| MobileNetV3-small | 87.59 | +2.85 (+2.20 to +3.50) | 15.8 | 0.79 (0.79–0.80) | PLS-Net slower, more accurate | 3.00, 1.87, 1.38 |
| MobileNetV2 | 90.63 | −0.19 (−0.66 to +0.28) | 49.4 | 2.48 (2.46–2.49) | PLS-Net faster, accuracy tied | 2.45, 1.65, 1.66 |
| ShuffleNetV2 | 89.35 | +1.09 (+0.62 to +1.56) | 21.8 | 1.09 (1.08–1.10) | PLS-Net faster and more accurate | 3.30, 2.23, 1.95 |
| GhostNet | 87.86 | +2.58 (+1.90 to +3.26) | 24.1 | 1.21 (1.20–1.22) | PLS-Net faster and more accurate | 5.15, 3.26, 3.30 |
| ECN | 92.01 | −1.57 (−2.09 to −1.05) | 231.9 | 11.63 (11.55–11.71) | PLS-Net faster, less accurate | 6.71, 4.22, 5.58 |

### D.8. Narrowing PLS-Net to the 5 k-parameter slot (XU)

Table A7 (Section C.1) shows that at about 5 k parameters ECN (5,136 parameters) reaches 82.04 % on CIFAR-10 with recipe R0, about 6 points above the dense networks of the slot (Table A30), at a high training cost. We asked whether PLS-Net narrowed to the same slot (at most 5,250 parameters at inference) would keep its low training cost and its accuracy per unit of time against dense networks, or even approach ECN. The protocol, the selection rule and seven predictions were recorded in the project log on 13 November, before any run. Eight narrow variants (v61 to v68; widths of 8 to 16, one convolution, two convolutions, an inverted-residual or a bottleneck shared block, three or six iterations; 4,742 to 5,206 parameters) were screened on CIFAR-10 at 50 epochs with three seeds, and one was selected on validation accuracy alone (Table A29). It was then trained for 200 epochs with three new seeds, together with the ResNet-tiny (5,130 parameters) and RepNet (4,798) of the same slot in the same state of the machine (Table A30). The screening was interrupted after 20 of its 24 runs, when the process stopped, and the four missing runs were made the same day; the time per epoch of each variant agrees across seeds to within 2 % (apart from the first run of two variants), including the runs repeated after the interruption, so we found no sign that another job shared the GPU.

Table A29. Screening of eight narrow PLS-Net variants at the 5 k-parameter slot (XU1; CIFAR-10, RTX 5060, recipe R0, 50 epochs, mean of three seeds). Selection used the validation accuracy only; variants within 0.10 points of the best were tied and the one with the lower time per epoch was selected. Parameters are those of the deployed network with 10 classes (limit 5,250).

| Variant | Design | Parameters | Validation accuracy (%) | Median time per epoch (s) | Inference MACs (M) |
|---|---|---|---|---|---|
| v61 | widths (8, 8, 12); one 3×3 convolution per iteration; three iterations; block in stage 1 | 5,006 | 74.73 | 0.53 | 2.02 |
| v62 | as v61 with six iterations | 5,078 | 75.05 | 0.60 | 2.27 |
| v63 | widths (8, 8, 12); two convolutions per iteration; three iterations; no block in stage 1 | 5,206 | 72.81 | 0.39 | 1.09 |
| v64 | widths (8, 8, 16); one convolution per iteration; three iterations; no block in stage 1 | 5,202 | 72.66 | 0.30 | 1.05 |
| v65 (selected) | widths (8, 8, 16); inverted-residual block with a depthwise 3×3; six iterations; no block in stage 1 | 5,074 | 75.09 | 0.46 | 1.11 |
| v66 | widths (8, 12, 12); inverted-residual block; three iterations; no block in stage 1 | 5,106 | 73.24 | 0.43 | 1.03 |
| v67 | widths (8, 8, 16); bottleneck block; six iterations; block in stage 1 | 5,186 | 74.05 | 0.63 | 2.11 |
| v68 | widths (12, 12, 8); one convolution per iteration; six iterations; no block in stage 1 | 4,742 | 71.10 | 0.46 | 1.31 |

The selected variant is v65 (5,074 parameters: widths (8, 8, 16), an inverted-residual block repeated six times at 8×8 and no block in stage 1), whose validation accuracy of 75.09 % is tied with that of v62 (75.05 %) and above the others (71.10 to 74.73 %); it was preferred to v62 because it takes 0.46 against 0.60 s per epoch and needs half the operations (1.11 against 2.27 M MACs). After 200 epochs, v65 reaches 75.99 % (SD 0.59), against 75.55 % for ResNet-tiny and 75.03 % for RepNet. The differences, +0.44 points (95 % CI −0.91 to +1.78) and +0.96 (−0.27 to +2.18), include zero, so the three networks are tied in accuracy. The training times are equal (1.56 minutes for PLS-Net, 1.57 for ResNet-tiny and 1.65 for RepNet; ratios 1.00 and 1.05), and v65 needs 1.11 M inference operations against 0.86 M for ResNet-tiny and 0.70 M for RepNet. ECN is 6.05 points more accurate (95 % CI −7.34 to −4.76 for the difference of PLS-Net minus ECN) and needs about 18 times the training time, a cost advantage over ECN that the two dense networks share.

Table A30. Confirmation at the 5 k-parameter slot (XU2, XU3; CIFAR-10, RTX 5060, recipe R0, 200 epochs; three seeds each, new seeds for PLS-Net; mean ± SD; 95 % Welch intervals). PLS-Net, ResNet-tiny and RepNet were trained in the same state of the machine; the ECN runs (Table A7) are from the earlier slot experiment, in an earlier state of the machine, so its time ratio is indicative only.

| Network | Parameters | Test accuracy (%) | PLS-Net nano minus network (95 % CI) | Training time (min) | Time ratio, network / PLS-Net nano (95 % CI) | Inference MACs (M) |
|---|---|---|---|---|---|---|
| PLS-Net nano (v65) | 5,074 | 75.99 ± 0.59 | – | 1.56 | 1.00 | 1.11 |
| ResNet-tiny | 5,130 | 75.55 ± 0.16 | +0.44 (−0.91 to +1.78) | 1.57 | 1.00 (0.96–1.05) | 0.86 |
| RepNet | 4,798 | 75.03 ± 0.46 | +0.96 (−0.27 to +2.18) | 1.65 | 1.05 (1.02–1.08) | 0.70 |
| ECN (earlier state of the machine) | 5,136 | 82.04 ± 0.21 | −6.05 (−7.34 to −4.76) | 27.9 | 17.8 (14.8–21.4) | 2.80 |

Of the seven predictions, three were met: the training time of v65 is not above that of ResNet-tiny (the ratio is 1.002, so in practice a tie), it is below a fifth of that of ECN, and the selected variant repeats the block at least six times. Four failed: a mean accuracy of at least 78.0 % (assigned 40 %), of at least 80.0 % (15 %), within one point of ECN (6 %), and an accuracy above both dense networks with the lower bound of the interval above zero (80 %). The narrowing therefore does not close the gap to ECN, and we do not claim an accuracy advantage over dense networks at this size. One cause may be that ECN spends all of its parameters on one block that it repeats many times at full resolution, which gives it depth that a block repeated three or six times at 8×8 does not; we did not test this. The eight variants bring the number of PLS-Net variants tried to 41; the new ones were screened to reach a size and not against an improvement threshold. Pruning of a trained network, which we considered as another route to this size, was not tested.

### D.9. A wider search for a better PLS-Net, on two GPUs (XZ, XH)

Sections D.4 and D.5 searched 33 hand-chosen variants of PLS-Net v1 and found none that met the pre-specified gain of 0.30 validation points, so v1 stayed the best form of the family under those rules. Those searches used one GPU. We widened them in three ways, each recorded in the project log before the first run of the stage: designs were sampled at random instead of chosen by hand, a second GPU of a different generation was added (GTX 1650, fp32, no tensor cores), and the selected designs were confirmed with new seeds. A fixed seed (random.Random(20261114)) drew 36 designs for the 117 k-parameter class from a grid of block type (basic, bottleneck, single convolution, inverted residual with expansion 2 to 4), widths, blocks in stage 1 and iterations of the shared block (105,000 to 117,450 inference parameters), and 20 designs for a 5 k class (4,500 to 5,250). Each was trained for 25 epochs with three seeds on each GPU. Selection used the validation accuracy only (a gain of at least 0.30 points over v1, or over v65 at 5 k) and a limit on time per epoch (selection A: at most 2.0 times that of v1; selection B: at most 1.15 times). On both GPUs selection A was **v2028** (widths (16, 40, 80); an inverted-residual block with expansion 4 repeated three times at 8×8; one block in stage 1; 114,098 parameters). Selection B was v2006 on the GTX 1650 and empty on the RTX 5060; at 5 k the selection was v2111 on the GTX 1650. A second screen of 24 further inverted-residual designs around v2028 (XH3; 25 epochs, three seeds, same rule) selected nothing: the best gain was +0.27 points (v2215, at 1.30 times the time per epoch), below the threshold.

Table A31. Confirmation of the 117 k-parameter designs with new seeds (CIFAR-10, recipe R0, 200 epochs, seeds 3 to 5 for the PLS-Net designs; mean ± SD; differences are PLS-Net minus the named network, with 95 % Welch intervals). The two GPUs are separate hardware groups and are never mixed. On the RTX 5060 ECN is the mean of three seeds (XT seed 0 and XY4 seeds 1 and 2); times of ResNet-tiny, RepNet and the PLS-Net designs come from the same state of the machine.

| GPU | Network | Parameters | Test accuracy (%) | Training time (min) | Difference to ResNet-tiny (95 % CI) | Difference to ECN (95 % CI) |
|---|---|---|---|---|---|---|
| RTX 5060 | PLS-Net v2028 | 114,098 | 91.16 ± 0.10 | 5.2 | +1.17 (+0.83 to +1.51) | −0.70 (−1.05 to −0.35) |
| RTX 5060 | PLS-Net v1 | 113,162 | 90.60 ± 0.36 | 3.2 | +0.61 (−0.15 to +1.38) | −1.26 (−2.02 to −0.50) |
| RTX 5060 | ResNet-tiny | 109,260 | 89.99 ± 0.16 | 5.7 | – | −1.87 (−2.25 to −1.49) |
| RTX 5060 | RepNet | 113,230 | 90.32 ± 0.23 | 5.5 | +0.33 (−0.14 to +0.81) | −1.54 (−2.02 to −1.06) |
| RTX 5060 | ECN | 108,762 | 91.86 ± 0.17 | 94.8 | +1.87 (+1.49 to +2.25) | – |
| GTX 1650 | PLS-Net v2024 | 115,490 | 91.40 ± 0.10 | 40.4 | +1.20 (+0.83 to +1.58) | −0.61 (−0.81 to −0.41) |
| GTX 1650 | PLS-Net v2028 | 114,098 | 91.15 ± 0.31 | 34.6 | +0.95 (+0.33 to +1.57) | −0.86 (−1.59 to −0.14) |
| GTX 1650 | PLS-Net v2018 | 116,210 | 91.08 ± 0.08 | 36.4 | +0.88 (+0.49 to +1.27) | −0.93 (−1.09 to −0.78) |
| GTX 1650 | PLS-Net v2006 | 111,138 | 90.81 ± 0.19 | 22.8 | +0.61 (+0.19 to +1.03) | −1.20 (−1.62 to −0.78) |
| GTX 1650 | PLS-Net v1 | 113,162 | 90.42 ± 0.08 | 19.8 | +0.23 (−0.16 to +0.61) | −1.59 (−1.76 to −1.42) |
| GTX 1650 | ResNet-tiny | 109,260 | 90.20 ± 0.18 | 20.0 | – | −1.81 (−2.22 to −1.41) |
| GTX 1650 | RepNet | 113,230 | 90.29 ± 0.26 | 22.1 | +0.10 (−0.44 to +0.63) | −1.72 (−2.33 to −1.10) |
| GTX 1650 | ECN | 108,762 | 92.01 ± 0.06 | 231.9 | +1.81 (+1.41 to +2.22) | – |

The sampled designs improve on v1 in accuracy and by a margin that is statistically clear against the dense networks (Table A31). On the RTX 5060 v2028 is 1.17 points above ResNet-tiny (95 % CI 0.83 to 1.51) and 0.84 above RepNet (0.35 to 1.33) in the same training time, and 0.56 points above v1 (−0.27 to +1.38, a tie) at 1.65 times the time of v1. On the GTX 1650 four designs are ahead of ResNet-tiny (v2024, v2028, v2018 and v2006), and the best, v2024, reaches 91.40 %. ECN remains more accurate than every PLS-Net design on both GPUs (by 0.61 to 1.59 points on the GTX 1650 and 0.70 to 1.26 on the RTX 5060, all intervals below zero). It takes about 18 times as long to train as v2028 on the RTX 5060 and 5.7 to 10.2 times as long as the four selected designs on the GTX 1650. In a six-axis dominance analysis (validation accuracy, time per epoch, GPU latency, CPU latency, peak training memory, MACs; tolerances of 0.20 points and 2 %) none of the 37 candidates (v1 included) dominates any of the eight rival models on the GTX 1650. On the RTX 5060 four candidates (v2026, v2027, v2028 and v2030) dominate one rival, ECN, and only at the 25-epoch screening scale: ECN reaches a validation accuracy of 89.96 % at 25 epochs against 91.84 % at 200, so a design above 89.76 % is "not worse" than it within the tolerance, whereas at 200 epochs v2028 is 0.7 points below ECN (Table A31). The dominance is therefore an artefact of the short schedule and is not claimed. Of 17 pre-specified predictions on the GTX 1650, nine were met and eight failed; the failures include an accuracy of at least 91.5 % for v2028 (91.15 %), a time within 1.5 times that of v1 (1.75 times) and an accuracy of at least 78 % at 5 k (76.71 %).

At the smaller budgets, replicated on the GTX 1650 (XZ5 to XZ7; Table A32), the selected PLS-Net designs are more accurate than dense networks of the same slot: at 5 k, v2111 is ahead of ResNet-tiny by 1.59 points (95 % CI 0.17 to 3.01) and of RepNet by 2.08 (0.04 to 4.12), with a lower bound close to zero in the second case; at 10 k and 15 k the gain over dense networks is 2.0 to 4.6 points. At 10 k PLS-Net takes 1.4 to 1.7 times longer to train than the dense networks; at 5 k and 15 k the times are equal.

Table A32. PLS-Net designs against dense networks at 5 k, 10 k and 15 k parameters on the GTX 1650 (CIFAR-10, recipe R0, 200 epochs; three seeds; mean ± SD). Differences are PLS-Net minus the network, with 95 % Welch intervals. At 10 k the networks of the standard slot (7,900 and 7,390 parameters) and the next larger sizes (11,266 and 10,540) are shown.

| Slot | Network | Parameters | Test accuracy (%) | Training time (min) | Difference (95 % CI) |
|---|---|---|---|---|---|
| 5 k | PLS-Net v2111 | 5,226 | 76.71 ± 0.59 | 5.3 | – |
| 5 k | ResNet-tiny | 5,130 | 75.12 ± 0.10 | 5.5 | +1.59 (+0.17 to +3.01) |
| 5 k | RepNet | 4,798 | 74.63 ± 1.00 | 6.0 | +2.08 (+0.04 to +4.12) |
| 10 k | PLS-Net v1015 | 10,006 | 82.84 ± 0.09 | 10.6 | – |
| 10 k | ResNet-tiny | 7,900 | 78.53 ± 0.57 | 6.3 | +4.31 (+2.92 to +5.69) |
| 10 k | RepNet | 7,390 | 78.25 ± 0.11 | 6.8 | +4.59 (+4.36 to +4.81) |
| 10 k | ResNet-tiny (larger) | 11,266 | 80.75 ± 0.22 | 7.0 | +2.09 (+1.61 to +2.57) |
| 10 k | RepNet (larger) | 10,540 | 80.57 ± 0.45 | 7.5 | +2.27 (+1.19 to +3.34) |
| 15 k | PLS-Net v1114 | 15,606 | 84.51 ± 0.40 | 8.1 | – |
| 15 k | ResNet-tiny | 15,228 | 82.16 ± 0.16 | 7.7 | +2.35 (+1.49 to +3.22) |
| 15 k | RepNet | 14,248 | 82.48 ± 0.31 | 8.3 | +2.04 (+1.20 to +2.87) |

![Fig. A7. Parameter count against the five axes (CIFAR-10, recipe R0, 200 epochs, RTX 5060): test accuracy, training time, GPU latency (eager, batch 1), CPU latency (one thread) and peak training memory for PLS-Net (best variant per size), ECN, ResNet-tiny and RepNet at 5 k, 10 k, 15 k and 117 k parameters. Accuracy: mean of three seeds with ±1 SD. ECN time and memory at 5 k to 15 k come from an earlier state of the machine and are not comparable with the other points; ECN latency was measured only at 117 k. PLS-Net in red.](results/figures_pls/en/fig1_parametros_5sumbu.png)

### D.10. The final recipe and the training length for PLS-Net (XK, XV, XY, XO, XH, XA)

Section C.1 shows that the distillation and CutMix recipe lifts ResNet-tiny and ECN on CIFAR-100 at 582 k and 445 k parameters and lowers the accuracy of ECN on CIFAR-10 at 5 to 15 k parameters. We tested whether the weight-shared PLS-Net behaves like the dense networks, in a sequence of stages whose protocols were fixed before the data. The recipe is a ResNet-18 teacher trained for 150 epochs, distillation with weight 0.7 and temperature 4, CutMix, and training on the 50,000 images of the training and validation sets (eager mode, 200 epochs).

On CIFAR-10 the recipe lifts v2028 from 91.16 % (R0) to 92.36 ± 0.01 % (three seeds, 17.4 minutes; Table A33). Because the recipe also adds 11 % more training images, we separated the effect with the same 45,000 images: a screen of six training configurations on v2028 (XH1; three seeds, validation accuracy only; reference 91.61 %) gave +0.80 points for distillation with CutMix, and between −0.01 and +0.11 for 400 epochs, label smoothing, weight averaging (EMA), CutMix alone and distillation alone; the only configuration above the pre-specified threshold of +0.30 was confirmed with new seeds (XH2): 92.08 ± 0.06 % against 91.22 ± 0.11 % for R0, a gain of +0.86 points (95 % CI +0.63 to +1.09) at 3.5 times the training time (teacher time not counted). The recipe does not help the dense networks: ResNet-tiny is 0.21 points lower with the recipe (89.78 % against 89.99 %), and ResNet-8, 88.00 ± 0.18 % against 89.00 %. Among the networks of the 69 k-parameter class of Section D.12, the recipe adds only +0.29 and +0.32 points. For ECN at 117 k the recipe gives 93.50 % (one seed, 110.4 minutes), 1.6 points above its R0 mean; at 5 k to 15 k parameters the recipe lowered it (Section C.1).

Table A33. Effect of the final recipe and of the training length (CIFAR-10, RTX 5060, 200 epochs unless stated; mean ± SD). The recipe uses 50,000 training images (45,000 for R0), which accounts for part of each gain; the same-data gain is given for v2028 only (XH2). Training times of the recipe runs do not include the teacher.

| Network | Configuration | Seeds | Test accuracy (%) | Training time (min) |
|---|---|---|---|---|
| PLS-Net v2028 | R0 | 3 | 91.16 ± 0.10 | 5.2 |
| PLS-Net v2028 | distillation + CutMix, same 45,000 images (XH2) | 3 | 92.08 ± 0.06 | 18.5 |
| PLS-Net v2028 | final recipe (XY1) | 3 | 92.36 ± 0.01 | 17.4 |
| PLS-Net v2028 | final recipe, 400 epochs (XO1) | 3 | 92.78 ± 0.30 | 39.8 |
| PLS-Net v1 | final recipe (XK) | 3 | 91.66 ± 0.20 | 14.9 |
| ResNet-tiny | final recipe (XK) | 3 | 89.78 ± 0.07 | 18.1 |
| ResNet-8 | final recipe (XA2) | 3 | 88.00 ± 0.18 | 16.7 |
| PLS-Net v2309 (69 k, Section D.12) | final recipe (XA2) | 3 | 89.55 ± 0.03 | 16.3 |
| ECN | R0 | 3 | 91.86 ± 0.17 | 94.8 |
| ECN | final recipe (XV7) | 1 | 93.50 | 110.4 |

The comparison with ECN depends on which ECN is meant. Against ECN trained with R0 (91.86 ± 0.17 %, three seeds), v2028 with the final recipe is ahead by +0.50 points (95 % CI +0.08 to +0.92) in 17.4 against 94.8 minutes; with 400 epochs the gain is +0.92 (+0.31 to +1.53) in 39.8 minutes, but the 400-epoch schedule is not significantly better than the 200-epoch one (+0.42, 95 % CI −0.32 to +1.16). With the same data and the same 45,000 images, v2028 with distillation and CutMix is tied with ECN R0 (+0.22, −0.15 to +0.59). Against ECN with the same recipe, the PLS-Net is behind: −1.14 points at 200 epochs and −0.72 at 400, but ECN with the recipe has a single seed, so these figures carry no interval. The sound statement is therefore: with the recipe, PLS-Net v2028 exceeds ECN trained without it, in about 18 % (200 epochs; 17 to 21 % across the three ECN runs, whose times range from 83.0 to 101.6 minutes) to 42 % (400 epochs) of its training time, and is below ECN trained with it. Of 25 scored predictions in the XY, XH and XO stages, 14 were met.

![Fig. A8. Test accuracy against training time for the 117 k-parameter class on CIFAR-10 (RTX 5060, 200 epochs). Filled markers: recipe R0 (45,000 images). Hollow markers joined by arrows: the final recipe (distillation and CutMix, 50,000 images; teacher time not counted). ECN with the recipe has one seed. PLS-Net in red.](results/figures_pls/en/fig2_acuracia_tempo.png)

### D.11. PLS-Net against ECN and against ResNet-tiny on nine datasets (XE2, XW6, XW7)

Two pre-specified questions remained open after Section D.2: whether PLS-Net is more accurate than ECN on more datasets than one, and whether the claim that v1 is not less accurate than ResNet-tiny and trains faster, which three seeds supported on five datasets of nine, holds with more seeds. For the first we trained ECN with two further seeds and v2028 (and v2030, a second design from the same screen) with three seeds for 50 epochs on the nine datasets (XE2, XW7). Table A34 shows that v2028 is not more accurate than ECN on any dataset: it is behind on CIFAR-10 (−0.79 points, 95 % CI −1.47 to −0.11) and BloodMNIST (−0.46, −0.87 to −0.05) and tied on the other seven (intervals include zero), at a training time that ECN exceeds by 13.1 to 17.0 times. The pre-specified claim of an advantage over ECN on at least three datasets is therefore not reached; of the 11 predictions of this stage, one was met (the time ratio of at least 8).

Table A34. PLS-Net v2028 against ECN on nine datasets (recipe R0, 50 epochs, RTX 5060; three seeds each; difference is v2028 minus ECN with 95 % Welch intervals; time ratio is ECN over v2028 from the same state of the machine).

| Dataset | v2028 accuracy (%) | ECN accuracy (%) | Difference (95 % CI) | Outcome | Time ratio |
|---|---|---|---|---|---|
| CIFAR-10 | 90.25 | 91.04 | −0.79 (−1.47 to −0.11) | behind | 15.6 |
| CIFAR-100 | 66.80 | 66.95 | −0.16 (−0.66 to +0.35) | tie | 15.8 |
| Fashion-MNIST | 94.23 | 94.45 | −0.22 (−0.48 to +0.04) | tie | 15.0 |
| MNIST | 99.68 | 99.67 | +0.01 (−0.10 to +0.12) | tie | 14.6 |
| KMNIST | 98.62 | 98.77 | −0.16 (−0.36 to +0.05) | tie | 15.3 |
| SVHN | 96.65 | 96.54 | +0.11 (−0.07 to +0.30) | tie | 17.0 |
| EuroSAT | 97.43 | 97.97 | −0.54 (−1.19 to +0.11) | tie | 15.3 |
| GTSRB | 97.89 | 98.40 | −0.51 (−1.19 to +0.17) | tie | 15.5 |
| BloodMNIST | 97.18 | 97.64 | −0.46 (−0.87 to −0.05) | behind | 13.1 |

For the second question we added seven seeds for v1 and ResNet-tiny on each dataset (XW6; ten seeds per cell, 126 runs), keeping rules K1 and K2 of Section D.2 unchanged: class D (the upper bound of the time ratio is below 0.85 and the lower bound of the accuracy difference lies between −0.5 and 0) or D+ (the same time condition and a lower bound above zero); rule K2 calls the claim supported when v1 is in class D or D+ on at least seven of the nine datasets. With ten seeds the claim for v1 holds on **nine of nine** datasets, with class D+ on four: CIFAR-10 (+0.76 points, 95 % CI +0.55 to +0.96; time ratio 0.53), Fashion-MNIST (+0.33, +0.22 to +0.45; 0.59), KMNIST (+0.48, +0.40 to +0.56; 0.59) and SVHN (+0.25, +0.16 to +0.35; 0.54); on the other five the intervals contain zero (CIFAR-100 −0.04, MNIST +0.02, EuroSAT −0.06, GTSRB +0.70 with the interval −0.05 to +1.45, BloodMNIST +0.02) and v1 trains in 0.55 to 0.62 of the time. With three seeds v1 reached class D or D+ on five datasets only (Section D.2), because the intervals were wide: the class T of CIFAR-100, EuroSAT and GTSRB came from the scatter of ResNet-tiny and not from a lower mean. With ten seeds rule K2 is met (nine of nine; seven were required), so the statement "only partly supported" in Sections D.2 and D.7 and in the earlier abstract describes the three-seed result and is superseded by this one. The equal-time rules E1 and E2 of Section D.6, which were supported in part on five of nine datasets, were not repeated with more seeds and keep their reported status.

![Fig. A9. Difference in test accuracy between PLS-Net v2028 and ECN, ResNet-8, RepNet and ResNet-tiny on nine datasets (50 epochs, RTX 5060, recipe R0; Welch 95 % intervals; three seeds per model, ten for ResNet-tiny). Filled red: PLS-Net ahead (interval above zero); open: tie; gray square: PLS-Net behind.](results/figures_pls/en/fig4_floresta_9dataset.png)

### D.12. Designs inside the cost box of ResNet-8, and depth-variable inference (XM, XL, XA)

ResNet-8 (75,050 parameters, 12.2 M MACs) has the lowest training time, GPU-eager latency on the GTX 1650, memory and MACs among the dense networks, and no PLS-Net design of 108 k parameters or more can dominate it on cost. We asked whether a smaller PLS-Net could. Forty designs with 62,000 to 75,050 parameters and at most 12.24 M MACs (stem with or without space-to-depth, block types as above; sampled with a fixed seed from 1,001 designs) were screened for 25 epochs with ResNet-8 and the seven public networks in the same stage (XM1), and 24 designs built from new blocks whose batch normalisation is shared across iterations and so folds into the convolution at inference, with the residual sum fused into one kernel (XL1), were screened in the same way. The rule required dominance on seven axes (accuracy, training time, GPU latency, CPU latency, memory, MACs, parameters; tolerances of 0.20 points and 2 %) and confirmation at 200 epochs with new seeds.

At 25 epochs no design of XM1 dominated any of eight rivals. The single barrier against ResNet-8 was GPU eager latency at batch size 1 (0.77 to 1.44 ms against 0.67 ms), and four designs were worse than ResNet-8 on that axis alone; the other six axes were already within tolerance. In XL1 one design (v2410, 68,466 parameters) dominated ResNet-8, marginally and only within the tolerances. At 200 epochs it was 2.00 points below ResNet-8 (87.12 ± 0.73 % against 89.12 ± 0.18 %; 95 % CI −3.69 to −0.32), a winner's-curse and short-horizon effect: the design had been selected from 24 at 25 epochs. Of the three designs promoted from XM1 (v2309, v2308, v2304; 64.6 k to 68.5 k parameters), none was ahead of ResNet-8 at 200 epochs: 89.27 ± 0.13, 89.13 ± 0.08 and 88.61 ± 0.14 % against 89.00 ± 0.20 % (differences +0.26, +0.13 and −0.39; all intervals contain zero), and all three were behind ResNet-tiny and RepNet. These designs are therefore equal in accuracy to ResNet-8 with up to 14 % fewer parameters, which is not a win. With the final recipe they reach 89.55 and 89.45 % against 88.00 % for ResNet-8 with the recipe (+1.56 points, 95 % CI +1.13 to +1.98 for v2309), but ResNet-8 without the recipe (89.00 %) is the fairer reference, and then the gain is 0.55 points for 6.5 times the training time (Section D.10). Of 18 predictions in the XM and XL stages, five were met.

Depth-variable inference. The shared block can be trained with a random number of iterations per batch and run with any number at inference, giving one network with several operating points. We trained such a design (v2501; 111,366 parameters; six iterations at most; GTX 1650, three seeds, 200 epochs) with a control of the same design trained with six fixed iterations (v2502), and a Lite design (v2503; 69,130 parameters). Table A35 shows that accuracy rises sharply from one to two iterations and then is flat: at two iterations v2501 reaches 91.05 % with 18.5 M MACs and 0.68 ms of GPU latency, against 91.15 % for v2028 with 22.7 M MACs and 0.84 ms (same session), and further iterations add nothing (91.08 % at six). Training the depth-variable network takes 0.72 times the time of the fixed six-iteration control, but at six iterations it is 0.37 points below it (−0.37, 95 % CI −0.89 to +0.14), which crosses the margin of 0.30 that we had fixed in advance for this comparison. The Lite design at two iterations is 0.26 points below ResNet-8 (88.91 against 89.17 %) with 25 % fewer MACs but a GPU latency 44 % higher (0.59 against 0.41 ms). We did not train the control that matters for a claim of superiority, a network of the same design with two fixed iterations, so we do not claim that depth-variable training is better than training a two-iteration network; the finding is that six iterations are not needed for this design. Of 12 predictions, six were met.

Table A35. Depth-variable PLS-Net on the GTX 1650 (CIFAR-10, recipe R0, 200 epochs, seeds 3 to 5; one set of weights evaluated at k iterations; costs measured in one session on an idle machine with random weights). The dense references were measured in the same session; their accuracy is from the same stage (ResNet-8) or from Table A31.

| Network | k | Test accuracy (%) | MACs (M) | GPU latency, eager (ms) | CPU latency, one thread (ms) |
|---|---|---|---|---|---|
| v2501 (111,366 parameters) | 1 | 89.87 ± 0.19 | 15.4 | 0.52 | 0.87 |
| v2501 | 2 | 91.05 ± 0.18 | 18.5 | 0.68 | 1.07 |
| v2501 | 3 | 91.04 ± 0.10 | 21.6 | 0.84 | 1.28 |
| v2501 | 6 | 91.08 ± 0.15 | 31.0 | 1.31 | 1.88 |
| v2502 (six fixed iterations) | 6 | 91.45 ± 0.25 | 31.0 | 1.31 | 1.88 |
| v2503 (69,130 parameters) | 1 | 87.75 ± 0.09 | 8.0 | 0.44 | 0.60 |
| v2503 | 2 | 88.91 ± 0.23 | 9.2 | 0.59 | 0.74 |
| v2503 | 6 | 89.05 ± 0.23 | 14.2 | 1.21 | 1.33 |
| PLS-Net v2028 (fixed three) | 3 | 91.15 ± 0.31 | 22.7 | 0.84 | 1.30 |
| ResNet-8 | – | 89.17 ± 0.22 | 12.2 | 0.41 | 0.68 |
| ResNet-tiny | – | 90.20 ± 0.18 | 17.5 | 0.42 | 0.89 |
| RepNet | – | 90.29 ± 0.26 | 15.3 | 0.29 | 0.68 |

![Fig. A10. The design search: (a) accuracy at 25 epochs against time per epoch for 37 PLS-Net designs of the 117 k class (red) and the public networks (RTX 5060); (b) 64 designs inside the cost box of ResNet-8, as the difference in validation accuracy to ResNet-8 against the ratio of GPU latency to that of ResNet-8. Design v2410 is +0.22 points at 25 epochs and −2.00 points at 200 epochs.](results/figures_pls/en/fig8_busca_desenho.png)

## Appendix E. Twenty datasets, significance tests, tuning, predictions and full discussion

### E.1. Ranking on five axes and the leadership rule (XG)

Because no design dominates, we asked a descriptive question that can be answered without dominance: on how many axes and datasets does a PLS-Net design rank first? For each of the nine datasets of Section D.2 and each of 12 models (PLS-Net v1, v2002, v2006 and v2028; ResNet-tiny; RepNet; ResNet-8; MobileNetV3-small; MobileNetV2; ShuffleNetV2; GhostNet; ECN) we ranked five axes (test accuracy, training time and peak training memory from the runs of each dataset at 50 epochs; GPU-eager and CPU latency from the session of Section B.4, which does not depend on the dataset) and averaged the ranks. The rule that a PLS-Net design "leads" was fixed before the data: the lowest mean rank, with a margin of at least 0.20 over the best non-PLS model, both with five axes and with four (without memory, whose absolute values shift by up to 1.6 times between sessions and which is the noisiest axis). We added v2002 ("fast"; widths (16, 32, 64), no block in stage 1; 108,522 parameters) and v2006 for this rule.

PLS-Net v2002 has the lowest mean rank on five axes (3.36 against 4.44 for ResNet-8; Table A36) and ranks first on seven of the nine datasets, but the rule is not met: without memory its margin over ResNet-8 is −0.11 (3.75 against 3.64). The advantage comes from cost (training time, rank 1.3; memory, 1.8; CPU latency, 3.0) and not from accuracy (mean rank 6.7 of 12): v2002 is 0.70 points more accurate than ResNet-8 at 200 epochs (95 % CI +0.49 to +0.90) and trains in 0.85 of its time (0.82 to 0.88), but it has more parameters (108,522 against 75,050), MACs (19.4 M against 12.2 M) and GPU latency (1.45 against 0.87 ms). The raw accuracy rank understates it, since it counts a difference of 0.01 points as one position: counting only the models that are significantly more accurate, the mean accuracy rank of v2002 is 3.4. With the accuracy weight raised to three, v2002 and v2028 are ahead (4.30 and 4.54 against 5.68 for ResNet-8), but the weight is a choice and is reported separately.

Table A36. Mean rank over nine datasets and 12 models (1 = best; 50 epochs, recipe R0, RTX 5060; descriptive, no statistical test). Mean ranks per axis: accuracy / training time / memory / GPU latency / CPU latency.

| Model | Five axes | Four axes (no memory) | Accuracy weight three | Rank 1 on datasets | Mean rank per axis |
|---|---|---|---|---|---|
| PLS-Net v2002 | 3.36 | 3.75 | 4.30 | 7 | 6.7 / 1.3 / 1.8 / 4.0 / 3.0 |
| ResNet-8 | 4.44 | 3.64 | 5.68 | 2 | 8.8 / 1.8 / 7.7 / 3.0 / 1.0 |
| PLS-Net v1 | 4.91 | 4.58 | 4.78 | 0 | 4.4 / 2.9 / 6.2 / 6.0 / 5.0 |
| PLS-Net v2006 | 5.24 | 5.31 | 4.98 | 0 | 4.3 / 4.9 / 5.0 / 5.0 / 7.0 |
| RepNet | 5.29 | 4.28 | 5.78 | 0 | 7.0 / 7.1 / 9.3 / 1.0 / 2.0 |
| PLS-Net v2028 | 5.33 | 5.69 | 4.54 | 0 | 2.6 / 7.2 / 3.9 / 7.0 / 6.0 |
| ResNet-tiny | 5.98 | 5.00 | 6.17 | 0 | 6.7 / 7.3 / 9.9 / 2.0 / 4.0 |
| MobileNetV3-small | 7.78 | 8.31 | 8.92 | 0 | 11.8 / 4.4 / 5.7 / 9.0 / 8.0 |
| ShuffleNetV2 | 7.91 | 8.69 | 7.59 | 0 | 6.8 / 8.0 / 4.8 / 10.0 / 10.0 |
| MobileNetV2 | 9.07 | 8.64 | 8.63 | 0 | 7.6 / 10.0 / 10.8 / 8.0 / 9.0 |
| GhostNet | 9.11 | 10.72 | 9.33 | 0 | 9.9 / 11.0 / 2.7 / 11.0 / 11.0 |
| ECN | 9.58 | 9.39 | 7.29 | 0 | 1.6 / 12.0 / 10.3 / 12.0 / 12.0 |

![Fig. A11. Mean rank over nine datasets (1 = best) on five axes and three summaries for 12 models (50 epochs, RTX 5060, recipe R0). Memory is the noisiest axis (its absolute values shift between sessions), so a column without it is shown. The PLS-Net rows are labelled in red.](results/figures_pls/en/fig5_peringkat.png)

Taken together the results say that no single PLS-Net design is best on every axis, and that the family offers three operating points: v2002 for training cost, v2028 for accuracy among networks that train quickly, and v1 between them. In a seven-axis Pareto analysis none of them dominates ResNet-8, which sets the cost floor, and none reaches the accuracy of ECN, which sets the accuracy ceiling; the family is on the Pareto front but is not dominant.

### E.2. Extension to twenty datasets, including medical and natural images (XX)

Three of the nine datasets above are saturated (MNIST, KMNIST, SVHN), where differences between models are within 0.1 to 0.5 points and rank differences are mostly noise. We therefore extended the benchmark to twenty datasets with the same protocol (recipe R0, 50 epochs, bf16 and CUDA graph, no per-dataset tuning, official test splits; for MedMNIST the official training and validation sets are pooled and re-split with a fixed seed into the original sizes, for the natural-image datasets 10 % of the training pool is held out for validation): seven MedMNIST datasets [45] at 28×28 (RetinaMNIST, DermaMNIST, OrganCMNIST, OrganSMNIST, OCTMNIST, PathMNIST and TissueMNIST; no horizontal flip for the Organ datasets) and four natural-image datasets at 32×32 (Oxford-IIIT Pets [47], 37 classes; STL-10 [48]; Imagenette [49]; Tiny-ImageNet, 200 classes). The 12 models are those of Section E.1. Each was run with three seeds except ECN, which has three seeds on the small datasets and one seed on the four large ones (OCTMNIST, PathMNIST, TissueMNIST and Tiny-ImageNet), because of its cost; 388 runs in all. The parameter limit is 117,450 (129,060 for CIFAR-100; 133,272, the size of ECN at 200 classes, for Tiny-ImageNet). Tiny-ImageNet had been run before (Section C.3) at a limit of 117,450 without PLS-Net, which does not fit that limit at 200 classes; the limit was raised here so that all twelve models can be compared, and these runs differ from those of Section C.3 in budget and schedule. The two PLS-Net variants that matter below, v2028 and v2002, were chosen on CIFAR-10 only, so these eleven datasets were not used in any selection. The claims, the definition of a "single winner" and the predictions were fixed before any of these runs (project log, 16 November). (C1) A PLS-Net design leads the five-axis and the four-axis mean rank over all twenty datasets, with a margin of at least 0.20 over the best non-PLS model. (C2) v2028 is not significantly less accurate than the seven non-ECN networks in at least 90 % of the dataset-by-network pairs (126 of 140). (C3) The number of the other 11 models that a PLS-Net design dominates on seven axes is reported; dominance over all of them was declared impossible in advance, because ResNet-8 has fewer parameters, MACs and latency than any PLS-Net design of the 117 k class and ECN is more accurate on several datasets.

Tables A37 and A38 give the test accuracy of all twelve models on all twenty datasets, and Table A39 gives their training time.

Table A37. Test accuracy (%) on the twenty datasets, first six models: mean ± SD over the seeds (three; ten for PLS-Net v1 and ResNet-tiny on the first nine datasets); 50 epochs, recipe R0, RTX 5060. Bold: the highest mean of the twelve models on that dataset (the last row: the highest mean over the datasets).

| Dataset | PLS-Net v1 | PLS-Net v2002 | PLS-Net v2006 | PLS-Net v2028 | ResNet-tiny | RepNet |
|---|---|---|---|---|---|---|
| CIFAR-10 | 89.70 ± 0.18 | 89.00 ± 0.21 | 89.92 ± 0.08 | 90.25 ± 0.20 | 88.94 ± 0.25 | 89.37 ± 0.23 |
| CIFAR-100 | 63.49 ± 0.26 | 62.36 ± 0.05 | 63.53 ± 0.17 | 66.80 ± 0.23 | 63.53 ± 0.36 | 62.54 ± 0.18 |
| Fashion-MNIST | 94.14 ± 0.12 | 93.74 ± 0.11 | 94.07 ± 0.10 | 94.23 ± 0.08 | 93.80 ± 0.13 | 93.80 ± 0.13 |
| MNIST | 99.66 ± 0.04 | 99.64 ± 0.02 | 99.66 ± 0.05 | **99.68 ± 0.05** | 99.64 ± 0.05 | 99.61 ± 0.02 |
| KMNIST | 98.69 ± 0.09 | 98.58 ± 0.06 | 98.66 ± 0.12 | 98.62 ± 0.10 | 98.21 ± 0.08 | 98.11 ± 0.08 |
| SVHN | 96.47 ± 0.11 | 96.43 ± 0.09 | 96.43 ± 0.22 | **96.65 ± 0.09** | 96.22 ± 0.09 | 96.09 ± 0.10 |
| EuroSAT | 97.29 ± 0.10 | 96.92 ± 0.19 | 97.24 ± 0.10 | 97.43 ± 0.31 | 97.35 ± 0.17 | 97.65 ± 0.11 |
| GTSRB | 97.12 ± 0.66 | 97.58 ± 0.37 | 97.73 ± 0.60 | 97.89 ± 0.33 | 96.42 ± 0.91 | 97.43 ± 0.18 |
| BloodMNIST | 97.23 ± 0.17 | 97.04 ± 0.18 | 97.21 ± 0.20 | 97.18 ± 0.20 | 97.21 ± 0.13 | 97.14 ± 0.24 |
| RetinaMNIST | 48.83 ± 1.94 | 51.50 ± 1.73 | 49.92 ± 0.88 | 49.92 ± 1.46 | 50.08 ± 2.02 | 49.33 ± 1.61 |
| DermaMNIST | 77.04 ± 0.10 | 77.44 ± 0.44 | 77.42 ± 0.32 | **78.30 ± 0.13** | 78.15 ± 0.66 | 77.27 ± 0.51 |
| OrganCMNIST | 92.77 ± 0.24 | 92.98 ± 0.08 | 93.02 ± 0.27 | **93.30 ± 0.16** | 92.95 ± 0.17 | 93.14 ± 0.03 |
| OrganSMNIST | 81.42 ± 0.14 | 81.40 ± 0.07 | 81.66 ± 0.20 | 81.89 ± 0.16 | 81.65 ± 0.22 | 81.57 ± 0.30 |
| OCTMNIST | 78.83 ± 0.06 | 79.57 ± 0.76 | 79.10 ± 1.08 | 79.57 ± 0.40 | 79.77 ± 1.46 | 78.70 ± 1.18 |
| PathMNIST | 84.48 ± 2.64 | 86.43 ± 1.94 | 86.20 ± 4.11 | 87.18 ± 0.89 | **87.64 ± 2.03** | 86.11 ± 1.30 |
| TissueMNIST | 70.82 ± 0.10 | 70.42 ± 0.13 | 70.66 ± 0.15 | 71.52 ± 0.13 | 69.94 ± 0.17 | 69.78 ± 0.09 |
| Oxford-IIIT Pets | 34.75 ± 1.37 | 35.70 ± 1.42 | 36.71 ± 1.38 | 37.90 ± 1.92 | 39.04 ± 0.53 | **40.70 ± 1.11** |
| STL-10 | 68.65 ± 0.62 | 67.98 ± 0.21 | 68.55 ± 0.24 | 69.65 ± 0.34 | 69.31 ± 0.50 | **70.38 ± 0.72** |
| Imagenette | 81.39 ± 0.58 | 80.82 ± 0.65 | 81.49 ± 0.39 | **82.19 ± 0.04** | 82.05 ± 0.65 | 81.90 ± 0.49 |
| Tiny-ImageNet | 42.38 ± 0.62 | 41.60 ± 0.40 | 42.58 ± 0.28 | 46.05 ± 0.06 | 41.52 ± 0.18 | 41.89 ± 0.01 |
| Mean over the 20 datasets | 79.76 | 79.86 | 80.09 | **80.81** | 80.17 | 80.13 |

Table A38. Test accuracy (%) on the twenty datasets, the other six models (same conditions and meaning of bold as Table A37; * one seed).

| Dataset | ResNet-8 | MobileNet V3-small | MobileNet V2 | ShuffleNet V2 | GhostNet | ECN |
|---|---|---|---|---|---|---|
| CIFAR-10 | 87.68 ± 0.27 | 84.71 ± 0.17 | 88.88 ± 0.25 | 88.02 ± 0.41 | 85.95 ± 0.21 | **91.04 ± 0.33** |
| CIFAR-100 | 59.70 ± 0.28 | 58.18 ± 0.67 | 63.13 ± 0.50 | 63.98 ± 0.33 | 58.84 ± 0.34 | **66.95 ± 0.21** |
| Fashion-MNIST | 93.50 ± 0.15 | 92.57 ± 0.14 | 93.34 ± 0.20 | 93.20 ± 0.10 | 92.62 ± 0.08 | **94.45 ± 0.13** |
| MNIST | 99.67 ± 0.01 | 99.55 ± 0.06 | 99.60 ± 0.05 | 99.62 ± 0.06 | 99.62 ± 0.04 | 99.67 ± 0.04 |
| KMNIST | 98.07 ± 0.12 | 97.99 ± 0.07 | 98.54 ± 0.02 | 98.54 ± 0.08 | 98.27 ± 0.08 | **98.77 ± 0.06** |
| SVHN | 96.06 ± 0.06 | 95.83 ± 0.10 | 96.63 ± 0.01 | 96.59 ± 0.08 | 96.28 ± 0.05 | 96.54 ± 0.07 |
| EuroSAT | 97.12 ± 0.29 | 95.36 ± 0.17 | 96.80 ± 0.26 | 96.74 ± 0.03 | 96.45 ± 0.28 | **97.97 ± 0.16** |
| GTSRB | 95.25 ± 1.32 | 96.77 ± 0.55 | 97.46 ± 0.19 | 97.89 ± 0.34 | 97.11 ± 0.09 | **98.40 ± 0.15** |
| BloodMNIST | 96.98 ± 0.16 | 96.30 ± 0.95 | 96.46 ± 0.09 | 96.73 ± 0.09 | 96.39 ± 0.44 | **97.64 ± 0.15** |
| RetinaMNIST | 49.75 ± 2.05 | 44.00 ± 0.66 | 51.17 ± 0.63 | 50.50 ± 2.18 | **51.92 ± 0.58** | 44.25 ± 1.64 |
| DermaMNIST | 77.64 ± 0.10 | 77.06 ± 0.53 | 75.08 ± 2.88 | 76.87 ± 0.08 | 76.24 ± 0.52 | 77.44 ± 0.55 |
| OrganCMNIST | 92.61 ± 0.31 | 91.93 ± 0.15 | 92.73 ± 0.12 | 92.66 ± 0.14 | 92.50 ± 0.14 | 93.23 ± 0.17 |
| OrganSMNIST | 80.99 ± 0.06 | 80.62 ± 0.15 | 81.40 ± 0.38 | 81.38 ± 0.12 | 81.14 ± 0.07 | **82.33 ± 0.62** |
| OCTMNIST | 78.73 ± 0.65 | 77.13 ± 1.17 | 77.10 ± 2.01 | 78.60 ± 0.44 | 76.77 ± 1.53 | **80.10*** |
| PathMNIST | 86.81 ± 1.02 | 81.93 ± 0.75 | 86.30 ± 1.93 | 77.47 ± 0.67 | 80.89 ± 1.71 | 85.64* |
| TissueMNIST | 69.14 ± 0.11 | 69.27 ± 0.11 | 70.86 ± 0.24 | 71.42 ± 0.16 | 70.33 ± 0.16 | **72.46*** |
| Oxford-IIIT Pets | 37.86 ± 2.06 | 25.20 ± 2.68 | 24.58 ± 0.45 | 27.83 ± 1.64 | 26.86 ± 2.26 | 35.21 ± 2.30 |
| STL-10 | 69.33 ± 0.45 | 62.17 ± 1.26 | 64.48 ± 0.52 | 64.60 ± 0.84 | 65.04 ± 1.34 | 68.71 ± 0.62 |
| Imagenette | 81.05 ± 0.09 | 77.95 ± 0.47 | 80.53 ± 0.66 | 78.21 ± 0.49 | 77.61 ± 0.99 | 82.17 ± 0.56 |
| Tiny-ImageNet | 38.19 ± 0.24 | 39.58 ± 0.20 | 41.97 ± 0.15 | 42.91 ± 0.31 | 39.73 ± 0.35 | **47.91*** |
| Mean over the 20 datasets | 79.31 | 77.21 | 78.85 | 78.69 | 78.03 | 80.54 |

Table A39. Training time (minutes, mean over the seeds) of the twelve models on the twenty datasets (50 epochs, recipe R0, RTX 5060). Bold: the fastest model on that dataset. Total: sum over the datasets; ratio: geometric mean over the datasets of the time divided by that of v2002. v1, v2002, v2006, v2028: PLS-Net; RN-t: ResNet-tiny; Rep: RepNet; RN-8: ResNet-8; MBv3: MobileNetV3-small; MBv2: MobileNetV2; Shuf: ShuffleNetV2. The times of the nine original datasets come from different sessions (Section D.3), and runs of a few seconds on the smallest datasets are noisy.

| Dataset | v1 | v2002 | v2006 | v2028 | RN-t | Rep | RN-8 | MBv3 | MBv2 | Shuf | Ghost | ECN |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CIFAR-10 | 0.81 | **0.61** | 1.11 | 1.37 | 1.52 | 1.35 | 0.62 | 0.81 | 2.41 | 1.36 | 2.71 | 21.4 |
| CIFAR-100 | 0.80 | **0.59** | 1.10 | 1.33 | 1.32 | 1.37 | 0.63 | 0.82 | 2.42 | 1.20 | 2.69 | 21.0 |
| Fashion-MNIST | 0.74 | **0.54** | 0.98 | 1.26 | 1.26 | 1.26 | 0.58 | 0.82 | 2.25 | 1.32 | 2.67 | 19.0 |
| MNIST | 0.74 | **0.54** | 0.95 | 1.26 | 1.26 | 1.26 | 0.57 | 0.82 | 2.24 | 1.32 | 2.69 | 18.4 |
| KMNIST | 0.74 | **0.55** | 0.95 | 1.26 | 1.26 | 1.26 | 0.57 | 0.82 | 2.25 | 1.32 | 2.69 | 19.4 |
| SVHN | 1.17 | **0.86** | 1.59 | 1.96 | 2.23 | 2.01 | 0.92 | 1.22 | 3.58 | 2.07 | 4.00 | 33.3 |
| EuroSAT | 0.35 | 0.28 | 0.49 | 0.60 | 0.66 | 0.63 | **0.27** | 0.45 | 1.14 | 0.66 | 1.32 | 9.17 |
| GTSRB | 0.44 | **0.33** | 0.60 | 0.74 | 0.81 | 0.75 | 0.34 | 0.50 | 1.35 | 0.66 | 1.57 | 11.4 |
| BloodMNIST | 0.18 | 0.20 | 0.28 | 0.34 | 0.30 | 0.31 | **0.13** | 0.34 | 0.61 | 0.35 | 0.78 | 4.34 |
| RetinaMNIST | 0.04 | **0.01** | 0.04 | 0.05 | 0.04 | 0.05 | 0.01 | 0.11 | 0.11 | 0.07 | 0.16 | 0.38 |
| DermaMNIST | 0.15 | **0.08** | 0.17 | 0.22 | 0.21 | 0.24 | 0.08 | 0.31 | 0.42 | 0.22 | 0.61 | 2.31 |
| OrganCMNIST | 0.22 | **0.13** | 0.27 | 0.34 | 0.33 | 0.34 | 0.15 | 0.31 | 0.65 | 0.38 | 0.92 | 4.18 |
| OrganSMNIST | 0.22 | **0.14** | 0.26 | 0.34 | 0.34 | 0.35 | 0.16 | 0.29 | 0.64 | 0.37 | 0.82 | 4.51 |
| OCTMNIST | 1.39 | **0.94** | 1.77 | 2.27 | 2.29 | 2.31 | 1.06 | 1.62 | 4.14 | 2.40 | 5.15 | 31.6 |
| PathMNIST | 1.28 | **0.87** | 1.59 | 2.08 | 2.09 | 2.04 | 0.97 | 1.49 | 3.82 | 2.22 | 4.65 | 29.1 |
| TissueMNIST | 2.35 | **1.61** | 2.99 | 3.82 | 3.87 | 3.90 | 1.79 | 2.66 | 6.96 | 4.06 | 8.42 | 53.4 |
| Oxford-IIIT Pets | 0.08 | **0.04** | 0.08 | 0.11 | 0.13 | 0.12 | 0.05 | 0.12 | 0.22 | 0.11 | 0.29 | 1.46 |
| STL-10 | 0.09 | **0.06** | 0.11 | 0.15 | 0.17 | 0.15 | 0.06 | 0.15 | 0.29 | 0.16 | 0.36 | 2.05 |
| Imagenette | 0.17 | **0.10** | 0.20 | 0.26 | 0.31 | 0.28 | 0.12 | 0.22 | 0.52 | 0.28 | 0.61 | 3.98 |
| Tiny-ImageNet | 1.59 | **1.06** | 2.00 | 2.60 | 3.14 | 2.68 | 1.25 | 1.63 | 3.63 | 2.29 | 5.31 | 41.9 |
| Total | 13.5 | **9.5** | 17.5 | 22.4 | 23.5 | 22.7 | 10.4 | 15.5 | 39.6 | 22.8 | 48.4 | 332.3 |
| Ratio to v2002 | 1.50 | **1.00** | 1.91 | 2.43 | 2.53 | 2.49 | 1.06 | 1.98 | 4.49 | 2.53 | 5.61 | 33.77 |

Over the twenty datasets ECN is the most accurate model on 11, PLS-Net v2028 on five, RepNet on two, and ResNet-tiny and GhostNet on one each. v2028 nevertheless has the highest mean accuracy, and the sign of its small mean advantage over ECN depends on two datasets: v2028 is above ECN on nine of the twenty, the median difference is −0.16 points, and the mean difference of +0.27 points becomes −0.17 without RetinaMNIST (+5.67) and Oxford-IIIT Pets (+2.69), the two datasets on which ECN falls furthest behind (a descriptive check made after the data). v2002 is the fastest model to train on 18 datasets and ResNet-8 on two (EuroSAT and BloodMNIST); summed over the twenty datasets the training time is 9.5 minutes for v2002, 10.4 for ResNet-8, 22.4 for v2028 and 332.3 for ECN.

The added datasets are not saturated: the best accuracy ranges from 40.70 % (Pets) to 93.30 % (OrganCMNIST), and the gap between the best and the worst model is at least three points on nine of the eleven (Tables A37 and A38; the exceptions are OrganCMNIST, 1.37 points, and OrganSMNIST, 1.71). No model is best everywhere: PLS-Net v2028 is the most accurate on DermaMNIST, OrganCMNIST and Imagenette, ECN on OrganSMNIST, OCTMNIST, TissueMNIST and Tiny-ImageNet (one seed on the last three), RepNet on Pets and STL-10, ResNet-tiny on PathMNIST and GhostNet on RetinaMNIST.

Over all twenty datasets (Fig. 5), v2028 is never significantly less accurate than any of the seven non-ECN networks: of the 140 dataset-by-network pairs it is ahead in 82 and tied in 58, and behind in none, so claim C2 is met (140 of 140; 126 were required). "Tied" means not shown to differ: with three seeds the power to detect a difference of a few tenths of a point is low and several intervals are wide (Pets, for example), so the result says that v2028 is not worse than a rival by more than the width of the interval, not that the two are equivalent. It is ahead of ResNet-8 on 11 datasets, of ResNet-tiny on eight, of RepNet on seven, of MobileNetV2 on ten, of ShuffleNetV2 on 13, of GhostNet on 16 and of MobileNetV3-small on 17. On the four natural-image datasets it is ahead of ResNet-8 on Imagenette (+1.15 points) and Tiny-ImageNet (+7.86) and of ResNet-tiny and RepNet on Tiny-ImageNet (+4.54 and +4.16), where it is the most accurate non-ECN model, and tied elsewhere; on Pets RepNet and ResNet-tiny (by 2.80 and 1.14 points) and on STL-10 RepNet (by 0.72) are ahead of it on the means, but not significantly. Against ECN, on the 16 datasets with at least two ECN seeds v2028 is ahead on one (RetinaMNIST, +5.67 points), tied on 13 and behind on two (CIFAR-10, −0.79; BloodMNIST, −0.46); on the four datasets with one ECN seed the differences are −0.53 (OCTMNIST), +1.54 (PathMNIST), −0.95 (TissueMNIST) and −1.86 (Tiny-ImageNet) and are indicative only. The mean accuracy over the twenty datasets is 80.81 % for v2028 and 80.54 % for ECN, a descriptive difference of +0.27 points that is dominated by the low-accuracy datasets and is not a test; ECN needs 13 to 16 times the training time of v2028 on the four natural-image datasets (41.9 against 2.6 minutes on Tiny-ImageNet).

Fig. 5 and Table A40 give the five-axis ranking (accuracy, training time, peak training memory, GPU eager latency and CPU latency; training time and memory from the runs of each dataset, latencies from the CIFAR-10 session of Section B.4). PLS-Net v2002 has the lowest mean rank (3.23 against 4.00 for ResNet-8) and ranks first on 13 of the 20 datasets (ResNet-8 on seven). With memory removed the order reverses: ResNet-8 3.46 and v2002 3.59. The margin of the best PLS-Net design over the best other model is therefore +0.77 on five axes and −0.125 on four, so claim C1 is not met, as on the nine original datasets (+1.09 and −0.11). On the seven MedMNIST datasets alone the same rule was met (+0.89 and +0.29), which shows that the outcome depends on which datasets are pooled and is the reason for fixing the set of twenty in advance. As in Section E.1, the advantage of v2002 comes from cost (mean rank 1.1 for training time, 1.8 for memory, 3.0 for CPU latency) and not from accuracy (6.2); the best mean accuracy rank is that of v2028 (2.5), ahead of ECN (2.9). With the accuracy weight raised to three the order is v2002 (4.08), v2028 (4.79) and ResNet-8 (5.13), reported separately because the weight is a choice.

Table A40. Mean rank over twenty datasets and 12 models (1 = best; 50 epochs, recipe R0, RTX 5060; descriptive). Mean ranks per axis: accuracy / training time / memory / GPU latency / CPU latency.

| Model | Five axes | Four axes (no memory) | Accuracy weight three | Rank 1 on datasets | Mean rank per axis |
|---|---|---|---|---|---|
| PLS-Net v2002 | 3.23 | 3.59 | 4.08 | 13 | 6.2 / 1.1 / 1.8 / 4.0 / 3.0 |
| ResNet-8 | 4.00 | 3.46 | 5.13 | 7 | 8.0 / 1.9 / 6.2 / 3.0 / 1.0 |
| RepNet | 5.05 | 4.14 | 5.39 | 0 | 6.2 / 7.3 / 8.7 / 1.0 / 2.0 |
| PLS-Net v1 | 5.13 | 4.95 | 5.34 | 0 | 5.8 / 3.0 / 5.8 / 6.0 / 5.0 |
| PLS-Net v2006 | 5.64 | 5.36 | 5.41 | 0 | 4.8 / 4.6 / 6.8 / 5.0 / 7.0 |
| PLS-Net v2028 | 5.72 | 5.55 | 4.79 | 0 | 2.5 / 6.8 / 6.4 / 7.0 / 6.0 |
| ResNet-tiny | 5.75 | 4.67 | 5.64 | 0 | 5.3 / 7.3 / 10.1 / 2.0 / 4.0 |
| MobileNetV3-small | 7.71 | 8.35 | 8.74 | 0 | 11.3 / 5.1 / 5.2 / 9.0 / 8.0 |
| ShuffleNetV2 | 7.97 | 8.84 | 7.82 | 0 | 7.5 / 7.9 / 4.5 / 10.0 / 10.0 |
| GhostNet | 9.12 | 10.68 | 9.29 | 0 | 9.7 / 11.0 / 2.9 / 11.0 / 11.0 |
| MobileNetV2 | 9.20 | 8.70 | 8.80 | 0 | 7.8 / 10.0 / 11.2 / 8.0 / 9.0 |
| ECN | 9.48 | 9.71 | 7.59 | 0 | 2.9 / 12.0 / 8.6 / 12.0 / 12.0 |

Claim C3 is not met: no PLS-Net design dominates more than one of the other 11 models on seven axes (v2002 dominates v1 and nothing else; v2028, v1 and v2006 dominate none), and dominance over ResNet-8 is excluded by the parameter, MAC and latency figures stated above. Of the 24 predictions recorded for this program, 14 were met. The failures are informative: ECN did not have the highest mean accuracy over the twenty datasets (v2028 did; predicted at 85 % for ECN), v2028 was ahead of RepNet and of ResNet-tiny on only one MedMNIST dataset each (two were predicted), v2028 was behind ECN on none of the four MedMNIST datasets with three ECN seeds (three or more were predicted), v2028 was not ahead of ECN on any natural-image dataset, and claims C1 and C3 failed. The predictions that held concern the datasets (all eleven are below the saturation limits we set, with a gap of at least three points on nine of them) and the position of v2002 on training cost (first on all seven MedMNIST datasets). What can be stated is therefore narrower than the aim of a single dominant winner: over twenty datasets PLS-Net v2028 has the best mean accuracy of the 12 models, is never significantly less accurate than seven of the other eleven and is tied with ECN on 13 of 16 datasets, and v2002 is the cheapest to train and has the lowest five-axis mean rank. Neither leads the four-axis ranking, no design dominates, ECN remains significantly more accurate than v2028 on two datasets, and ResNet-8 remains cheaper in parameters, MACs and latency. Limits specific to this extension are the small image size (28×28 or 32×32), one ECN seed on four datasets, training times of a few seconds on the smallest datasets (which makes their time ranks noisy), and latencies taken from a single CIFAR-10 session. A post hoc significance analysis of the same twenty datasets follows in Section E.3.

### E.3. Which differences are statistically supported? A post hoc test family over the twenty datasets

The claims of Sections E.1 and E.2 rest on ranks and on per-dataset Welch intervals. To see which pairwise differences between PLS-Net and its rivals are supported across datasets, we ran one family of tests that was not part of the decision rules. The comparisons, the axes, the definition of "significant", the decision rules and six predictions were written to the project log before the new p-values were computed (18 November); a narrower analysis of 11 selected p-values (accuracy and training time of v2028 and v2002 against some rivals) had been computed earlier, so the predictions are only partly blind.

The family has 72 tests: three PLS-Net variants (v2002, v2006, v2028) × eight rivals (ResNet-tiny, RepNet, ResNet-8, MobileNetV3-small, MobileNetV2, ShuffleNetV2, GhostNet, ECN) × three axes that have replication across datasets (mean accuracy, training time, peak training memory), each tested with the paired two-sided Wilcoxon test over the twenty datasets (Section A.5). Latency, MACs and parameters have one value per model, cannot be tested this way, and are given in Table 6 with the other summary figures.

Table A41. All 72 tests. Accuracy difference = PLS-Net minus rival (points; positive favours PLS-Net); training-time and peak-memory ratios = PLS-Net divided by rival (below 1 favours PLS-Net); p = two-sided Wilcoxon over twenty datasets; * p < 0.05; † p < 0.05 after Holm's correction over the 72 tests.

| PLS-Net | Rival | Accuracy difference (points) | p | Training-time ratio | p | Peak-memory ratio | p |
|---|---|---|---|---|---|---|---|
| v2002 | ResNet-tiny | −0.32 | 0.245 | 0.396† | <0.0001 | 0.791† | <0.0001 |
| v2002 | RepNet | −0.27 | 0.641 | 0.401† | <0.0001 | 0.822† | 0.0001 |
| v2002 | ResNet-8 | +0.55 | 0.058 | 0.942† | 0.0012 | 0.871† | 0.0002 |
| v2002 | MobileNetV3-small | +2.65† | <0.0001 | 0.504† | <0.0001 | 0.883† | 0.0003 |
| v2002 | MobileNetV2 | +1.00* | 0.049 | 0.223† | <0.0001 | 0.731† | <0.0001 |
| v2002 | ShuffleNetV2 | +1.17 | 0.076 | 0.396† | <0.0001 | 0.928* | 0.0037 |
| v2002 | GhostNet | +1.83† | <0.0001 | 0.178† | <0.0001 | 0.946* | 0.036 |
| v2002 | ECN | −0.69* | 0.014 | 0.030† | <0.0001 | 0.789† | <0.0001 |
| v2006 | ResNet-tiny | −0.08 | 1.000 | 0.755† | <0.0001 | 0.923† | <0.0001 |
| v2006 | RepNet | −0.04 | 0.165 | 0.764† | <0.0001 | 0.958 | 0.143 |
| v2006 | ResNet-8 | +0.78* | 0.027 | 1.796† | <0.0001 | 1.016 | 0.985 |
| v2006 | MobileNetV3-small | +2.88† | <0.0001 | 0.961 | 0.898 | 1.029 | 0.388 |
| v2006 | MobileNetV2 | +1.24* | 0.0023 | 0.424† | <0.0001 | 0.852† | <0.0001 |
| v2006 | ShuffleNetV2 | +1.40* | 0.033 | 0.754† | <0.0001 | 1.083* | 0.027 |
| v2006 | GhostNet | +2.06† | 0.0001 | 0.340† | <0.0001 | 1.103* | 0.0056 |
| v2006 | ECN | −0.46* | 0.025 | 0.056† | <0.0001 | 0.920 | 0.053 |
| v2028 | ResNet-tiny | +0.64* | 0.019 | 0.964 | 0.143 | 0.915† | <0.0001 |
| v2028 | RepNet | +0.68* | 0.0064 | 0.976* | 0.0056 | 0.950 | 0.083 |
| v2028 | ResNet-8 | +1.50† | <0.0001 | 2.294† | <0.0001 | 1.008 | 0.956 |
| v2028 | MobileNetV3-small | +3.61† | <0.0001 | 1.227* | 0.0073 | 1.021 | 0.729 |
| v2028 | MobileNetV2 | +1.96† | 0.0001 | 0.542† | <0.0001 | 0.845† | <0.0001 |
| v2028 | ShuffleNetV2 | +2.12† | <0.0001 | 0.963 | 0.083 | 1.074 | 0.143 |
| v2028 | GhostNet | +2.78† | 0.0001 | 0.434† | <0.0001 | 1.094* | 0.033 |
| v2028 | ECN | +0.27 | 0.709 | 0.072† | <0.0001 | 0.913* | 0.048 |

Of the 72 tests, 54 have p < 0.05 and 18 do not. Among the 54, PLS-Net is ahead in 46 and behind in eight; after Holm's correction over all 72 tests, 36 wins and two losses remain, and both losses concern training time (v2006 and v2028 against ResNet-8). By variant, v2002 has 19 wins and one loss among its 20 significant tests. The loss is accuracy against ECN (−0.69 points, p = 0.014, not after Holm). It is significantly cheaper than all eight rivals in training time (ratio 0.030 against ECN, 0.942 against ResNet-8; all eight after Holm) and in peak memory (ratios 0.73 to 0.95; six of eight after Holm), but its accuracy is significantly higher only against MobileNetV3-small, GhostNet and, nominally, MobileNetV2; against ResNet-8 (+0.55 points, p = 0.058), ResNet-tiny, RepNet and ShuffleNetV2 it is not shown to differ. v2028 is significantly more accurate than each of the seven non-ECN rivals (+0.64 to +3.61 points; five of the seven after Holm, the exceptions being ResNet-tiny and RepNet at +0.64 and +0.68 points) but is not shown to differ from ECN (+0.27 points, p = 0.71). It has three significant losses: training time against ResNet-8 (2.29 times, p < 0.0001) and MobileNetV3-small (1.23 times, p = 0.0073) and peak memory against GhostNet (1.09 times, p = 0.033). Its training time is within 4 % of that of ResNet-tiny and ShuffleNetV2 (not significant) and 2.4 % below that of RepNet (nominally significant); against ECN it is 13.9 times faster (p < 0.0001). v2006 lies between the two (17 significant tests, 13 wins and four losses; it needs 1.80 times the training time of ResNet-8). Per dataset, with Welch intervals on accuracy against the seven non-ECN rivals (140 pairs each), v2028 is ahead in 82 pairs, tied in 58 and behind in none, v2002 is ahead in 52, tied in 77 and behind in 11, and v2006 is ahead in 56, tied in 79 and behind in five.

Restricting attention to the 54 significant tests, PLS-Net wins 85 % of them (46 of 54), so the PLS-Net family as a whole is the more frequent winner among significant results. Four points limit what this means. (i) No single variant wins on accuracy and cost against all rivals: the rule fixed in advance for a single winner, a significant win over all eight rivals in both accuracy and training time with no significant loss, is met by none of the three variants (v2002 loses to ECN in accuracy and is not shown more accurate than four rivals; v2028 loses in training time to ResNet-8 and MobileNetV3-small and is not shown more accurate than ECN). (ii) The filter removes inconclusive cells, in particular accuracy against ECN, the strongest rival: no variant is significantly more accurate than ECN, and v2002 and v2006 are less accurate at the nominal level (not after Holm). (iii) Axes without replication cannot enter a p-value filter, and these are where PLS-Net does not win: among the 12 models, v2002, v2006 and v2028 rank 4th, 5th and 7th in GPU latency, 3rd, 7th and 6th in CPU latency (one session; in a second, complete session the GPU order was the same and the CPU order differed, with v2002 fourth), 3rd, 6th and 10th in parameters and 8th, 11th and 9th in MACs. (iv) Significance is not size: some wins are small (2.4 % in training time for v2028 against RepNet; 0.6 to 0.7 points in accuracy against ResNet-tiny and RepNet), and with 72 tests about 3.6 significant results are expected by chance if no effect existed anywhere. The conclusions of Sections E.1 and E.2 therefore stand: neither leadership nor dominance, a cheap-to-train variant (v2002), the most accurate variant against the non-ECN rivals (v2028), and ECN not beaten in accuracy.

Six predictions were recorded for this analysis: that PLS-Net wins at least 80 % of the significant tests (met: 85.2 %), that there is at least one significant loss beyond v2002 against ECN in accuracy (met: seven more), that v2028 has no significant accuracy loss (met), that no variant meets the single-winner rule (met), that at least ten wins survive Holm's correction (met: 36) and that there is at least one significant memory loss (met: three). All six were met, but because 11 of the p-values had been seen when they were written, they are not added to Table A44.

### E.4. Can automatic tuning of the training hyperparameters improve PLS-Net? An Optuna study (OPT)

The recipe R0 (SGD with Nesterov momentum, learning rate 0.4, weight decay 5·10⁻⁴, 15 % warm-up, cosine schedule) was fixed for all models in Section A.2 and was not tuned for PLS-Net. A reviewer may ask whether an automatic search would find a better configuration for v2028, the most accurate variant. We tested this with Optuna [30] using its Tree-structured Parzen Estimator sampler [29] (seed 20261118). The protocol, the search space, the selection rule, the confirmation and seven predictions were written to the project log before any run (18 November). The search space has five hyperparameters: learning rate (log-uniform, 0.05 to 1.0), weight decay (log-uniform, 10⁻⁴ to 2·10⁻³), warm-up fraction (0 to 0.3), momentum (0.8 to 0.97) and label smoothing (0 to 0.2). The architecture was not tuned: random searches over architectures had already been run (Sections D.4, D.5 and D.9).

Each trial trains v2028 on CIFAR-10 (45,000 training and 5,000 validation images, 50 epochs, seed 0, batch size 256, bf16, CUDA graph, crop and flip, no distillation, CutMix or averaging of weights) on the RTX 5060 and reports the validation accuracy; the test accuracy of each run is recorded but never used. The first trial is the R0 configuration (a single reference run, so it indicates the run-to-run noise at this length only roughly), followed by 30 trials proposed by Optuna. The configuration with the highest validation accuracy among the 30 is selected, and "worth confirming" means that it exceeds the R0 trial by at least 0.30 points, the threshold used in Section D.9. Whatever the outcome, the selected configuration is then trained for 200 epochs on three new seeds (3, 4 and 5) and compared with R0 on the same seeds (the runs of Section D.9) with a Welch 95 % interval; it is "better" only if the lower bound is above zero.

**Search.** All trials are listed in Table A42. The best of the 30 trials (trial 25) reached a validation accuracy of 91.06 % against 90.70 % for the R0 trial, a gain of +0.36 points that meets the threshold of 0.30 fixed in advance. 5 of the 30 trials exceeded the R0 trial in validation accuracy and 1 reached the threshold; the lowest validation accuracy among the 30 was 88.18 % (0 trials below 80 %). The selected configuration was learning rate 0.109, weight decay 8.96e-04, warm-up fraction 0.191, momentum 0.956, label smoothing 0.021. The Spearman correlation between the logarithm of the learning rate and the validation accuracy over the 30 trials is 0.12 (p = 0.533; descriptive, 30 points). Optuna's importance estimate (a random-forest-based evaluator on 30 trials, so only indicative) is: label smoothing 0.81; warm-up fraction 0.06; weight decay 0.05; momentum 0.05; learning rate 0.03. The search took 42.7 minutes of GPU time for 31 trials. The validation accuracy of a single 50-epoch run has a noise of a few tenths of a point (the best of 30 noisy runs is optimistic by construction, the winner's curse), so the gain of the selected trial over the R0 trial is an upper estimate of what tuning can deliver; the confirmation exists to measure that.

Table A42. The 31 trials of the Optuna search (v2028, CIFAR-10, 50 epochs, seed 0, validation accuracy; the test accuracies are in the supplementary material and were not used).

| Trial | Learning rate | Weight decay | Warm-up fraction | Momentum | Label smoothing | Validation accuracy (%) |
|---|---|---|---|---|---|---|
| 0 (R0) | 0.400 | 5.00e-04 | 0.150 | 0.900 | 0.000 | 90.70 |
| 1 | 0.054 | 1.80e-03 | 0.125 | 0.891 | 0.023 | 90.86 |
| 2 | 0.183 | 9.19e-04 | 0.162 | 0.844 | 0.150 | 89.60 |
| 3 | 0.516 | 4.30e-04 | 0.046 | 0.931 | 0.193 | 90.32 |
| 4 | 0.072 | 9.29e-04 | 0.149 | 0.904 | 0.048 | 89.88 |
| 5 | 0.153 | 1.91e-04 | 0.207 | 0.868 | 0.163 | 89.18 |
| 6 | 0.057 | 1.47e-04 | 0.230 | 0.875 | 0.178 | 88.18 |
| 7 | 0.092 | 1.54e-03 | 0.194 | 0.907 | 0.011 | 90.94 |
| 8 | 0.890 | 1.25e-04 | 0.021 | 0.813 | 0.017 | 90.44 |
| 9 | 0.212 | 1.94e-03 | 0.234 | 0.957 | 0.087 | 88.70 |
| 10 | 0.062 | 1.17e-04 | 0.243 | 0.931 | 0.002 | 90.12 |
| 11 | 0.089 | 1.68e-03 | 0.062 | 0.893 | 0.011 | 90.60 |
| 12 | 0.094 | 1.62e-03 | 0.243 | 0.843 | 0.035 | 89.98 |
| 13 | 0.158 | 1.04e-03 | 0.149 | 0.931 | 0.025 | 90.46 |
| 14 | 0.050 | 8.48e-04 | 0.227 | 0.930 | 0.015 | 89.74 |
| 15 | 0.081 | 1.88e-03 | 0.130 | 0.908 | 0.056 | 90.10 |
| 16 | 0.067 | 8.12e-04 | 0.115 | 0.842 | 0.055 | 88.88 |
| 17 | 0.055 | 1.23e-03 | 0.219 | 0.893 | 0.074 | 89.74 |
| 18 | 0.056 | 1.27e-03 | 0.142 | 0.933 | 0.001 | 90.24 |
| 19 | 0.100 | 8.90e-04 | 0.222 | 0.914 | 0.010 | 90.54 |
| 20 | 0.082 | 1.26e-03 | 0.170 | 0.951 | 0.038 | 90.84 |
| 21 | 0.123 | 1.04e-03 | 0.076 | 0.927 | 0.047 | 90.72 |
| 22 | 0.121 | 2.00e-03 | 0.163 | 0.880 | 0.020 | 90.60 |
| 23 | 0.186 | 1.97e-03 | 0.156 | 0.918 | 0.052 | 89.92 |
| 24 | 0.090 | 1.14e-03 | 0.122 | 0.881 | 0.015 | 90.70 |
| 25 (best) | 0.109 | 8.96e-04 | 0.191 | 0.956 | 0.021 | 91.06 |
| 26 | 0.117 | 1.56e-03 | 0.283 | 0.929 | 0.011 | 90.54 |
| 27 | 0.138 | 1.21e-03 | 0.160 | 0.968 | 0.004 | 90.04 |
| 28 | 0.051 | 1.94e-03 | 0.157 | 0.845 | 0.022 | 89.96 |
| 29 | 0.084 | 7.25e-04 | 0.154 | 0.875 | 0.010 | 89.74 |
| 30 | 0.069 | 1.74e-03 | 0.223 | 0.866 | 0.024 | 89.24 |

**Confirmation.** On the three new seeds at 200 epochs, R0 reaches 91.16 ± 0.10 % test accuracy and the tuned configuration 91.00 ± 0.21 % (Table A43); the difference is −0.16 points (Welch 95 % CI −0.60 to +0.29, p = 0.339). The tuned hyperparameters are not better than R0 at 200 epochs: the point estimate of the difference is −0.16 points (95 % CI −0.60 to +0.29, which includes zero), and the mean validation accuracy of the three runs is 91.72 % against 91.61 % for R0 (+0.11 points, again within noise). The gain of +0.36 points in validation accuracy that selected the configuration at 50 epochs therefore did not carry over to the full schedule. This is consistent with the winner's curse and with the short-horizon bias that Section D.12 documented for architectures, but three seeds per side cannot separate either from a true difference of zero or of a few tenths of a point in either direction. The training time per run is 5.33 minutes against 5.24 for R0 (the schedule is the same, so a difference reflects the state of the machine).

Table A43. Confirmation of the selected configuration against R0 (v2028, CIFAR-10, 200 epochs, seeds 3 to 5; test accuracy read once per run).

| Configuration | Test accuracy per seed (3, 4, 5) | Mean ± SD | Validation accuracy (mean) | Training time (min per run) |
|---|---|---|---|---|
| R0 (lr 0.4) | 91.24, 91.19, 91.04 | 91.16 ± 0.10 | 91.61 | 5.24 |
| Optuna-tuned | 90.83, 90.93, 91.24 | 91.00 ± 0.21 | 91.72 | 5.33 |

![Fig. A12. The Optuna study for v2028 on CIFAR-10. (a) Validation accuracy at 50 epochs of the 30 trials, with the best value so far (line) and the R0 trial (dashed). (b) Validation accuracy against the learning rate (log scale); the diamond is R0. (c) Test accuracy at 200 epochs on the new seeds 3 to 5 for R0 and for the selected configuration (points: seeds; bar: mean). Red: the Optuna trials and the selected configuration; gray: R0.](results/figures_pls/en/fig12_optuna.png)

Of the seven predictions recorded for this study, only one was met: P1, best validation accuracy of the 30 trials at least 0.30 above the R0 trial (met; probability 40 %; observed: gain +0.36 points); P2, lower bound of the 95 % interval of tuned minus R0 above zero (not met; probability 20 %; observed: difference −0.16, interval −0.60 to +0.29); P3, mean test accuracy of the tuned configuration not more than 0.10 below R0 (not met; probability 70 %; observed: 91.00 % against 91.16 %); P4, mean test accuracy of the tuned configuration at least 0.30 above R0 (not met; probability 15 %; observed: −0.16 points); P5, learning rate the most important hyperparameter in Optuna's importance estimate (not met; probability 65 %; observed: most important: label smoothing (0.81)); P6, best learning rate between 0.2 and 0.8 (not met; probability 70 %; observed: best learning rate 0.109); P7, at least one of the 30 trials below 80 % validation accuracy (not met; probability 80 %; observed: 0 trials; lowest 88.18 %). Limits of this study: a single architecture, one dataset and one machine; a validation set of 5,000 images and one seed per trial, so differences of a few tenths of a point between trials are within noise; a 50-epoch search used to choose a 200-epoch configuration (the optimum at a short horizon need not be the optimum at a long one, as Section D.12 showed for architectures); no random-search baseline, although random search is a strong baseline for hyperparameters [28], so we cannot say that Optuna is better than random sampling here; and a search space built around R0, whose learning rate and weight decay had been chosen once for a baseline on a small grid (Section A.2), so the search tests whether a configuration chosen for another network is suboptimal for v2028. The same tool could search the architecture or two objectives at once (accuracy and training time); we have not done this, and the earlier random searches over architectures suggest a plateau.

### E.5. Scoring of the predictions recorded since version 1.0

Every stage of Sections D.9 to E.2 and E.4 was preceded by an entry in the project log that fixed the protocol, the decision rules and a subjective probability for each outcome. Table A44 counts how many of those predictions were met. Of 120 scored predictions, 54 (45 %) were met. The failures are informative: they cluster in the claims that PLS-Net would reach a higher absolute accuracy (v2028 below 91.5 % on the GTX 1650; 5 k accuracy below 78 %), would dominate a cheaper network on every axis (XM and XL, two of eight and three of ten met) and would beat ECN on more than one dataset (one of eleven met); the predictions that were met include relative ones, such as a design ahead of ResNet-tiny and RepNet or a recipe gain on the same data. In the tuning study of Section E.4 only the prediction that the search would find a configuration worth confirming was met; the low probabilities given to a confirmed improvement (20 % and 15 %) were borne out, while the predictions that the tuned configuration would not fall more than 0.10 below R0 (70 %), about the best learning rate (0.2 to 0.8, 70 %), the most important hyperparameter (the learning rate, 65 %) and the presence of divergent trials (80 %) were wrong. We did not compare the stated probabilities with the outcomes (calibration), because the number of predictions per program is small.

Table A44. Predictions recorded before the data and scored since version 1.0 (count of predictions met; the full wording and the scoring of each are in the project log).

| Program | Content | Predictions met |
|---|---|---|
| XZ | wide search on two GPUs; 5 k, 10 k and 15 k replication (Section D.9) | 9 of 17 |
| XH | training configurations and architectures for v2028 (Section D.10) | 5 of 11 |
| XY | two configurations, "fast" and "strong" (Section D.10) | 7 of 9 |
| XO | 400 epochs with the final recipe (Section D.10) | 2 of 5 |
| XE2, XW7 | PLS-Net against ECN on nine datasets (Section D.11) | 1 of 11 |
| XM | designs inside the cost box of ResNet-8, 25 and 200 epochs (Section D.12) | 2 of 8 |
| XL | shared-BN blocks, 25 and 200 epochs (Section D.12) | 3 of 10 |
| XA | depth-variable inference and the recipe on weight-shared networks (Sections D.10 and D.12) | 6 of 12 |
| XG | five-axis ranking and leadership rule (Section E.1) | 4 of 6 |
| XX | twenty-dataset extension: seven MedMNIST, four natural-image datasets, claims C1 to C3 (Section E.2) | 14 of 24 |
| OPT | Optuna study of the training hyperparameters of v2028 (Section E.4) | 1 of 7 |
| Total | | 54 of 120 |

### E.6. Full discussion and limitations

**The limits of the main-text findings, in one place.** ECN is the most accurate network on more datasets than PLS-Net (11 against five for v2028, and at every model size tested; Sections D.8, D.9 and E.2), and the mean advantage of v2028 over ECN is small, depends on two datasets (RetinaMNIST and Oxford-IIIT Pets; without them it is −0.17 points) and is not statistically significant (+0.27 points, p = 0.71; Section E.3); it is +0.73 points on the eleven datasets that took no part in design (p = 0.41) and −0.30 points on the nine design datasets, where ECN is significantly more accurate (p = 0.016; Section F.1), and it is −0.02 points after equal tuning of all models (Holm p = 0.59; Section F.2); trained for 200 epochs PLS-Net is not significantly more accurate than ECN trained for 50 (Section F.6); at about 10 k parameters ECN is 7.5 points more accurate than ResNet-tiny (Sections B.1 to C.3). PLS-Net is not faster than dense networks at inference, nor per training step (0.95 to 0.98 of the step time of ResNet-tiny on an idle GPU, with 1.49 times its peak memory; Section F.3), and at 64×64 with the same stem on both its speed advantage over dense networks disappears (0.88 to 0.89; Section F.4), v2028 needs 2.29 times the training time of ResNet-8 (v2006 1.80 times; these are the two losses that survive Holm's correction), and most of the speed advantage over dense networks comes from channel alignment and needs a GPU with tensor cores (on the GTX 1650 it disappears, ratio 1.00, while v1 remains 11.7 times faster than ECN and 1.57 points less accurate; Sections D.3 and D.11). v2002 is less accurate than ECN (−0.69 points, p = 0.014). Two rules fixed in advance failed: a PLS-Net design leads the mean rank on five axes (v2002: 3.23 against 4.00 for ResNet-8, margin 0.77; Table A40) but not on four axes without memory (margin −0.125), and no variant dominates more than one other network on seven axes (Section E.2). The final recipe lowers the accuracy of small networks (5 k to 128 k parameters on CIFAR, and on Tiny-ImageNet) and remains below ECN trained with the same recipe (one seed), and automatic tuning with Optuna did not improve v2028 on new seeds (−0.16 points, 95 % CI −0.60 to 0.29; Sections C.1 to C.3, D.10 and E.4). PLS-Net was designed after the first results and is exploratory; images are 28×28 or 32×32 apart from one pilot at 64×64, and there is no ImageNet-scale or edge-device test (the int8 tests of Section F.7 are on one laptop CPU); cost was measured on two consumer GPUs and two CPUs; ECN is our reconstruction, tuned with 10 trials against 15 for the others; most cells have three seeds (one for ECN on four datasets) and only the training seed varies (the data split was varied on CIFAR-10 only and added little; Section F.5), so the intervals understate the total variance [37]; the tests across datasets are post hoc; and the baselines were compared under one recipe and, in Section F.2, after an equal tuning on CIFAR-10 only, with one seed per trial, without per-dataset tuning. Of the 120 predictions scored in the later stages of the project, 54 were met (Section E.5), and of the predictions of the major-revision stage 26 of 34 were met (Section F.8). The table of claims below lists every claim with its evidence and status, including those that are not supported.

**Summary of the evidence.** Table A45 lists each claim of the paper with the evidence and its status under the rules of Section A.5; "supported" refers to the tests named, within the limits stated below.

Table A45. Claims, evidence and status.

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

**The twenty-dataset picture.** The comparison of twelve networks on twenty datasets (838 runs; Sections A.1 and E.2) is the broadest evidence of this paper; where a statement made on CIFAR-10 or on the nine original datasets differs from it, it should be read as limited to those data. PLS-Net v2028 has the highest mean accuracy (80.81 %), 0.27 points above ECN, a difference that is not significant (p = 0.71), whose sign depends on two datasets (Section E.2), and ECN is the most accurate model on more datasets (11 against five). Across datasets v2028 is more accurate than each of the seven non-PLS networks other than ECN (p < 0.05 for each, five of seven after Holm's correction; Section E.3) and is never significantly less accurate than any of them on a single dataset (140 pairs: 82 ahead, 58 tied). Against ECN it is ahead on one, tied on 13 and behind on two of the 16 datasets with at least two ECN seeds. v2002 is the fastest model to train on 18 of the twenty datasets, has the lowest total training time (9.5 minutes, against 10.4 for ResNet-8 and 332.3 for ECN) and the lowest five-axis mean rank, but not the lowest four-axis rank; no design dominates more than one other model.

**What can be claimed.** At equal accuracy, the cheapest networks to train and to run in our study are plain dense CNNs and not the networks with the fewest parameters. This holds for a specific weight-sharing design (ECN) and not for efficient designs in general. Training time is explained by memory traffic better than by MACs, in line with what was found for larger networks [3,6], which suggests designing tiny networks for activation volume and not for parameter count alone. **What cannot.** We do not claim a new architecture or a state-of-the-art accuracy: our best accuracies come from a training recipe applied to a published architecture, using a teacher with many more parameters. The exploratory PLS-Net design of Section D.1 did not meet its pre-specified dominance rule and is not offered as a new mechanism; that it reaches 89 and 90 % in the least time among the models tested is a post hoc observation. The controls of Table A13 separate its sources: the speed advantage over dense networks is channel alignment, whereas the gain in accuracy at equal training time (1.0 to 1.2 points for v1 against an aligned dense network) comes from repeating the shared block at 8×8. On the nine datasets of Section D.2, v1 trains in 0.58 to 0.64 of the time of ResNet-tiny and is not less accurate on eight of them (mean difference +0.32 points), and, with three seeds, the pre-specified statement that it dominates ResNet-tiny was only partly supported (five of nine datasets); with ten seeds it is supported (nine of nine; Section D.11). PLS-Net nevertheless remains an exploratory design, because the equal-time rules of Section D.6 were met only in part and a later confirmation does not remove its post hoc origin. Two searches among 33 variants of v1 at the same parameter limit found no design that met a pre-specified improvement rule (Sections D.4 and D.5); a third search (36 random designs at 117 k and 20 at 5 k parameters, on two GPUs) found v2028 and v2111, and a fourth round of 24 related designs found none better (Section D.9). Within the tests on CIFAR-10 and on the nine original datasets, PLS-Net stands out in five places. First, its training cost and energy against ECN at equal parameters (24 to 34 times lower per step on CIFAR-10, and 24 to 29 times lower training time at 50 epochs on the nine datasets, for an accuracy within 0.45 points of ECN on five of them). Second, its accuracy per unit of training time on CIFAR-10: 1.0 to 1.2 points more accurate than an aligned dense network at equal time and, with new seeds, 0.36 to 0.65 points more accurate than ResNet-tiny at 0.6 times the time. On the other datasets it is ahead of ResNet-tiny at equal training time on five of the seven that could be evaluated, which is fewer than the seven of nine that the pre-specified rule required (Section D.6). Third, among the nine datasets, the harder ones: 1.4 points over the aligned dense network on CIFAR-10 and CIFAR-100. Fourth, with the final recipe: 91.66 % on CIFAR-10, 1.88 points above ResNet-tiny trained the same way (the recipe lowers ResNet-tiny by 0.40 points) and 0.35 points below ECN trained with R0, at 14.9 against 83.0 minutes (the recipe uses a teacher, and ECN was not trained with it). Fifth, against the efficient designs MobileNetV2, ShuffleNetV2 and GhostNet scaled to the same limit: it trains faster on all nine datasets where they were run (1.5 to 4.4 times) and none of them is significantly more accurate (Section D.2). The speed advantage over dense networks is specific to the RTX 5060: on the GTX 1650 it is lost (ratio 1.00; Section D.3). It does not stand out in inference speed, in training time against ResNet-8 (v2028 needs 2.3 times as long; Section E.3), in the maximum accuracy reached (on the nine original datasets ECN is more accurate than v1 on eight; on the twenty datasets ECN is the most accurate model on 11), on saturated datasets such as MNIST, or when narrowed to 5 k parameters, where it ties ResNet-tiny and RepNet in accuracy and training time and is 6.05 points below ECN (Section D.8).

**What the later experiments add.** Five statements are supported by pre-specified rules. (i) v2028, found by a pre-specified search on two GPUs, is more accurate than ResNet-tiny and RepNet on CIFAR-10 at 117 k parameters (by 1.17 and 0.84 points on the RTX 5060, 0.95 and 0.85 on the GTX 1650), and on the GTX 1650 the selected designs at 5 k, 10 k and 15 k parameters are ahead of dense networks of the same size (Section D.9). (ii) v1 is not less accurate than ResNet-tiny and trains in 0.53 to 0.62 of its time on all nine datasets with ten seeds (Section D.11). (iii) With the final recipe v2028 exceeds ECN trained without it (+0.50 points) in about a fifth of the time (Section D.10). (iv) PLS-Net v2002 has the lowest mean rank on five axes among 12 models, on nine datasets and on twenty (Sections E.1 and E.2). (v) On twenty datasets v2028 is never significantly less accurate than the seven non-ECN networks (0 of 140 pairs) and is tied with ECN on 13 of the 16 datasets where the test can be run (Section E.2); across datasets it is significantly more accurate than each of the seven (Wilcoxon, post hoc; Section E.3). The following are not supported. v2028 is not significantly more accurate than ECN on any of the nine original datasets at 50 epochs (Section D.11); on the twenty-dataset extension it is ahead on one of 16 testable datasets and is not shown to differ from ECN across datasets (Sections E.2 and E.3); with the final recipe it is below ECN trained with the same recipe. No design in the cost box of ResNet-8 beats ResNet-8 at 200 epochs, and screening at 25 epochs overstated such candidates (v2410: +0.22 points at 25 epochs, −2.00 at 200). Depth-variable training gives several operating points but not a higher accuracy. PLS-Net v2002 does not lead the ranking when memory is removed (margin −0.125 on twenty datasets), so "PLS-Net wins on all axes" is not a claim we make (v2028 also needs significantly more training time than ResNet-8 and MobileNetV3-small, Section E.3): no PLS-Net design dominates any rival network on every axis, and none dominates more than one other model (Sections D.9, D.12 and E.2).

**Limitations, in brief.** (i) *Construct validity:* cost is measured on two consumer GPUs and one CPU family, latency at batch size 1 from a single session, energy for the GPU board only. (ii) *Internal validity:* the PLS-Net variants were designed or selected after earlier data were seen and are exploratory; ECN is our reconstruction (tested for an implementation artifact in Section F.3); baselines are compared under a shared recipe and, in Section F.2, after an equal tuning on CIFAR-10 validation data only (ECN with fewer trials). (iii) *External validity:* images are 28×28 or 32×32 and there are twenty datasets; there is one pilot at 64×64 (Section F.4), CPU latency on a laptop only (Section F.7), and no ImageNet-scale or edge-device test. (iv) *Statistical conclusion validity:* three seeds per cell (one for ECN on four datasets); only the training seed (initialisation, data order, augmentation) is varied in most experiments, and the data split only on CIFAR-10, where it added little (Section F.5); the sampling error of the test sets is not included, so intervals understate the total variance [37]; the 72-test family is post hoc; datasets are not strictly independent; "not significant" is not equivalence. The details follow.

**Limitations.** ECN is our reconstruction, and PLS-Net was designed after the XT results were known, with its variants selected on a single seed (Section D.1). Resolution is 32×32 (EuroSAT and GTSRB were reduced to this size, and their splits differ from the usual protocols; Section D.2). We used two consumer GPUs and laptop and desktop CPUs; no edge device. The speed rule assumes three seeds and a GPU used by one process, and absolute times depend on implementation. Baselines were first compared under the shared recipe (a sensitivity check was registered for any baseline more than two points behind) and were then tuned with an equal budget on CIFAR-10 validation data (Section F.2); a per-dataset tuning was not done, ECN received 10 trials against 15, and the tuning of one dataset did not transfer to the others. The activation-volume analysis is exploratory, confirms in a new regime a relation reported for scaled regular CNNs [6], and does not establish causation; it also does not predict the speed of designs whose widths align with the hardware, since PLS-Net trains about twice as fast as the volume suggests (Section D.1). Energy covers the GPU board only, and the GTX 1650 runs close to its power cap (ECN draws 6 % less power than the dense models), so that energy is nearly proportional to time there. Literature figures were read from the cited papers and not re-run. A restart of the laptop between experiments changed the training time of the unaligned ResNet-tiny by about +19 % (1.36 to 1.62 minutes for 50 epochs) without changing that of the aligned networks (0.78 and 0.80 minutes), so time ratios are compared only within the same state of the machine (Section D.3). The 5 k-parameter comparison with ECN (Section D.8) mixes states of the machine, so its time ratio is indicative only, and it covers one dataset and eight narrow variants. In the equal-time experiment on the other datasets (Section D.6), five of the eighteen comparisons could not be evaluated (EuroSAT and BloodMNIST for both rivals, GTSRB for the aligned dense network), because on these small datasets a difference of a few seconds puts the time of v1 outside the interval spanned by the two schedules of the rival; the 25- and 50-epoch schedules were fixed in advance, and for these datasets the evidence is the comparison at equal epochs. The later experiments add further limits. In the twenty-dataset extension (Section E.2) ECN has one seed on four datasets, the images are 28×28 or 32×32, training times on the smallest datasets last seconds so their time ranks are noisy, and the two PLS-Net variants were chosen on CIFAR-10 only. The accuracy of ECN with the final recipe rests on one seed. The 5 k to 15 k replication and the depth-variable experiments were run on the GTX 1650 only, and the five-axis ranking takes latency from one session on CIFAR-10 and uses a memory axis that shifts between sessions. Training times with the recipe exclude the teacher. Of 120 predictions scored since version 1.0, 54 were met, and several screening results at 25 epochs did not survive confirmation at 200 epochs (Section D.12), so screening gains of a few tenths of a point should not be read as differences between designs. The test family of Section E.3 is post hoc, takes datasets as units (so seed-to-seed variation within a dataset is ignored), and its correction covers only the 72 tests of the family.

## Appendix F. Major-revision stage: confirmation, equal tuning, implementation, resolution, variance, long training and inference

### F.1. Confirmation on the eleven datasets that took no part in design selection (R2)

The twenty-dataset benchmark of Section E.2 is meant to test generality, but nine of its datasets (CIFAR-10, CIFAR-100, Fashion-MNIST, MNIST, KMNIST, SVHN, EuroSAT, GTSRB and BloodMNIST; the design set D9) were used while the PLS-Net variants were developed and selected, whereas the other eleven (seven MedMNIST sets, STL-10, Imagenette, Tiny-ImageNet at 32×32 and Oxford-IIIT Pets; the confirmation set C11) were added afterwards and took part in no selection. We therefore analysed the existing recipe-R0 results separately on the two sets (analysis fixed on 9 December, before the later stages of the project; it re-analyses data that had already been seen, so it is a pre-specified re-analysis and not a blind test). Table A46 gives the difference between v2028 and each rival on D9, on C11 and on all twenty datasets.

Table A46. Confirmation of the claims on the eleven datasets that took no part in design selection (recipe R0, 50 epochs; v2028 minus each rival, mean difference in points over the datasets of each set, bootstrap 95 % interval in parentheses, datasets ahead/behind; Holm-corrected Wilcoxon p over the eight accuracy tests of each set; for ECN the uncorrected Wilcoxon p, as in the pre-specified analysis).

| v2028 minus | Design set (9 datasets) | Confirmation set (11 datasets) | All twenty |
|---|---|---|---|
| ECN | −0.30 (−0.48 to −0.12); 2/7; p = 0.016 | +0.73 (−0.32 to 1.98); 7/4; p = 0.413 | +0.27 (−0.34 to 1.04); 9/11; p = 0.709 |
| ResNet-tiny | +0.82 (0.27 to 1.55); 8/1; Holm 0.031 | +0.49 (−0.20 to 1.43); 7/4; Holm 0.826 | +0.64 (0.14 to 1.25); 15/5; Holm 0.038 |
| RepNet | +0.78 (0.18 to 1.71); 8/1; Holm 0.031 | +0.61 (−0.33 to 1.57); 9/2; Holm 0.369 | +0.68 (0.06 to 1.35); 17/3; Holm 0.019 |
| ResNet-8 | +1.63 (0.50 to 3.18); 9/0; Holm 0.031 | +1.40 (0.49 to 2.80); 11/0; Holm 0.008 | +1.50 (0.69 to 2.55); 20/0; Holm <0.001 |
| MobileNetV3-small | +2.39 (0.90 to 4.34); 9/0; Holm 0.031 | +4.60 (2.78 to 6.71); 11/0; Holm 0.008 | +3.61 (2.29 to 5.12); 20/0; Holm <0.001 |
| MobileNetV2 | +0.87 (0.32 to 1.66); 9/0; Holm 0.031 | +2.84 (0.99 to 5.35); 10/1; Holm 0.039 | +1.96 (0.85 to 3.44); 19/1; Holm <0.001 |
| ShuffleNetV2 | +0.83 (0.24 to 1.51); 8/1; Holm 0.031 | +3.18 (1.24 to 5.43); 10/1; Holm 0.029 | +2.12 (0.97 to 3.52); 18/2; Holm <0.001 |
| GhostNet | +1.91 (0.59 to 3.71); 9/0; Holm 0.031 | +3.49 (1.56 to 5.63); 10/1; Holm 0.034 | +2.78 (1.51 to 4.18); 19/1; Holm <0.001 |

The accuracy lead of v2028 over ECN on the twenty-dataset mean (+0.27 points; Section E.3) comes entirely from the confirmation set, where it is +0.73 points (95 % CI −0.32 to +1.98; ahead on 7 and behind on 4 datasets; p = 0.41) and is not significant. On the design set ECN is significantly more accurate: −0.30 points (95 % CI −0.48 to −0.12; ahead on 2 and behind on 7 of 9 datasets; p = 0.016). Without the two datasets that carried the earlier mean (RetinaMNIST and Oxford-IIIT Pets), the difference over the remaining 18 datasets is −0.17 points (95 % CI −0.50 to +0.18; p = 0.20). Against the seven non-ECN rivals v2028 is significantly more accurate on all seven on D9 (+0.78 to +2.39 points; ResNet-tiny +0.82, Holm p = 0.031). On C11 the lead over ResNet-tiny (+0.49, Holm p = 0.83) and over RepNet (+0.61, Holm p = 0.37) is not significant, whereas the leads over the other five (+1.40 to +4.60 points) are (Holm p from 0.008 to 0.039). The conclusion that v2028 is more accurate than the two dense networks closest to it in accuracy therefore rests on the design set, and the statement that it is more accurate than the five others is confirmed on new data. In training time v2002 is the fastest model on all 11 datasets of C11 (and on 18 of 20 overall); the geometric mean of its time relative to ECN is 0.029 on C11, and that of v2028 is 0.078 on C11 and 0.066 on D9. Of the three predictions recorded in advance, two were met (E2, the pattern of the comparisons with the seven rivals; E3, v2002 the fastest on at least 9 of 11 datasets, observed 11 of 11) and one was not (E1, a difference between v2028 and ECN on C11 that is not significant and smaller than 0.5 points in absolute value: not significant, but +0.73 points).

### F.2. Does equal tuning remove the accuracy edge? (R3)

Every model was tuned with the same search, so that the comparison does not depend on a recipe that favours one design. The search is the one of Section E.4 (Optuna with the Tree-structured Parzen Estimator, seed 20261118; learning rate, weight decay, warm-up fraction, momentum and label smoothing; CIFAR-10, 45,000 training and 5,000 validation images, 50 epochs, seed 0), run for 15 trials for each of the seven non-ECN baselines and for PLS-Net v2002 and v2006 (for v2028 the first 15 trials of the study of Section E.4), and for 10 trials for ECN, whose training is about 14 times longer; this budget is therefore not equal for ECN, and the protocol said so in advance. Selection used the validation accuracy only (the test accuracy of every run was recorded but not used). The three best configurations of each model were trained again on seeds 1 and 2, the configuration with the highest mean validation accuracy over the three seeds was kept, and R0 won ties. A model whose winner was R0 was not trained again. The tuned models were then trained on all twenty datasets with three seeds at 50 epochs. The protocol, the hash of the code and four predictions (T1 to T4) were written to the project log on 9 December, before any run.

Eight of the ten non-ECN models (the seven baselines and v2028) selected a configuration other than R0, and v2002 and v2006 kept R0 (Table A47; R0 was always evaluated as trial 0 in addition to the trials counted). Five of the seven baselines chose a higher learning rate than R0 (0.52 to 0.84 against 0.4) and two a lower one (0.33 and 0.34), all chose some label smoothing (0.02 to 0.19), and v2028 chose a much lower learning rate (0.09) and a higher weight decay (1.5×10⁻³); ResNet-tiny and GhostNet ended with the same configuration (trial 3) because the sampler seed was shared. The selection margin was small: of the five models whose R0 was among the three configurations trained again on three seeds, four (MobileNetV3-small, ShuffleNetV2, GhostNet and v2028) won by less than the seed-to-seed range of the validation accuracy of R0 (for example GhostNet +0.23 points against a range of 1.64 points between the three seeds of R0). For ECN, eleven trials (R0 and ten more; seed 0) were run, the top three by validation accuracy (R0 92.06 %, trial 3 91.40 %, trial 10 91.34 %) were trained again on seeds 1 and 2, and R0 won with a three-seed mean validation accuracy of 91.73 % against 91.34 % and 91.10 %. The ECN comparator in all analyses is therefore the R0 configuration of Section E.2.

Table A47. Equal tuning of all models (Optuna, CIFAR-10 validation accuracy, 50 epochs): selected configuration and change of the twenty-dataset test accuracy against recipe R0 (three seeds per dataset; bootstrap 95 % interval).

| Model | Trials | Selected | Validation accuracy, 3 seeds (%) | Change in mean test accuracy over twenty datasets (points) | p (Wilcoxon, uncorrected) |
|---|---|---|---|---|---|
| ResNet-tiny | 15 | trial 3 | 89.70 | −0.04 (−0.58 to 0.41) | 0.522 |
| RepNet | 15 | trial 12 | 90.13 | +0.10 (−0.37 to 0.48) | 0.070 |
| ResNet-8 | 15 | trial 10 | 88.49 | +0.04 (−0.58 to 0.64) | 0.390 |
| MobileNetV3-small | 15 | trial 11 | 85.70 | −0.46 (−1.30 to 0.11) | 0.452 |
| MobileNetV2 | 15 | trial 15 | 89.81 | −0.18 (−0.65 to 0.24) | 0.841 |
| ShuffleNetV2 | 15 | trial 11 | 88.59 | −0.73 (−1.68 to 0.10) | 0.033 |
| GhostNet | 15 | trial 3 | 86.51 | +0.25 (−0.15 to 0.71) | 0.475 |
| PLS-Net v2002 | 15 | R0 (kept) | 89.39 | 0.00 (not re-run) | – |
| PLS-Net v2006 | 15 | R0 (kept) | 90.31 | 0.00 (not re-run) | – |
| PLS-Net v2028 | 15 | trial 7 | 90.76 | −0.29 (−0.65 to 0.02) | 0.294 |
| ECN | 10 | R0 (kept) | 91.73 | 0.00 (not re-run) | – |

Tuning on CIFAR-10 did not transfer to the other nineteen datasets. The mean change of the twenty-dataset test accuracy was −0.15 points over the seven non-ECN baselines (from −0.73 for ShuffleNetV2 to +0.25 for GhostNet; only ShuffleNetV2 reached an uncorrected p < 0.05, and its change is negative), and −0.29 points for v2028, whose mean over the twenty datasets falls from 80.81 % to 80.53 %, level with ECN (80.54 %; the difference of Table A48, −0.02 points, is computed on unrounded means). The statement that v2028 has the highest mean accuracy of the twelve networks therefore holds for the shared recipe R0 and not after tuning. After tuning (Table A48), v2028 is significantly more accurate than five of the seven tuned non-ECN rivals after Holm's correction over its eight accuracy tests (seven baselines and ECN): ResNet-8 (+1.18 points), MobileNetV3-small (+3.78), MobileNetV2 (+1.85), ShuffleNetV2 (+2.57) and GhostNet (+2.25). It is not shown to differ from ResNet-tiny (+0.40; Holm p = 0.59) or RepNet (+0.29; Holm p = 0.59), nor from ECN (−0.02 points, 95 % CI −0.63 to +0.79; ahead on 7 and behind on 13 datasets; Holm p = 0.59; D9 −0.27, C11 +0.19). The four predictions of this stage were met: the mean change of the baselines was at most 0.5 points (T1, observed −0.15), v2028 stayed nominal against ResNet-tiny and RepNet (T2), v2028 kept the highest mean among the non-ECN models (T3) and ECN changed by at most 0.5 points with v2028 minus ECN not significant (T4; p = 0.26 on the uncorrected test).

Table A48. PLS-Net v2028 after equal tuning against every rival after its own tuning (ECN: recipe R0, which won its tuning; test accuracy, three seeds, 50 epochs; Holm correction over the eight accuracy tests of v2028 against its rivals, separately for the twenty-dataset, the D9 and the C11 column).

| v2028 (tuned) minus | Twenty datasets: mean difference (95 % CI) | Ahead/behind | Holm p | Holm-significant | Design set D9: difference (Holm p) | Confirmation set C11: difference (Holm p) |
|---|---|---|---|---|---|---|
| ResNet-tiny | +0.40 (−0.30 to 1.05) | 12/8 | 0.593 | no | +0.54 (0.082) | +0.28 (1.000) |
| RepNet | +0.29 (−0.27 to 0.83) | 12/8 | 0.593 | no | +0.33 (0.652) | +0.27 (1.000) |
| ResNet-8 | +1.18 (0.50 to 1.98) | 19/1 | <0.001 | yes | +1.11 (0.031) | +1.23 (0.074) |
| MobileNetV3-small | +3.78 (2.31 to 5.52) | 20/0 | <0.001 | yes | +2.15 (0.031) | +5.12 (0.008) |
| MobileNetV2 | +1.85 (0.79 to 3.23) | 19/1 | <0.001 | yes | +0.73 (0.031) | +2.77 (0.041) |
| ShuffleNetV2 | +2.57 (1.24 to 4.23) | 19/1 | <0.001 | yes | +1.11 (0.031) | +3.76 (0.021) |
| GhostNet | +2.25 (1.27 to 3.31) | 19/1 | <0.001 | yes | +1.90 (0.031) | +2.53 (0.049) |
| ECN | −0.02 (−0.63 to 0.79) | 7/13 | 0.593 | no | −0.27 (0.195) | +0.19 (1.000) |

The limits of this study follow from its design. Tuning used a single dataset (CIFAR-10, one of the nine design datasets) and one seed per trial, and the best of 15 noisy trials is optimistic by construction; a search on the validation sets of all twenty datasets, or per-dataset tuning, could change the baselines more. ECN received two thirds of the trials of the others, and its selection of R0 may reflect that smaller budget as well as a good recipe. v2002 and v2006 kept R0 and so were not tuned in practice, and the architecture of every model was left as it was.

### F.3. Is the cost penalty an artifact of our implementation of ECN? (R1)

ECN is our reconstruction, because to our knowledge no official code exists. Two checks bear on it. The reconstruction reproduces all 108 published parameter counts; eight of the nine ECN configurations trained on CIFAR-10 come within ±0.6 points of the published accuracy (the ninth is 1.09 points below), and on CIFAR-100 three of ten do, the others being 0.82 to 3.15 points below (Section C.2). Where it deviates, our ECN is less accurate than the published one, which, if anything, makes our comparisons of accuracy favourable to PLS-Net and not to ECN. Second, we tested whether a faster implementation would remove the penalty. On the RTX 5060, with the GPU idle, we timed one training step of ECN (block 5, 32 channels, 7/8; batch 256, 32×32, bf16) in three implementations: eager mode with channels-last memory, the same network captured in a CUDA graph (the configuration used for every training time in this paper), and a CUDA graph with NCHW memory; `torch.compile` could not be tested because Triton is not available in our Windows environment, and we did not substitute an estimate. Table A49 gives the result. The step of ECN took 143 to 161 ms and that of ResNet-tiny 10 to 12 ms, a ratio of 12.3 (eager), 13.2 (CUDA graph with channels-last, the fastest ECN variant that we could test) and 16.1 (NCHW), with a lower bound of 12.9 on the CUDA-graph ratio. The pre-specified rule for the design penalty (time ratio of at least 2.0 with a lower bound of at least 1.5; K1) is met by a wide margin, as is the prediction that the ratio on the best implementation would be at least 5 (D1). The ratio of the activation volumes (16.7) and that of the lower bounds of the memory traffic (16.7) are close to the measured time ratio (13.2), but the measured step times are only 13 to 15 % of the memory-traffic bound for ECN and 11 to 13 % for ResNet-tiny, so the data do not show that either network is limited by memory bandwidth; they show that the minimum traffic and the measured time scale alike. A kernel written by hand or an official implementation could be faster; we have no evidence on that.

Table A49. Is the cost penalty of our ECN an implementation artifact? Time of one training step (batch 256, 32×32, bf16, RTX 5060, idle GPU; median of 5 repetitions of 200 steps, range in parentheses) for three implementation variants, and the lower bound of the memory traffic (each activation written once and read once at 264 GB/s).

| Model | Activation volume (M elements per image) | Eager, channels-last (ms per step) | CUDA graph, channels-last (ms) | CUDA graph, NCHW (ms) | torch.compile | Roofline floor (ms) |
|---|---|---|---|---|---|---|
| ECN | 5.45 | 147.94 (145.60–149.42) | 142.92 (142.78–146.18) | 161.23 (160.13–164.34) | not testable (no Triton) | 21.18 |
| ResNet-tiny | 0.33 | 12.06 (11.82–12.73) | 10.85 (10.82–11.06) | 9.98 (9.76–10.01) | not testable (no Triton) | 1.27 |
| PLS-Net v2028 | 0.70 | 10.88 (9.66–11.81) | 8.92 (8.78–9.62) | 16.34 (16.17–17.35) | not testable (no Triton) | 2.74 |
| Ratio ECN / ResNet-tiny | 16.7 | 12.3 | 13.2 | 16.1 | – | 16.7 |

We then repeated the timing of the step on a GPU used by one process only and extended it to 64×64 and to the networks of the long-training comparison (Table A50; random inputs, no augmentation, so the step times are not epoch times). At 32×32 one ECN step took 140.3 ms against 8.57 ms for PLS-Net v2028, 8.88 ms for v2528, 9.03 ms for ResNet-tiny and 8.80 ms for RepNet: ECN needs 15.5 to 16.4 times the time of each of the others (the penalty rule is met against ResNet-tiny with a ratio of 15.5 and a ratio of the extremes of 15.3) and 4.6 to 4.8 times the peak memory of the two PLS-Net variants (1.9 GiB against 0.4 GiB). The step of PLS-Net is as fast as that of the dense networks and not faster: its ratio to ResNet-tiny is 0.95 (v2028) and 0.98 (v2528), within the band of 0.9 to 1.1 that we fixed in advance for "equal"; its peak memory is 1.49 times that of ResNet-tiny (394 against 265 MiB), a cost that the dense networks do not pay. At 64×64 the step of ECN took 2.19 s in the first pass of the benchmark and 4.60 s in the second (five repetitions each, with 7,497 MiB, 7.3 GiB, of the 8 GiB of the GPU allocated), against 45 ms for PLS-Net and 46 ms for ResNet-tiny: 49 to 102 times as long, with a median ratio of 75.6; we did not investigate the cause of the change between passes (a memory-pressure effect is a hypothesis that we did not test), so no single ECN time at 64×64 should be quoted. The prediction that the gap would narrow with resolution failed: it widened from 16 to 49 to 102 times. Of the nine predictions written before these measurements, eight were met.

Table A50. Time of one training step and peak memory of the synthetic step on an idle RTX 5060 (batch 256, bf16, channels-last, CUDA graph; median and range of 10 repetitions of 200 steps; random inputs, no augmentation). The ECN step at 64×64 ran at about 2.2 s in the first pass and at about 4.6 s in the second, with 7,497 MiB (7.3 GiB) of the 8 GiB allocated; its median is not a stable measure.

| Model | Parameters | 32×32: ms per step (range) | Peak MiB | ECN ÷ model | 64×64: ms per step (range) | Peak MiB | ECN ÷ model |
|---|---|---|---|---|---|---|---|
| ECN | 108,762 | 140.31 (139.58–140.52) | 1897 | 1.0 | 3397.50 (2193.17–4601.87) | 7497 | 1.0 |
| PLS-Net v2528 | 107,262 | 8.88 (8.82–9.00) | 411 | 15.8 | 45.41 (45.29–45.51) | 1373 | 74.8 |
| PLS-Net v2028 | 114,098 | 8.57 (8.52–8.68) | 394 | 16.4 | 44.95 (44.67–44.97) | 1429 | 75.6 |
| ResNet-tiny | 109,260 | 9.03 (8.99–9.15) | 265 | 15.5 | 46.17 (46.08–46.22) | 962 | 73.6 |
| RepNet | 113,230 | 8.80 (8.76–9.04) | 337 | 15.9 | 44.70 (43.39–46.00) | 1201 | 76.0 |

The same idle-GPU benchmark also repeated the training of 12 runs of the long-training comparison of Section F.6 whose first execution had shared the GPU with another job (six datasets, two PLS-Net variants, seed 0, 200 epochs; Table A51). Their training times were 0.39 to 0.52 times those of the first execution, and the accuracy of the repeated runs differed from the first by 0.58 points on average in absolute value (largest difference 2.75 points), so that a run is reproducible in time only up to the load of the machine and in accuracy only up to the seed noise of the small datasets.

Table A51. Training time of PLS-Net at 200 epochs on the six datasets whose first runs shared the GPU with another job, and the same runs repeated on an idle GPU (seed 0; ratio to the mean training time of ECN at 50 epochs).

| Dataset | v2528: first (s) | re-timed (s) | ratio to ECN-50, first | re-timed | v2028: first (s) | re-timed (s) | ratio to ECN-50, first | re-timed |
|---|---|---|---|---|---|---|---|---|
| retinamnist | 18 | 9 | 0.79 | 0.41 | 16 | 7 | 0.69 | 0.32 |
| dermamnist | 109 | 46 | 0.78 | 0.33 | 103 | 41 | 0.74 | 0.30 |
| bloodmnist | 164 | 69 | 0.63 | 0.27 | 159 | 67 | 0.61 | 0.26 |
| eurosat | 349 | 144 | 0.63 | 0.26 | 333 | 135 | 0.60 | 0.25 |
| gtsrb | 420 | 172 | 0.61 | 0.25 | 411 | 165 | 0.60 | 0.24 |
| pets | 62 | 26 | 0.71 | 0.29 | 59 | 23 | 0.67 | 0.26 |

### F.4. Beyond 32×32: Tiny-ImageNet at 64×64 with a stem control (R4a)

Everything above is at 28×28 or 32×32. An exploratory pilot with one seed (3 December; protocol and five predictions, P1 to P5, written before the data) trained PLS-Net and two dense networks on Tiny-ImageNet at its native 64×64 (the same 100,000 training images and 10,000 official validation images used as test images as in the 32×32 benchmark; recipe R0, 50 epochs). It had two arms: arm A, the networks unchanged (the shared block then works at 16×16), and arm B, PLS-Net with a 3×3 stem of stride 2 (the shared block works at 8×8, as at 32×32, and the number of parameters is the same). In the pilot, arm B was 4.7 times faster than arm A and 4.7 times faster than ResNet-tiny, but the dense networks had no stride-2 stem, so the comparison with them confounded the repetition with the stem. We therefore trained ResNet-tiny and ResNet-8 also with the same stride-2 stem (and the same number of parameters), and every arm now has three seeds (budget 133,272 parameters, 200 classes; Table A52). The five predictions of the pilot stand, and a sixth (P6: no dense network with the same stem is at least as accurate and at most as slow as PLS-Net arm B) was recorded on 9 December.

Table A52. Tiny-ImageNet at 64×64 (200 classes, recipe R0, 50 epochs, three seeds; budget 133,272 parameters): test accuracy, training time and peak memory per arm.

| Arm | Parameters (training form) | Test accuracy (%, mean ± SD) | Training time (s) | Peak memory (MiB) |
|---|---|---|---|---|
| PLS-Net v2028, arm A (stem stride 1) | 129,736 | 51.04 ± 0.50 | 921 | 3076 |
| PLS-Net v2002, arm A | 121,048 | 46.17 ± 0.17 | 309 | 2102 |
| PLS-Net v2028, arm B (stem stride 2) | 129,736 | 48.86 ± 0.74 | 179 | 1854 |
| PLS-Net v2002, arm B | 121,048 | 43.72 ± 0.62 | 85 | 1606 |
| ResNet-tiny (stem stride 1) | 124,289 | 44.05 ± 0.19 | 842 | 2427 |
| ResNet-8 (stem stride 1) | 87,640 | 40.83 ± 0.42 | 392 | 2034 |
| ResNet-tiny, stem stride 2 | 124,289 | 44.93 ± 0.50 | 200 | 1760 |
| ResNet-8, stem stride 2 | 87,640 | 41.01 ± 0.41 | 97 | 1667 |

Table A53. Paired differences at 64×64 (points; per seed in parentheses; ratio of mean training times). With three seeds no significance test is made.

| Pair | Difference (per seed) | Time ratio |
|---|---|---|
| v2028-A − ResNet-tiny | +6.99 (+7.11, +7.59, +6.27) | 1.09 |
| v2002-A − ResNet-8 | +5.34 (+4.97, +5.84, +5.21) | 0.79 |
| v2028-B − ResNet-tiny | +4.81 (+4.31, +5.74, +4.39) | 0.21 |
| v2028-B − ResNet-tiny with stride-2 stem | +3.93 (+2.91, +4.60, +4.28) | 0.89 |
| v2002-B − ResNet-8 with stride-2 stem | +2.72 (+2.46, +3.34, +2.35) | 0.88 |
| v2028-B − v2028-A | −2.18 (−2.80, −1.85, −1.88) | 0.19 |
| v2002-B − v2002-A | −2.44 (−3.17, −1.97, −2.19) | 0.28 |
| ResNet-tiny with stride-2 stem − ResNet-tiny | +0.88 (+1.40, +1.14, +0.11) | 0.24 |
| ResNet-8 with stride-2 stem − ResNet-8 | +0.18 (−0.66, +0.53, +0.67) | 0.25 |

With the same stem, the speed advantage of PLS-Net almost disappears: ResNet-tiny with a stride-2 stem takes 200 s against 842 s for the original, and PLS-Net v2028 arm B takes 179 s, 0.89 times the time of the matched dense network (v2002 arm B against ResNet-8 with the stride-2 stem: 0.88). The speed gap of 4.7 times in the pilot came almost entirely from the stem, so the claim of a speed advantage of arm B over the original dense networks must not be made. What remains at the equal stem is accuracy: v2028 arm B is 3.93 points more accurate than ResNet-tiny with the stride-2 stem (+2.91, +4.60 and +4.28 on the three seeds) and v2002 arm B is 2.72 points more accurate than ResNet-8 with the stride-2 stem, at about 0.9 times the time; with the full-resolution stem, v2028 arm A is 6.99 points more accurate than ResNet-tiny at 1.09 times its time (median 0.99) and v2002 arm A is 5.34 points more accurate than ResNet-8 at 0.79 times its time (Table A53). With three seeds we make no test of significance. Arm B loses 2.18 points against arm A for v2028 (presumably because the stride-2 stem discards spatial detail early; we did not test this) and gains a factor of five in time. Of the six predictions, four were met (P1, P2, P3 and P6) and two were not (P4, v2028 arm B reaching 49.05 % or more, observed 48.86 %; P5, arm B losing less than 1 point against arm A, observed −2.18); the operational wording of P6 was fixed after 16 of the 18 runs had been seen. One run (v2028 arm A, seed 2) took 1,096 s against 835 and 832 s for the other two, probably because of background load on Windows after a log-on; the mean and the median are both reported and no conclusion depends on the difference.

### F.5. How much do the data split and the seed contribute to the uncertainty? (R5)

All earlier intervals vary only the training seed. We trained five models (v2028, v2002, ResNet-tiny, RepNet and ECN) on five different train/validation splits of CIFAR-10 with three seeds each (75 runs; recipe R0, 50 epochs; the test set is fixed) and estimated the components of variance (Table A54). The split contributed little: its standard deviation was zero for three models (not detected, which is not the same as zero; there are only four degrees of freedom between five splits) and 0.09 and 0.08 points for the other two, against 0.15 to 0.32 for the seed, so the total standard deviation was 1.00 to 1.13 times the standard deviation of the seed. The intervals for the difference between v2028 and each rival (Table A55) are narrower when computed over splits and seeds (15 runs per model) than over seeds alone (3 runs), by 0.23 to 0.39 times; this follows from the larger number of runs and must not be read as meaning that adding splits reduces the uncertainty. On CIFAR-10 v2028 is 1.23 points more accurate than ResNet-tiny (95 % CI +1.05 to +1.40 over splits and seeds; +0.38 to +1.63 over seeds only), 0.99 points more accurate than RepNet and 1.31 points more accurate than v2002, and 0.71 points less accurate than ECN (−0.86 to −0.55), with a training time of 0.84 times that of ResNet-tiny against 13.3 times for ECN. Three of the four predictions failed (V1, a split variance at least as large as the seed variance; V2, a total standard deviation of 1.3 to 2 times that of the seed; V3, an interval for v2028 minus ResNet-tiny that includes zero), and one was met (V4, the conclusions on training time unchanged; an assessment, since the script only reports ratios). Limits: one dataset (CIFAR-10, which is also a design and tuning dataset), recipe R0, a fixed test set, so the sampling error of the 10,000 test images (a binomial standard error of about 0.3 points for one accuracy near 90 %) is not included in these intervals.

Table A54. Components of variance of the CIFAR-10 test accuracy (five train/validation splits × three training seeds per model, recipe R0, 50 epochs; 75 runs): mean, standard deviation between seeds, between splits and total, and geometric-mean training time relative to ResNet-tiny. A split SD of 0.000 means that the component was not detected, not that it is zero.

| Model | Mean (%) | SD seed | SD split | SD total | SD total ÷ SD seed | Time vs ResNet-tiny |
|---|---|---|---|---|---|---|
| PLS-Net v2028 | 90.23 | 0.317 | 0.000 | 0.317 | 1.00 | 0.84 |
| PLS-Net v2002 | 88.92 | 0.229 | 0.092 | 0.247 | 1.08 | 0.34 |
| ResNet-tiny | 89.01 | 0.152 | 0.082 | 0.173 | 1.13 | 1.00 |
| RepNet | 89.24 | 0.203 | 0.000 | 0.203 | 1.00 | 0.88 |
| ECN | 90.94 | 0.219 | 0.000 | 0.219 | 1.00 | 13.32 |

Table A55. PLS-Net v2028 minus each rival on CIFAR-10: mean difference (points) with the 95 % interval over splits and seeds (15 runs) and with the interval over seeds only (split 0, 3 runs).

| v2028 minus | Difference | 95 % CI, splits and seeds | 95 % CI, seeds only |
|---|---|---|---|
| ResNet-tiny | +1.23 | 1.05 to 1.40 | 0.38 to 1.63 |
| RepNet | +0.99 | 0.82 to 1.15 | 0.34 to 1.58 |
| ECN | −0.71 | −0.86 to −0.55 | −1.51 to −0.22 |
| PLS-Net v2002 | +1.31 | 1.07 to 1.56 | 0.47 to 1.74 |

### F.6. Training PLS-Net longer than ECN (PE200)

After the equal-tuning stage the accuracy of PLS-Net was tied with that of ECN, whereas it trains much faster. We asked whether PLS-Net, trained for four times as many epochs, would be more accurate than ECN trained for 50, at a fraction of ECN's training time. This experiment was added on 11 December, after the locked queue had started and after we had seen that the accuracy edge over ECN was not significant, in response to the aim of finding a variant that wins on accuracy as well; protocol and predictions (H1 to H4) were written before its data. It compares PLS-Net v2028 and a version of v2028 with narrower stages and 107,262 parameters (v2528, built to have no more parameters than ECN on any dataset; widths 16/40/76, three iterations of one inverted residual block at 8×8), and ResNet-tiny and RepNet as controls, all trained for 200 epochs with recipe R0 on the twenty datasets with three seeds (240 runs), against ECN at 50 epochs with R0. ECN was not trained for 200 epochs (about 66 GPU hours with three seeds); at equal epochs ECN was more accurate than PLS-Net on CIFAR-10 in earlier experiments (Sections B.1 and D.10), so this comparison is not at equal epochs and gives no information on the accuracy of ECN with a longer schedule.

Table A56. PLS-Net trained for 200 epochs against ECN trained for 50 epochs (recipe R0, twenty datasets, three seeds; ECN mean accuracy 80.54 %). Differences in points; Holm p over the two comparisons of PLS-Net with ECN; * uncorrected p (control networks, not part of the pre-specified family). Times of the six datasets whose first runs shared the GPU are those re-measured on an idle GPU (Table A51, seed 0 only).

| Model (200 epochs) | Mean accuracy (%) | Minus ECN-50 (95 % CI) | Ahead/behind | Holm p | D9 | C11 | Time ratio to ECN-50: geometric mean (max) | Faster than ECN-50 | Parameters ≤ ECN |
|---|---|---|---|---|---|---|---|---|---|
| PLS-Net v2528 (107,262 parameters) | 81.35 | +0.81 (−0.05 to 2.16) | 11/9 | 0.648 | +0.01 | +1.46 | 0.35 (0.74) | 20/20 | 20/20 |
| PLS-Net v2028 (114,098) | 81.51 | +0.96 (0.09 to 2.29) | 12/8 | 0.281 | +0.05 | +1.71 | 0.34 (0.73) | 20/20 | 1/20 |
| ResNet-tiny, 200 epochs | 80.96 | +0.41 (−0.66 to 1.87) | 6/14 | 0.674* | −0.53 | +1.19 | 0.28 (0.33) | 20/20 | 3/20 |
| RepNet, 200 epochs | 80.88 | +0.33 (−0.78 to 1.78) | 6/14 | 0.452* | −0.65 | +1.14 | 0.28 (0.32) | 20/20 | 1/20 |

Neither PLS-Net variant is significantly more accurate than ECN at 50 epochs (Table A56): v2528 is +0.81 points (95 % CI −0.05 to +2.16; ahead on 11 and behind on 9 datasets; Holm p = 0.65) and v2028 is +0.96 points (95 % CI +0.09 to +2.29; 12 ahead and 8 behind; Holm p = 0.28). The rule fixed in advance (a significant lead in the Wilcoxon test after Holm's correction over the two comparisons) is not met; the bootstrap interval of the mean difference of v2028 excludes zero, but its Wilcoxon p-value is 0.14 before correction. Both variants train faster than ECN at 50 epochs on all twenty datasets, with a geometric-mean time ratio of 0.35 and 0.34 (maximum 0.74 and 0.73) with the times of the first runs, and 0.28 and 0.27 (maximum 0.41 and 0.32) when the six datasets whose first runs shared the GPU with another job are replaced by the timing on an idle GPU (Table A51; seed 0 only; the idle-GPU runs took 0.39 to 0.52 times as long as the first ones). The per-step ratio of Table A50 predicts a time ratio of 0.25 for large datasets (four times the epochs times 8.57/140.3 for v2028 and 8.88/140.3 for v2528), and the measured ratios on EuroSAT, GTSRB and BloodMNIST were 0.24 to 0.27; the two measurements agree. v2528 has no more parameters than ECN on all twenty datasets, v2028 on one. The gain is concentrated on a few small datasets and rests largely on one of them: on Oxford-IIIT Pets, where ECN at 50 epochs reaches 35.2 %, v2528 and v2028 are 11.3 and 11.1 points higher, and on STL-10 (+3.1 and +3.4), RetinaMNIST (+1.9 and +2.3) and Imagenette (+1.6 and +1.8) they are also ahead; without Pets the mean differences are +0.26 and +0.43 points. On the design set the two variants tie ECN (+0.01 and +0.05 points) and on the confirmation set they are ahead (+1.46 and +1.71 points; not significant). On some of the larger datasets PLS-Net is slightly below ECN: v2528 on PathMNIST (−0.91), Tiny-ImageNet at 32×32 (−0.72), OrganSMNIST (−0.58) and OCTMNIST (−0.43), and v2028 on OCTMNIST (−1.13) and OrganSMNIST (−0.30), although v2028 is ahead on PathMNIST (+1.12). The control networks show that most of the gain over ECN at 50 epochs comes from the longer schedule and is not specific to the design: ResNet-tiny and RepNet trained for 200 epochs are +0.41 and +0.33 points above ECN-50 on the mean (ahead on 6 and behind on 14 datasets), although on the design set they are behind ECN on all nine datasets (−0.53 and −0.65 points, p = 0.004), where PLS-Net ties. Post hoc and uncorrected, with the same 200 epochs and training times within 0.94 to 0.99 of one another on the 14 datasets measured on an idle GPU, v2528 is more accurate than ResNet-tiny by 0.40 points (ahead on 15 and behind on 5 datasets) and than RepNet by 0.47 points, and v2028 by 0.55 and 0.63 points (Holm over the four contrasts, 0.02 to 0.03); this contrast was not in the protocol. Of the four predictions, three were met (H2, v2528 faster than ECN-50 on 20 of 20 datasets; H3, ResNet-tiny at 200 epochs above ECN-50 on the mean; H4, v2528 and v2028 within 0.3 points of one another) and one was not (H1, v2528 significantly more accurate than ECN-50; probability given 55 %).

### F.7. Inference on a CPU and int8 quantisation (R4b)

All earlier latencies were measured with PyTorch on a GPU or a CPU. To test whether the findings hold in a different inference engine and with quantised weights, we exported the eleven networks of the common budget (the seven baselines, ECN and PLS-Net v2002, v2006 and v2028) to ONNX and timed single-image inference (batch 1, 3×32×32 input) with ONNX Runtime 1.32.0 on the laptop CPU (AMD Ryzen 7 260, 8 cores and 16 threads, mains power, "Balanced" power plan), in fp32 and after static int8 quantisation (QDQ format, per-channel weights, 500 calibration images from the training split), with one and with four threads (median of 300 runs after 50 warm-up runs, no other process running; Table A57). To measure what quantisation costs in accuracy we trained one network per model on CIFAR-10 (recipe R0, 50 epochs, seed 0), exported it and evaluated fp32 and int8 on the 10,000 test images (Table A58). The protocol, the reading rules and three predictions (P1 to P3) were written to the log on 12 December before the data; the code of the benchmark was written on 9 December before any run and was changed twice afterwards: the ONNX files had to be written to a folder with an ASCII path (the shape-inference function of the onnx package fails without an error when the path contains Japanese characters) and ECN needed a wrapper with static shapes, whose output equals that of the original network to 2×10⁻⁸. The first execution of the latency step failed at the export of ECN after the other ten networks had been timed, and we read their interim latencies before repairing the export, so the predictions P1 and P3 are not blind; the accuracy of ECN was measured after that of the other ten for the same reason (the first accuracy run failed for ECN because the wrapper was missing from that script). The official latencies are those of the first clean execution after the repair; a second execution gave the same one-thread values within 3 % except for one cell, and the four-thread values were less stable (below).

Table A57. CPU inference latency at batch size 1 (ONNX Runtime 1.32.0, AMD Ryzen 7 260 w/ Radeon 780M Graphics, 32×32 input, median of 300 runs; fp32 and static int8 quantisation; 1 and 4 threads). Ratios are to ResNet-tiny; below 0.9 is faster, 0.9 to 1.1 is equal and above 1.1 is slower (the reading fixed in advance).

| Model | fp32, 1 thread (ms) | int8, 1 thread (ms) | fp32 ratio to ResNet-tiny | int8 ratio to ResNet-tiny | fp32, 4 threads (ms) | int8, 4 threads (ms) | int8 4-thread ratio | int8 file (kB) |
|---|---|---|---|---|---|---|---|---|
| ResNet-tiny | 0.418 | 0.447 | 1.00 | 1.00 | 0.173 | 0.265 | 1.00 | 129 |
| RepNet | 0.345 | 0.331 | 0.82 | 0.74 | 0.115 | 0.201 | 0.76 | 125 |
| ResNet-8 | 0.210 | 0.340 | 0.50 | 0.76 | 0.107 | 0.192 | 0.73 | 104 |
| MobileNetV3-small | 0.164 | 0.396 | 0.39 | 0.89 | 0.228 | 0.363 | 1.37 | 269 |
| MobileNetV2 | 0.322 | 0.348 | 0.77 | 0.78 | 0.220 | 0.317 | 1.20 | 256 |
| ShuffleNetV2 | 0.304 | 0.472 | 0.73 | 1.06 | 0.292 | 0.427 | 1.61 | 331 |
| GhostNet | 0.445 | 0.638 | 1.07 | 1.43 | 0.530 | 0.633 | 2.39 | 472 |
| PLS-Net v2002 | 0.267 | 0.498 | 0.64 | 1.11 | 0.105 | 0.317 | 1.20 | 129 |
| PLS-Net v2006 | 0.541 | 0.783 | 1.29 | 1.75 | 0.179 | 0.425 | 1.61 | 135 |
| PLS-Net v2028 | 0.385 | 0.558 | 0.92 | 1.25 | 0.146 | 0.383 | 1.45 | 146 |
| ECN | 2.327 | 2.962 | 5.57 | 6.62 | 1.666 | 2.879 | 10.87 | 381 |

On the CPU, ECN is the slowest network by a wide margin: 2.33 ms at one thread in fp32, 5.57 times ResNet-tiny (0.418 ms), 6.0 times PLS-Net v2028 and 8.7 times v2002, and 9.63 times ResNet-tiny at four threads; the penalty of ECN is therefore not specific to a GPU or to PyTorch, although at one thread it is smaller than in our earlier measurement (7.5 to 7.8 times). The prediction that ECN needs at least twice the time of ResNet-tiny (P3) was met. PLS-Net is not the fastest network on this CPU. In fp32 at one thread v2002 is faster than ResNet-tiny (ratio 0.64) and v2028 is equal to it (0.92), whereas v2006 is slower (1.29); ResNet-8 (0.50), MobileNetV3-small (0.39), MobileNetV2 (0.77), ShuffleNetV2 (0.73) and RepNet (0.82) are all faster than ResNet-tiny, and v2002 is faster than all of them except ResNet-8 and MobileNetV3-small. With int8 and one thread the three PLS-Net variants are slower than ResNet-tiny (ratios 1.11, 1.75 and 1.25), so the prediction that they would not be faster (P1) was met.

Static int8 quantisation did not make inference faster on this CPU with this runtime. At one thread the ratio of int8 to fp32 time was between 0.96 (RepNet, within noise) and 2.41 (MobileNetV3-small) and was above 1 for the other ten networks; at four threads it was between 1.2 and 3.0 for all eleven. We do not know whether another CPU with integer dot-product instructions, another runtime or another quantisation format would be faster, and we did not test any. The cost in accuracy was small (Table A58): between −0.14 and +0.44 points from fp32 to int8, below the limit of 1.0 point fixed in advance for all eleven networks (P2 met; ECN +0.42, PLS-Net v2028 0.00, v2002 −0.01 and v2006 −0.11), and for nine of the eleven within 0.3 points, which is about one binomial standard error of an accuracy near 90 % on 10,000 images. The accuracy of the fp32 ONNX model agreed with the accuracy recorded at training to within 0.10 points for every network, so the export did not change the networks. Since the aim of quantisation is speed or memory and not accuracy, the result is that on this CPU the file size of the int8 model (104 to 472 kB; ECN 381 kB; v2028 146 kB) is the only advantage that we measured.

Table A58. Accuracy after export to ONNX and static int8 quantisation (CIFAR-10, one trained network per model, 50 epochs, seed 0, recipe R0; 10,000 test images, 500 calibration images from the training split).

| Model | Test accuracy recorded at training (%) | ONNX fp32 (%) | ONNX int8 (%) | Change from fp32 to int8 (points) |
|---|---|---|---|---|
| ResNet-tiny | 89.09 | 89.16 | 88.94 | −0.22 |
| RepNet | 88.94 | 88.90 | 88.97 | +0.07 |
| ResNet-8 | 88.01 | 87.99 | 88.13 | +0.14 |
| MobileNetV3-small | 84.66 | 84.61 | 84.17 | −0.44 |
| MobileNetV2 | 89.04 | 88.97 | 88.78 | −0.19 |
| ShuffleNetV2 | 87.77 | 87.80 | 87.62 | −0.18 |
| GhostNet | 86.20 | 86.10 | 85.80 | −0.30 |
| PLS-Net v2002 | 89.49 | 89.45 | 89.46 | +0.01 |
| PLS-Net v2006 | 89.95 | 89.95 | 90.06 | +0.11 |
| PLS-Net v2028 | 90.31 | 90.34 | 90.34 | +0.00 |
| ECN | 90.69 | 90.66 | 90.24 | −0.42 |

The repeated timing differed from the official one at one thread by a median of 0.8 % and by at most 3 % in 21 of the 22 cells, and by 58 % in the int8 cell of MobileNetV2 (0.348 against 0.552 ms), which changes its class in the reading rule from faster to slower than ResNet-tiny; that cell should not be quoted as one value. At four threads the median difference was 1.4 % but three cells differed by 17 to 53 % (for example PLS-Net v2028 in fp32), so the four-thread values are indicative only and we draw no conclusion from them except for ECN, whose cells changed by less than 6 %. All three predictions of this stage were met (P1 and P3 not blind, as stated above). Limits: one laptop CPU and one runtime, one trained network per model for the accuracy of quantisation, a single calibration set of 500 images, 32×32 inputs, and no edge device (a Raspberry Pi or a phone was not available).

### F.8. Scoring of the predictions of the revision stage

The major-revision stage was also preceded by entries in the project log that fixed the protocol, the decision rules and the predictions. Table A59 counts how many were met; the earlier programmes are scored in Table A44 and are not repeated.

Table A59. Predictions recorded before the data in the major-revision stage (count of predictions met; the full wording and the scoring of each are in the project log).

| Stage | Content | Predictions met |
|---|---|---|
| R1 | implementation test, rule K1 and prediction D1 (Section F.3) | 1 of 1 |
| R2 | confirmation on the eleven datasets outside the design, E1 to E3 (Section F.1) | 2 of 3 |
| R3 | equal tuning of all models, T1 to T4 (Section F.2) | 4 of 4 |
| R4a | Tiny-ImageNet at 64×64 with a stem control, P1 to P6 (Section F.4) | 4 of 6 |
| R5 | components of variance, V1 to V4 (Section F.5) | 1 of 4 |
| PE200 | PLS-Net trained for 200 epochs, H1 to H4 (Section F.6) | 3 of 4 |
| Idle bench | step time and memory on an idle GPU (A1 to A6), re-timing of 12 runs (B1, three predictions) (Section F.3) | 8 of 9 |
| R4b | CPU latency and int8 accuracy, P1 to P3 (Section F.7) | 3 of 3 |
| Total |  | 26 of 34 |
