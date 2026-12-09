# Data

No dataset is committed to git. All twenty are public; this file says where each one comes from and how the code expects it.
The author's local folder holds the prepared arrays (`data/<name>_png.npz`, 2.0 GB for the twenty datasets and 1.2 GB for the 64×64 pilot array) and `LOCAL_DATA_SHA256.txt` (in git) lists their SHA-256, so you can check
that the arrays you prepare are the same. Identical hashes are not guaranteed if a source file changed after November 2026, or if a library resizes images differently.
Counts below are read from the data files used in the runs (Table 1 of the full manuscript).

## The twenty datasets

| Dataset | Group | Classes | Input | Train | Val. | Test | Flip | Prepared by |
|---|---|---|---|---|---|---|---|---|
| CIFAR-10 | original | 10 | 3×32² | 45,000 | 5,000 | 10,000 | yes | `prepare_data.py` |
| CIFAR-100 | original | 100 | 3×32² | 45,000 | 5,000 | 10,000 | yes | `prepare_data.py` |
| Fashion-MNIST | original | 10 | 1×28² | 54,000 | 6,000 | 10,000 | yes | torchvision (IDX files) |
| MNIST | original | 10 | 1×28² | 54,000 | 6,000 | 10,000 | no | `download_datasets.py`, `prepare_datasets.py` |
| KMNIST | original | 10 | 1×28² | 54,000 | 6,000 | 10,000 | no | `download_datasets.py`, `prepare_datasets.py` |
| SVHN | original | 10 | 3×32² | 66,257 | 7,000 | 26,032 | no | `download_datasets.py`, `prepare_datasets.py` |
| EuroSAT | original | 10 | 3×32² | 19,440 | 2,160 | 5,400 | yes | `download_datasets.py`, `prepare_datasets.py` |
| GTSRB | original | 43 | 3×32² | 23,976 | 2,664 | 12,630 | no | `download_datasets.py`, `prepare_datasets.py` |
| BloodMNIST | original | 8 | 3×28² | 11,959 | 1,712 | 3,421 | yes | `download_datasets.py`, `prepare_datasets.py` |
| RetinaMNIST | MedMNIST | 5 | 3×28² | 1,080 | 120 | 400 | yes | `data/_novos/baixar_medmnist.sh`, `prepare_datasets.py` |
| DermaMNIST | MedMNIST | 7 | 3×28² | 7,007 | 1,003 | 2,005 | yes | same |
| OrganCMNIST | MedMNIST | 11 | 1×28² | 12,975 | 2,392 | 8,216 | no | same |
| OrganSMNIST | MedMNIST | 11 | 1×28² | 13,932 | 2,452 | 8,827 | no | same |
| OCTMNIST | MedMNIST | 4 | 1×28² | 97,477 | 10,832 | 1,000 | yes | same |
| PathMNIST | MedMNIST | 9 | 3×28² | 89,996 | 10,004 | 7,180 | yes | same |
| TissueMNIST | MedMNIST | 8 | 1×28² | 165,466 | 23,640 | 47,280 | yes | same |
| Oxford-IIIT Pets | natural | 37 | 3×32² | 3,312 | 368 | 3,669 | yes | `data/_novos/ondaB/baixar_onda_b.sh`, `prepare_datasets.py` |
| STL-10 | natural | 10 | 3×32² | 4,500 | 500 | 8,000 | yes | same |
| Imagenette (160 px) | natural | 10 | 3×32² | 8,522 | 947 | 3,925 | yes | same |
| Tiny-ImageNet | natural | 200 | 3×32² | 90,000 | 10,000 | 10,000 | yes | `prepare_tin32.py` |

"Group": *original* = the nine datasets used throughout the study; *MedMNIST* and *natural* = the eleven added afterwards and not used in any design selection.

## Sources used

| Source | Used for |
|---|---|
| `https://s3.amazonaws.com/fast-ai-imageclas/cifar10.tgz`, `.../cifar100.tgz` | CIFAR-10 and CIFAR-100 as lossless PNG. The original Toronto server refused connections on 2026-11-04, so this mirror was used; the md5 check of torchvision cannot be used for PNG, and class counts, shapes and per-channel pixel statistics were compared with the standard CIFAR values instead (project log, section 12.2). |
| torchvision (`MNIST`, `KMNIST`, `SVHN`, `EuroSAT`, `GTSRB`, `FashionMNIST`) | official files, md5 checked by torchvision |
| `https://zenodo.org/records/10519652/files/<name>.npz` | MedMNIST v3 at 28×28 (BloodMNIST and the seven further sets) |
| `https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz` | Imagenette, 160-pixel version |
| `https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz`, `.../annotations.tar.gz` | Oxford-IIIT Pets |
| `https://cs.stanford.edu/~acoates/stl10/stl10_binary.tar.gz` | STL-10 (the 5,000 labelled training images; unlabelled images are not used) |
| Tiny-ImageNet 200 (`tiny-imagenet-200.zip`) | Tiny-ImageNet; the official validation set serves as test set because the official test set has no labels |

## Splits and preparation (summary)

- Fixed permutation with seed 2026 for every split (`SPLIT_SEED` in `code/common.py`); the first `N_VAL[name]` indices are validation.
- CIFAR-10/100: 45,000 / 5,000 / 10,000. Tiny-ImageNet: 64×64 reduced to 32×32 by 2×2 averaging (Pillow BOX filter).
- MedMNIST: official training and validation images pooled and re-split into parts of the official sizes; official test set kept.
- Pets, STL-10, Imagenette: 10 % of the official training pool held out for validation; Pets and Imagenette centre-cropped to a square, all three resized to 32×32 with a Lanczos filter.
- EuroSAT: no official split, stratified 80/20 with seed 2026; 64×64 reduced by 2×2 averaging. GTSRB: cropped to the annotated sign region, then 32×32.
- Normalisation uses training images only. Augmentation: random crop (reflection padding 4) and, where flip is "yes", a horizontal flip.

## One extra dataset (exploratory pilot, not one of the twenty)

`tin64` is Tiny-ImageNet at its native 64×64 resolution: the same 100,000 training images, the same labels and order and the same test set as `tin32`, without the 2×2 reduction. It is prepared by `code/prepare_tin64.py` from the same `tiny-imagenet-200.zip` and is used only by stage `XS64A`. The SHA-256 of its contents (xtr, ytr, xte, yte) is `ce0cd1ef20a488b76a47db9d10865264e5eeffd27723082ea6dced07057029f3`.

## Expected layout

`code/common.py` reads `data/<name>_png.npz` with the keys `xtr`, `ytr`, `xte`, `yte` (uint8, NHWC) for every dataset except Fashion-MNIST, which it reads from
`data/FashionMNIST/raw/` (torchvision, IDX files). Where `<name>` is one of `cifar10 cifar100 tin32 mnist kmnist svhn eurosat gtsrb bloodmnist retinamnist dermamnist organcmnist organsmnist octmnist pathmnist tissuemnist imagenette pets stl10`.

## Steps

Run from the repository root; downloaded archives are read by the preparation scripts only, never executed.
`download_datasets.py` and `prepare_datasets.py` import torchvision (install `requirements-train.txt`); `prepare_data.py` and `prepare_tin32.py` need only NumPy and Pillow.

```bash
python code/prepare_data.py                    # CIFAR-10 and CIFAR-100
python code/download_datasets.py               # MNIST, KMNIST, SVHN, EuroSAT, GTSRB, BloodMNIST -> data/_novos/
bash   data/_novos/baixar_medmnist.sh          # the seven further MedMNIST sets (run inside data/_novos/)
bash   data/_novos/ondaB/baixar_onda_b.sh      # Imagenette, Pets, STL-10 (run inside data/_novos/ondaB/)
python code/prepare_datasets.py                # every *_png.npz except CIFAR and Tiny-ImageNet
# Tiny-ImageNet: put tiny-imagenet-200.zip in data/, then
python code/prepare_tin32.py
# Fashion-MNIST: torchvision.datasets.FashionMNIST("data", download=True)
```

The manuscript's data availability statement records one integrity value: the SHA-256 of the contents of the Tiny-ImageNet 32×32 array (images in lexicographic file order) is
`a72615e60f6fb0e973f6183db017a503408c580d49593dcd31f99617697fe370`. It is a hash of the array contents, not of the `.npz` file.
