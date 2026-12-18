# Lab 3: semi-supervised learning on CIFAR100

Run these commands from the repository root. The assignment text is in
`Lab3/Instructions.txt`. The entry point is `Lab3/semi_supervised.py`. It keeps
the exercise text and calls the modules in `Lab3/src/`. The supplied files
`dataset.py`, `losses.py` and `metrics.py` are used as given, apart from the
repository's Ruff formatting. The only change to supplied logic is one line in `MNSampler.__init__` (marked with a comment):
it converts the labels to a NumPy array, because `Cifar100Full` passes a
Python list and `list == int` is a single Boolean. The dataset class and the
pseudo-label sampler were added to `dataset.py`. The model, the saved
train/validation split, `seed_everything` and `environment_info` are imported
from `Lab1/src/model.py`. The report is `Lab3/Lab3-Report.pdf`.

## Environment

Same as Labs 1 and 2: Python 3.13 and `Lab1/requirements.txt`. A CUDA GPU is
required, because the images are kept and augmented on the GPU.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
.venv/bin/python -m pip install -r Lab1/requirements.txt
git lfs pull   # Lab 1 baseline checkpoint and split
```

## Run

```bash
# Everything (Exercises 0, 1, 2, 3 and the bonus), about 2 hours on an RTX 4000 Ada.
.venv/bin/python Lab3/semi_supervised.py --download

# One exercise at a time. Later exercises load the checkpoints of earlier
# ones from <output-dir>/checkpoints, so keep the same --output-dir.
.venv/bin/python Lab3/semi_supervised.py --exercise 0
.venv/bin/python Lab3/semi_supervised.py --exercise 1
.venv/bin/python Lab3/semi_supervised.py --exercise 2
.venv/bin/python Lab3/semi_supervised.py --exercise 3
.venv/bin/python Lab3/semi_supervised.py --exercise bonus

# MixMatch learning-rate sweep at 25% (needs the Exercise 0 checkpoints).
.venv/bin/python Lab3/mixmatch_sweep.py

# 100% classifier retrained with the Lab 1 recipe, and the Exercise 2
# embedding trained from scratch (lr chosen by the pilots below).
.venv/bin/python Lab3/semi_supervised.py --exercise 0-full
.venv/bin/python Lab3/semi_supervised.py --exercise 2-scratch --scratch-lr 0.2

# From-scratch learning-rate pilots: 25%, 30 epochs, validation only.
for lr in 0.01 0.05 0.1 0.2 0.4 0.8; do
  .venv/bin/python Lab3/semi_supervised.py --exercise 2-scratch --scratch-ratios 0.25 \
    --scratch-epochs 30 --scratch-lr $lr --output-dir Lab3/artifacts/scratch_pilot/lr$lr \
    --subset-dir Lab3/artifacts/subsets
done
```

The `0-full` and `2-scratch` options were added after the main run. The source
hashes in `config_0_1_2_3_bonus.json` and `mixmatch_sweep/config_mixmatch_sweep.json`
therefore match `semi_supervised.py` as of commit `b021c32`. Every other file
is unchanged. `config_0-full.json` and `config_2-scratch.json` record the
current version.

Checkpoints are written to `artifacts/checkpoints/`. They total 280 MB and are
not committed, because the repository's Git LFS quota is used by Lab 1. Every
other output is committed. Each run starts from Lab 1's `seed_everything(42)`
with deterministic algorithms.

## Protocol

- **Subsets:** the 40,000 Lab 1 training images are split per class with a
  seeded permutation (seed 42). The first 25% or 50% of each class are
  labelled, and the rest are unlabelled. The 25% set is contained in the 50%
  set. Lab 1's split is not exactly class-balanced, so there are 94–105 or
  188–210 labels per class. The index lists are in `artifacts/subsets/`.
  Validation (10,000, Lab 1 split) and test (10,000, official) are the same
  for every configuration.
- **Selection:** validation selects every epoch and every k of the k-NN
  classifier. Test is evaluated once per selected model and never used to
  choose. Fine-tuning runs include their starting model as epoch 0. The
  instructions' sample code evaluates on the test set; I used validation for
  that instead.
- **Controls:** each semi-supervised method has a labelled-only control with
  the same initialisation, learning rate and number of steps. For MixMatch,
  the control mixes labelled images with each other; for Exercise 3, it
  continues contrastive training on the labelled images.
- **Exercise 0:** ConvNet from scratch, with the Lab 1 recipe (200 epochs, batch
  128, SGD lr 0.1, momentum 0.9, weight decay 5e-4, cosine), at 25%, 50% and
  100%. The Lab 1 baseline is evaluated as a reference. The script checks that it
  reproduces 73.61% / 73.23%. It is also the starting point of the 100%
  embedding.
- **Exercise 1:** from the baseline. 100 epochs of `len(unlabelled)//128`
  steps, K = 5 augmented views averaged in eval mode without gradient,
  λ ~ U(0.7, 0.95) per sample towards the labelled image, no sharpening,
  lr 0.01, and the loss only on the mixed batch.
- **Exercise 2:** baseline convolutional layers without the classifier, plus
  `Linear(512, 512)` and L2 normalisation. Supplied `MNSampler` (32 classes x 8
  images), supplied contrastive loss (margins 0.8 / 0.5), 100 epochs, lr 0.01.
  Selection uses validation Recall@1. The k-NN vote uses the labelled
  embeddings, with k in {1, 3, 5, 7, 10, 15, 20, 30, 50}. The from-scratch
  variant uses random initialisation, 200 epochs (as many images as the
  classifier) and lr 0.2, chosen among {0.01, 0.05, 0.1, 0.2, 0.4, 0.8} on
  validation Recall@1 by the 30-epoch pilots at 25%.
- **Exercise 3 / bonus:** from the Exercise 2 model. 30 epochs of 156 steps,
  lr 0.005, with 32 classes x (4 labelled + 4 pseudo-labelled) per batch. Pseudo-labels
  are recomputed every epoch from the nearest labelled embedding when the
  similarity is above 0.8 (Exercise 3), or from spherical k-means with K = 100
  and each cluster's majority labelled class (bonus). The pseudo-label
  accuracy uses the hidden labels for analysis only.

## Results

All tables are built from the JSON/CSV files in `artifacts/`. Each result
comes from a single seed. GPU: NVIDIA RTX 4000 Ada Generation; PyTorch
2.14.1+cu130.

### Exercise 0: baselines (`exercise0_results.json`)

| Labels | Labelled images | Val. acc. | Test acc. |
|---|---:|---:|---:|
| 25% | 10,002 | 56.57% | 56.73% |
| 50% | 19,998 | 66.35% | 66.06% |
| 100% (retrained, `exercise0_full_results.json`) | 40,000 | 73.30% | 72.67% |
| 100% (Lab 1 model, reference) | 40,000 | 73.61% | 73.23% |

Halving the labels costs 6.61 test points, and keeping a quarter costs 15.94 points.
The two 100% models (same recipe) differ by 0.56 test points, which gives an
idea of the run-to-run variation.

### Exercise 1: MixMatch (`exercise1_results.json`, `mixmatch_sweep/`)

Validation accuracy during fine-tuning (baseline: 56.57% at 25%, 66.35% at 50%):

| Labels | Method | lr | Epoch 1 | Highest | Last | Selected |
|---|---|---:|---:|---:|---:|---|
| 25% | MixMatch | 0.01 | 50.70% | 56.03% | 55.59% | baseline |
| 25% | MixUp control | 0.01 | 50.72% | 56.54% | 56.49% | baseline |
| 25% | MixMatch | 0.003 | 48.73% | 55.42% | 55.29% | baseline |
| 25% | MixUp control | 0.003 | 48.96% | 55.80% | 55.59% | baseline |
| 25% | MixMatch | 0.001 | 47.34% | 54.67% | 54.37% | baseline |
| 25% | MixUp control | 0.001 | 47.18% | 55.02% | 54.73% | baseline |
| 50% | MixMatch | 0.01 | 52.71% | 64.96% | 64.74% | baseline |
| 50% | MixUp control | 0.01 | 50.04% | 64.90% | 64.90% | baseline |

MixMatch never beat the baseline on validation, so the selected model is the
baseline (test 56.73% and 66.06%). The labelled-only control ended as high as
MixMatch or higher. The sweep's `config_mixmatch_sweep.json` shows the
default `mixmatch_lr`. The learning rate actually used is the `lr` column of
`mixmatch_sweep_results.csv`.

### Exercise 2: contrastive embedding and k-NN (`exercise2_results.json`, `exercise2_scratch_results.json`)

| Labels | Init. | Val. R@1 | Test R@1 | k | Val. k-NN | Test k-NN | Classifier test |
|---|---|---:|---:|---:|---:|---:|---:|
| 25% | baseline layers | 48.61% | 49.29% | 10 | 56.50% | 56.40% | 56.73% |
| 50% | baseline layers | 58.81% | 58.98% | 3 | 65.21% | 65.23% | 66.06% |
| 100% | Lab 1 layers | 66.77% | 66.97% | 15 | 72.68% | 72.73% | 72.67% |
| 25% | scratch | 41.61% | 40.99% | 20 | 47.96% | 48.29% | 56.73% |
| 50% | scratch | 49.37% | 50.59% | 20 | 55.90% | 57.39% | 66.06% |
| 100% | scratch | 56.82% | 57.24% | 30 | 63.71% | 64.52% | 72.67% |

From scratch, with the same number of training images as the classifier, the
distance-based model is 8.2–8.7 test points below the classifier at every
ratio. Pilot validation R@1 at 25% (30 epochs): lr 0.01 18.55%, 0.05 22.87%,
0.1 24.78%, **0.2 27.52%**, 0.4 26.80%, 0.8 23.06%.

### Exercise 3 and bonus: pseudo-labels (`exercise3_results.json`, `bonus_results.json`)

| Labels | Method | Val. k-NN | Test k-NN | Kept (last epoch) | Pseudo-label acc. |
|---|---|---:|---:|---:|---:|
| 25% | Exercise 2 model | 56.50% | 56.40% | – | – |
| 25% | nearest, sim > 0.8 | 56.86% | 57.23% | 29,788 | 56.72% |
| 25% | labelled-only control | 56.33% | 56.56% | – | – |
| 25% | k-means, K = 100 | 56.50% | 56.40% | 29,793 | 48.24% |
| 50% | Exercise 2 model | 65.21% | 65.23% | – | – |
| 50% | nearest, sim > 0.8 | 65.21% | 65.23% | 19,954 | 64.56% |
| 50% | labelled-only control | 65.21% | 65.23% | – | – |
| 50% | k-means, K = 100 | 65.21% | 65.23% | 20,002 | 55.42% |

At 50%, and for k-means at both ratios, no epoch beat the starting model, so
it was kept. In the first epoch, the threshold kept 71% (25%) or 78% (50%) of the
unlabelled images, with 69% or 76% correct labels. After five epochs it
kept about 98–99%, and accuracy dropped to the plain k-NN level.

## Files

- `semi_supervised.py`: exercise text, CLI, the `Runner` (datasets,
  checkpoints, result files) and one function per exercise.
- `mixmatch_sweep.py`: the MixMatch learning-rate sweep at 25%.
- `dataset.py`: supplied `MNSampler` (one-line fix) and `Cifar100Full`; added
  `SemiSupervisedCifar100` (subsets, GPU augmentation) and
  `PseudoLabelSampler`.
- `losses.py`, `metrics.py`: supplied, logic unchanged (Ruff formatting only).
- `src/common.py`: Lab 1 imports, `EmbeddingNet`, CSV output.
- `src/classification.py`: Exercises 0–1 (training, evaluation, label
  guessing, MixMatch and its control).
- `src/metric_learning.py`: Exercises 2–3 and bonus (embedding, k-NN, nearest
  and k-means pseudo-labels, contrastive training).
- `artifacts/config_0_1_2_3_bonus.json`: arguments, environment and SHA256 of
  the Lab 1 checkpoint, the split and every source file.
- `artifacts/*_results.json|csv`: one file per exercise.
- `artifacts/histories/*.csv`: per-epoch training loss, validation metrics,
  active pairs and pseudo-label statistics of every run.
- `artifacts/config_0-full.json`, `artifacts/config_2-scratch.json`: the same
  record for the two later runs. `artifacts/scratch_pilot/`: the pilots.
- `artifacts/run.log`, `run_0-full.log`, `run_2-scratch.log`,
  `mixmatch_sweep.log`, `scratch_pilot.log`: console output.
