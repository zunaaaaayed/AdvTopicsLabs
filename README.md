# Efficient Deep Learning on CIFAR-100

This project studies how to make a CIFAR-100 image classifier cheaper,
starting from one network and one saved data split. It asks three questions
about that model:

1. **How many of its weights does it need?** Pruning, in `Lab1/`.
2. **How many bits does each weight need?** Floating-point formats and
   integer quantization, in `Lab2/`.
3. **How many labels does it need?** Semi-supervised and distance-based
   learning, in `Lab3/`.

Each part builds on the previous ones. The baseline trained in part 1 is a
VGG-style ConvNet with 4,740,516 parameters and 73.23% test accuracy. It is the
reference model for part 2 and the 100% point for part 3. All parts use the
same 40,000 / 10,000 train/validation split. Every choice is made on the
validation set, and the official test set is used only to report results.

## Main results

| Part | Question | Result |
|---|---|---|
| [Pruning](Lab1/README.md) | Fewer weights | 60% of the parameters set to zero, at 72.97% test accuracy (baseline 73.23%) |
| [Quantization](Lab2/README.md) | Fewer bits | float16 + `torch.compile`: 3.47 times faster on GPU; int8 weights: 3.98 times smaller, −0.12 validation points |
| [Label efficiency](Lab3/README.md) | Fewer labels | 56.73% / 66.06% / 72.67% test accuracy with 25% / 50% / 100% of the labels; best semi-supervised gain +0.67 points at 25% |

## Project structure

```
Lab1/   Baseline training and pruning; the shared model, split and helpers are in Lab1/src
Lab2/   Floating-point formats, torch.compile, ResNet152 memory, int8/int16 quantization
Lab3/   Labelled subsets, MixMatch, contrastive learning with k-NN, pseudo-labels
```

Each part has its own README with run commands, protocol and results tables,
a report (`LabN-Report.pdf`) and an `artifacts/` folder. That folder holds the
measured results as JSON and CSV, the logs, and a configuration file. The
configuration records the arguments, the software environment and SHA256
hashes of the code and checkpoints. Later parts import the model, split and
helpers from `Lab1/src` instead of copying them.

### Part 1: pruning

[Guide and results](Lab1/README.md) · [Task](Lab1/Instructions.md)

This part trains the CIFAR-100 baseline and then prunes it at sparsities from
20% to 90%:
- per-layer and global magnitude pruning;
- fine-tuning after pruning;
- iterative pruning;
- structured pruning of whole input channels.

The selected model has 60% zero parameters and 72.97% test accuracy.
Checkpoints, logs, measurements and accuracy curves are included.

### Part 2: quantization

[Guide and results](Lab2/README.md) · [Task](Lab2/Instruction.txt)

This part measures the baseline in float32, float16 and bfloat16 on GPU and
CPU, with and without `torch.compile`, and sizes ResNet152 for a 4 GB GPU. It
then implements affine int8/int16 weight quantization by hand. On the GPU,
compiled float16 is 3.47 times faster than eager float32. On a CPU without
native 16-bit arithmetic, float32 remains the best choice. Int8 weights make
the model 3.98 times smaller and cost 0.12 points of validation accuracy.

### Part 3: label efficiency

[Guide and results](Lab3/README.md) · [Task](Lab3/Instructions.txt)

This part keeps 25% or 50% of the labels and compares the following methods.
Each is tested against a matched control that uses only the labelled data.
- Supervised baselines.
- MixMatch.
- A contrastive distance-based network with k-NN, both built on the
  classifier's layers and trained from scratch.
- Nearest-neighbour and k-means pseudo-labels.

The number of labels was the deciding factor. Test accuracy rises by 15.9
points from 25% to 100% of the labels, while the best semi-supervised method
gained 0.67 points. The Part 3 checkpoints are kept locally and are not
committed.

## Setup

Use Python 3.13. Checkpoint `.pt` files are stored with **Git LFS**:

```bash
git lfs install
git lfs pull
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
.venv/bin/python -m pip install -r Lab1/requirements.txt
```

See `Lab1/README.md` for the dataset download, training and evaluation, and
the other parts' READMEs for their run commands. All experiments ran on an
NVIDIA RTX 4000 Ada Generation GPU with PyTorch 2.14.1 and CUDA 13.0.
Downloaded data and virtual environments are not included in the repository.

## Python formatting

In your virtual environment, install Ruff and enable the formatting hook:

```bash
python -m pip install -r requirements-dev.txt
pre-commit install
```

The hook formats staged Python files. If it changes a file, stage the formatted
version and retry the commit. Run `ruff format .` to format the project manually
or `ruff format --check .` to check formatting.
