# Advanced Topics in IPCVAI — Lab Assignments

## Lab 1: Model Pruning

See [Lab 1 instructions](Lab1/Instructions.md) and the
[reproduction guide and results](Lab1/README.md).

The lab includes the CIFAR100 baseline, pruning Exercises 1-5, source code,
saved train/validation split, checkpoints, logs, measurements and curve images.
The selected model has 60% zero parameters and 72.97% test accuracy, compared
with the baseline's 73.23% test accuracy.

## Lab 2: Quantization

See the [Lab 2 instructions](Lab2/Instruction.txt) and the
[reproduction guide and results](Lab2/README.md). The lab reuses the Lab 1
baseline. It compares float32, float16 and bfloat16 on GPU and CPU, with and
without `torch.compile`, measures ResNet152 for the 4 GB GPU question, and
implements manual int8/int16 affine quantization. Int8 weights make the model
3.98 times smaller and cost 0.12 points of validation accuracy.

## Lab 3: Semi-Supervised Learning

See the [Lab 3 instructions](Lab3/Instructions.txt) and the
[reproduction guide and results](Lab3/README.md). The lab keeps 25% or 50%
of the labels of the Lab 1 split. It trains supervised baselines, MixMatch, a
contrastive distance-based network with k-NN, and nearest-neighbour and
k-means pseudo-labels, each with a labelled-only control. Test accuracy is
56.73%, 66.06% and 72.67% with 25%, 50% and 100% of the labels. A
distance-based network trained from scratch is about 8 points below the
classifier at every ratio. The best semi-supervised gain was +0.67 test
points at 25%, from nearest-labelled pseudo-labels. Lab 3 checkpoints are not
committed.

Checkpoint `.pt` files are stored with **Git LFS**. After cloning:

```bash
git lfs install
git lfs pull
```

Use Python 3.13 and follow `Lab1/README.md` for installation, dataset download,
evaluation and reproduction. Downloaded data and virtual environments are
excluded. The friend's `cifar100-pruning-lab` reference folder is not included.

## Python formatting

In your project virtual environment, install Ruff and enable the formatting hook:

```bash
python -m pip install -r requirements-dev.txt
pre-commit install
```

The hook formats staged Python files. If it changes a file, stage the formatted
version and retry the commit. Run `ruff format .` to format the project manually
or `ruff format --check .` to check formatting.
