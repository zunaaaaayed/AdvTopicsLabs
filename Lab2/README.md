# Lab 2: quantization of the CIFAR100 model

Run these commands from the repository root. The assignment text is in
`Lab2/Instruction.txt`. The supplied file `Lab2/quantization.py` is the entry
point. It keeps its three original imports and the exercise text, and calls the
modules in `Lab2/src/`. The model, the saved train/validation split, the data loaders, `evaluate`,
`seed_everything` and `environment_info` are imported from `Lab1/src/model.py`
rather than copied. The report is `Lab2/Lab2-Report.pdf`.

## Environment

This lab uses the same environment as Lab 1: Python 3.13 and `Lab1/requirements.txt`.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
.venv/bin/python -m pip install -r Lab1/requirements.txt
git lfs pull   # Lab 1 baseline checkpoint and split
```

## Run

```bash
# Everything: Exercise 1 (ConvNet grid + ResNet152) and Exercise 2.
.venv/bin/python Lab2/quantization.py --exercise all --device all --min-run-time 2 --download

# Single parts, each into a new empty directory:
.venv/bin/python Lab2/quantization.py --exercise 1 --device cuda --output-dir Lab2/artifacts/gpu_only
.venv/bin/python Lab2/quantization.py --exercise 1 --device cpu --skip-resnet --output-dir Lab2/artifacts/cpu_only
.venv/bin/python Lab2/quantization.py --exercise 2 --output-dir Lab2/artifacts/exercise2_only
```

Before any experiment, the script reloads
`Lab1/artifacts/baseline/best_model_params.pt` and stops unless it reproduces
73.61% validation and 73.23% test accuracy. Both values were reproduced
exactly. Output directories must be empty, so earlier measurements cannot be
overwritten by accident. Other options are `--batch-sizes`, `--cpu-threads`,
`--resnet-size`, `--resnet-batch-sizes`, `--memory-batch-sizes` and
`--layer` (Exercise 2, default `features.14`).

## Measurement protocol and assumptions

- **Format conversion:** each format starts from a fresh load of the float32
  weights, followed by `model.to(device, dtype)`. Inputs are cast to the model's dtype.
- **Size:** the sum of `numel() * element_size()` over the `state_dict`, in
  decimal MB. The `torch.save` file size is recorded as a cross-check.
- **Latency:** the median of `torch.utils.benchmark.Timer("model(x)").blocked_autorange(min_run_time=2)`
  under `torch.inference_mode()` and `model.eval()`, after 10 warm-up calls.
  The input is a fixed random tensor already on the device. Batch sizes are 1
  and 128 for ConvNet (32x32 inputs) and 1 and 32 for ResNet152 (224x224 inputs).
- **CPU threads:** fixed at **24** with `torch.set_num_threads`. The same
  number is passed to `Timer`, whose default is one thread.
- **Compilation:** `torch.compile(model, mode="max-autotune", fullgraph=True)`,
  with `torch._dynamo.reset()` before each configuration. The first-call time
  is stored as `compile_s_*`. A failed compilation would be recorded in
  `status`/`error`; none failed.
- **Accuracy vs. latency settings:** accuracy uses Lab 1's deterministic
  settings. Latency uses deterministic algorithms off and `cudnn.benchmark`
  on. PyTorch's default `cudnn.allow_tf32=True` is kept, so GPU float32
  convolutions may use TF32.
- **Question 3:** torchvision has no ResNet150, so I used
  `torchvision.models.resnet152(weights=None)` (60,192,808 parameters, random
  weights, no accuracy). GPU memory is `torch.cuda.max_memory_allocated()`.
  "Steady" is a forward pass after warm-up; "first call" includes cuDNN's
  algorithm-search workspace. The CUDA context is not included. For compiled
  models, the steady value excludes the CUDA-graph pool.
- **CPU repeats:** CPU timings vary noticeably between runs on this hybrid
  CPU. I therefore repeated the CPU ConvNet grid twice with the same command
  (`artifacts/cpu_repeats/run2`, `run3`) and base the CPU choice on the median
  of the three runs.

## Hardware

All measurements come from one machine. The GPU is an NVIDIA RTX 4000 Ada
Generation (compute capability 8.9, 20 GB), the same model as in Lab 1. The
CPU is an Intel Core Ultra 9 285 (24 cores, 8P + 16E). Software: PyTorch
2.14.1+cu130, CUDA 13.0, cuDNN 9.24 and Python 3.13.5.

The CPU has **no AVX-512, AVX512-BF16, AVX512-FP16 or AMX**, so it has no
native 16-bit floating-point arithmetic. It does have AVX-NE-CONVERT. oneDNN
uses its `avx2_vnni_2` kernels for bfloat16 and float16, which convert to and
from 16 bits but compute in float32. Linux does not list `avx_ne_convert` in
`/proc/cpuinfo` here. `config.json` records oneDNN's own ISA report instead.

## Results

All tables below are built from the JSON files in `artifacts/`.

### Exercise 1, Question 1: ConvNet (`exercise1_results.json` / `.csv`)

| Device | Mode | Format | Val. acc. | Test acc. | State dict (MB) | Batch 1 (ms) | Batch 128 (ms) |
|---|---|---|---:|---:|---:|---:|---:|
| GPU | eager | float32 | 73.61% | 73.23% | 18.98 | 0.230 | 3.38 |
| GPU | compiled | float32 | 73.61% | 73.23% | 18.98 | 0.249 | 2.27 |
| GPU | eager | float16 | 73.62% | 73.22% | 9.49 | 0.267 | 1.79 |
| GPU | compiled | float16 | 73.61% | 73.22% | 9.49 | 0.096 | 0.976 |
| GPU | eager | bfloat16 | 73.63% | 73.23% | 9.49 | 0.268 | 1.81 |
| GPU | compiled | bfloat16 | 73.60% | 73.24% | 9.49 | 0.097 | 0.997 |
| CPU | eager | float32 | 73.63% | 73.23% | 18.98 | 0.868 | 45.29 |
| CPU | compiled | float32 | 73.63% | 73.23% | 18.98 | 0.946 | 34.65 |
| CPU | eager | float16 | 73.62% | 73.23% | 9.49 | 1.42 | 48.28 |
| CPU | compiled | float16 | 73.62% | 73.23% | 9.49 | 0.975 | 38.32 |
| CPU | eager | bfloat16 | 73.62% | 73.23% | 9.49 | 1.76 | 41.25 |
| CPU | compiled | bfloat16 | 73.62% | 73.25% | 9.49 | 1.15 | 34.18 |

Both 16-bit formats halve the size and change accuracy by at most two images.
On the GPU, compiled float16 is 3.47 times faster than eager float32 at
batch 128.

### Exercise 1, Question 2: CPU, median of three runs

| Mode | Format | Batch 1 (ms) | Batch 128 (ms) |
|---|---|---:|---:|
| eager | float32 | 0.798 | 47.66 |
| eager | float16 | 1.42 | 47.52 |
| eager | bfloat16 | 1.69 | 41.25 |
| compiled | float32 | 1.05 | 34.65 |
| compiled | float16 | 1.08 | 38.32 |
| compiled | bfloat16 | 1.05 | 31.18 |

The CPU choice is **float32**: it is fastest for single images and is the
accuracy reference. For large batches, compiled bfloat16 is about 10% faster,
but the run ranges overlap. Float16 is never the fastest CPU option.

### Exercise 1, Question 3: ResNet152, 224x224 (`exercise1_resnet152.json` / `.csv`)

| Device | Mode | Format | State dict (MB) | Batch 1 (ms) | Batch 32 (ms) |
|---|---|---|---:|---:|---:|
| GPU | eager | float32 | 241.4 | 3.96 | 69.59 |
| GPU | compiled | float32 | 241.4 | 4.54 | 67.20 |
| GPU | eager | float16 | 120.7 | 4.27 | 32.05 |
| GPU | compiled | float16 | 120.7 | 1.70 | 20.26 |
| GPU | eager | bfloat16 | 120.7 | 4.23 | 34.91 |
| GPU | compiled | bfloat16 | 120.7 | 1.71 | 21.23 |
| CPU | eager | float32 | 241.4 | 39.03 | 1005.5 |
| CPU | compiled | float32 | 241.4 | 34.61 | 508.8 |
| CPU | eager | float16 | 120.7 | 44.68 | 855.4 |
| CPU | compiled | float16 | 120.7 | 31.90 | 567.7 |
| CPU | eager | bfloat16 | 120.7 | 39.86 | 803.3 |
| CPU | compiled | bfloat16 | 120.7 | 34.55 | 528.4 |

GPU peak allocated memory in eager mode, steady / first call (MB):

| Batch | float32 | float16 | bfloat16 |
|---:|---:|---:|---:|
| 1 | 292 / 292 | 164 / 164 | 164 / 164 |
| 8 | 368 / 2752 | 204 / 244 | 204 / 244 |
| 16 | 459 / 2806 | 253 / 330 | 253 / 330 |
| 32 | 632 / 632 | 349 / 349 | 349 / 349 |
| 64 | 987 / 3124 | 537 / 845 | 537 / 845 |
| 128 | 1692 / 3547 | 864 / 1532 | 864 / 1532 |
| 256 | 3105 / 4988 | 1570 / 2906 | 1570 / 2906 |

On a 4 GB GPU, use **float16 with `torch.compile`** at batch size 32. That
configuration was measured: 20.26 ms per batch, with a 457 MB peak that includes
compilation and CUDA-graph capture. Compiled memory was measured only at batch
sizes 1 and 32; the eager sweep suggests batch 64 also fits, but this was not
verified for the compiled model. Bfloat16 is equivalent but needs an Ampere or
newer GPU for tensor-core arithmetic.

### Exercise 2: affine quantization (`exercise2_results.json`, `exercise2_layers.csv`)

Layer `features.14` (256x128x3x3, 294,912 weights) uses per-tensor asymmetric
quantization: `S = (w_max - w_min)/(q_max - q_min)`,
`z = clamp(round(q_min - w_min/S))`, `Q = clamp(round(W/S + z))` and
`W_hat = S (Q - z)`.

| | int8 | int16 |
|---|---:|---:|
| S | 1.0642e-03 | 4.1408e-06 |
| z | -19 | -4637 |
| Sum of squared errors | 2.788e-02 | 4.207e-07 |
| MSE (S²/12 predicts) | 9.454e-08 (9.437e-08) | 1.426e-12 (1.429e-12) |
| Max abs. error / (S/2) | 5.3209e-04 / 5.3209e-04 | 2.0750e-06 / 2.0704e-06 |

The int8/int16 MSE ratio is 66,276, against the expected 257² = 66,049. The
int16 maximum error exceeds S/2 by 4.6e-9. This is less than one float32
spacing near the largest weight, so it is float32 rounding of `W_hat`. With
every Conv/Linear weight quantized and reloaded from Q, S and z, int8 reaches
73.49% validation and 73.30% test accuracy; int16 reaches 73.62% and 73.22%.

**Storage:** reloading the model needs 4,734,656 integers (Q), 18 scalars
(S and z for 9 tensors) and 9,700 float32 values (biases, BatchNorm γ/β and
running statistics). That is 4,744,374 values in total: 4,773,501 bytes for
int8 (3.98 times smaller than float32's 18,977,424 bytes) and 9,508,166 bytes
for int16 (2.00 times smaller).

## Files

- `quantization.py`: exercise text, command-line interface, baseline check and
  run configuration.
- `src/common.py`: paths, the Lab 1 helpers it re-exports, dtypes and CSV output.
- `src/benchmark.py`: `measure()`: accuracy, size and latency of a converted model.
- `src/hardware.py`: CPU flags, oneDNN ISA and GPU description.
- `src/float_formats.py`: Exercise 1, the ConvNet grid and ResNet152 with its
  GPU memory sweep.
- `src/linear_quant.py`: Exercise 2, the affine quantizer, error statistics,
  quantized checkpoint and storage accounting.
- `artifacts/config.json`: arguments, versions, hardware, CPU flags, oneDNN
  ISA, the baseline check and SHA256 hashes.
- `artifacts/exercise1_results.{json,csv}`, `artifacts/exercise1_resnet152.{json,csv}`,
  `artifacts/exercise2_results.json`, `artifacts/exercise2_layers.csv`: the measurements.
- `artifacts/cpu_repeats/run{2,3}/`: the repeated CPU grids.
- `artifacts/run.log`: console output of the main run.
- `Lab2-Report.pdf`: the report, in Times (Times New Roman
  when available, otherwise URW Nimbus Roman) with Inconsolata for code. Its
  LaTeX source is kept locally in `Lab2/report/`, as for Lab 1.

The saved measurements were produced by the single-file version of
`quantization.py` in commit `ae6b482`. The code was later split into `src/`
modules without changing behaviour. Rerunning Exercise 2 gives byte-identical
`exercise2_results.json` and `exercise2_layers.csv`. A short Exercise 1 run
gives identical accuracies and the same result fields. New runs record SHA256
hashes of all Lab 2 sources in `config.json`.

## Notation and scope

The quantizer follows the Course 3 lecture slides (Model compression:
Quantization): `r = S(q - z)` (slide 18), `S = (r_max - r_min)/(q_max - q_min)`
(slide 19) and `z = round(q_min - r_min/S)` in the same integer type as `q`
(slide 20), with `r = W` and `q = Q`. Clamping z and Q is an addition that
only guards the ends of the range. The starter file imports `torch.export.Dim`,
`Compose` and `ToTensor`; these imports are kept but unused, because neither
the instructions nor the slides contain an export exercise.
