# AdvTopicsLabs

Advanced Topics coursework labs on CIFAR100 model compression.

- `Lab1/` (done): pruning. Its baseline model, data split and helpers are reused by Lab 2.
- `Lab2/` (in progress): quantization. The assignment text is in `Lab2/Instruction.txt`, and the starter file is `Lab2/quantization.py`.

## Repo conventions

- Never add "Co-Authored-By: Claude" or any other AI attribution to commits or PRs.
- `.pt` files are stored with Git LFS.
- Keep the Lab 1 approach: implement the work in the supplied Python file(s), keep the supplied skeleton and exercise text, record environment and config next to the results, and write measured numbers to JSON/CSV files under `Lab2/artifacts/`.
- Test accuracy must never guide a choice; validation selects and test reports.

## Lab 2 plan: quantization

### Step 0: Setup and reuse from Lab 1

1. Use the same environment as Lab 1 (`Lab1/requirements.txt`, Python 3.13, torch 2.14.1).
2. Reuse the following from `Lab1/src/model.py` rather than copying it:
   - `ConvNet`
   - `load_model`
   - `make_loaders`, with the saved split `Lab1/artifacts/baseline/train_val_split.pt`
   - `evaluate`
   - `seed_everything`
   - `environment_info`
3. Use the float32 baseline `Lab1/artifacts/baseline/best_model_params.pt` (test accuracy 73.23%, validation accuracy 73.61%). Check that it reproduces these numbers before doing anything else.
4. Add a small CLI to `quantization.py` (`--exercise 1|2|all`, `--device`, `--output-dir`, `--download`), following the pattern of `Lab1/pruning.py`.

### Exercise 1: Floating-point formats (float32, float16, bfloat16)

**Step 1.1: Write a reusable evaluation function, `measure(model, dtype, device)`.** It returns:

- **Accuracy:** top-1 on the validation and test sets. Cast the inputs to the same dtype as the model, e.g. `x.to(device, dtype)`.
- **Model size:** the sum of `t.numel() * t.element_size()` over the `state_dict` in MB. Also give the size of the saved `.pt` file as a cross-check.
- **Latency:**
  - Measure with `torch.utils.benchmark.Timer(stmt="model(x)", globals={...})`, call `.blocked_autorange(min_run_time=...)` and report the **median**. The Timer handles warmup and CUDA synchronization.
  - Run under `torch.inference_mode()` with `model.eval()`.
  - Measure at batch size 1 and also at a larger batch (e.g. 128).
  - On CPU, fix `torch.set_num_threads` and record the thread count.

**Step 1.2: Convert the model to each format.** For each dtype, **reload the original float32 weights first** (tip 2), then call `model.to(dtype=...)`. Never convert one converted model into the next format.

**Step 1.3: Optionally compile the model.** Measure each configuration with and without `torch.compile(model, mode="max-autotune", fullgraph=True)`, using the median latency because the first runs include compilation (tip 3). Record any configuration where compilation fails, rather than hiding it.

**Step 1.4: Run the grid and save the results.** The grid is {float32, float16, bfloat16} × {GPU, CPU} × {eager, compiled}. Save it to `Lab2/artifacts/exercise1_results.json` and `.csv`, together with the device names (GPU model, CPU model) and the torch version.

**Step 1.5: Answer the questions.**

- **Q1:** Give a table comparing accuracy, latency and size against float32. Expect size to halve for both 16-bit formats and accuracy to be almost unchanged. Expect the latency gain to depend on the hardware: GPU tensor cores speed up float16/bfloat16, while on CPU float16 is often *slower* unless the CPU has native support.
- **Q2:** Choose the CPU format **from the measured CPU numbers**. Check whether the CPU supports bfloat16 natively (AVX512-BF16 or AMX) and say so in the answer.
- **Q3:**
  - Use `torchvision.models.resnet152(weights=None)`, because torchvision has no "ResNet150". State this substitution in the report.
  - Measure latency and size only, with no training and no accuracy. Use 224×224 inputs and state the input size used.
  - For the 4 GB GPU question, consider parameter memory (about 60M params, so roughly 240 MB in float32 and 120 MB in 16-bit) **plus** activation memory at the chosen batch size. Measure peak memory with `torch.cuda.max_memory_allocated()`.
  - Recommend float16 or bfloat16, and note that bfloat16 needs an Ampere or newer GPU.

### Exercise 2: Manual linear quantization (int16 and int8)

**Step 2.1:** Pick one layer, e.g. a middle `Conv2d` of `ConvNet`, and extract its weight tensor `W` in float32. Optionally repeat the analysis for every layer as a table.

**Step 2.2:** Compute `w_min = W.min()` and `w_max = W.max()`.

**Step 2.3:** Use the asymmetric (affine) scheme from the course and check that its notation matches the slides. For a target type with range `[q_min, q_max]` (int8: -128..127, int16: -32768..32767):

- Scale: `S = (w_max - w_min) / (q_max - q_min)`
- Zero point: `z = round(q_min - w_min / S)`, clamped into `[q_min, q_max]`

**Step 2.4:** Quantize with `Q = clamp(round(W / S + z), q_min, q_max)`, stored as `torch.int8` or `torch.int16`.

**Step 2.5:** Dequantize with `W_hat = S * (Q.float() - z)`. Report the following and save them to `Lab2/artifacts/exercise2_results.json`:

- The sum and the mean squared error between `W` and `W_hat`.
- The maximum absolute error, and check that it is at most about `S/2`.

**Step 2.6: Comment on the results.**

- Int16 error should be about 256² times smaller than int8 error, because the step `S` is 256 times finer.
- Outliers that widen `[w_min, w_max]` increase the error for every weight.
- Optionally, put the dequantized weights back into the model and measure the accuracy drop for int8 and int16.

**Step 2.7: Answer the storage question.** Per quantized tensor you must store `Q` (one integer per weight) plus `S` and `z` (2 scalars per tensor, or per channel if per-channel quantization is used). Give the total for the whole model: the number of integers, plus 2 × the number of quantized tensors, plus any tensors left in float, such as biases and BatchNorm statistics if they are not quantized. Compare the resulting size in bytes with float32.

### Step 3: Report and deliver

1. Add `Lab2/README.md` with the run commands, the hardware used, and the results tables, built from the JSON files.
2. Write the report answers from the measured numbers only, and state every assumption (ResNet152 instead of ResNet150, input size, batch sizes, thread count).
3. Commit the code and the artifacts.

### Open points to check

- `Instruction.txt` ends after Exercise 2, but `quantization.py` imports `torch.export.Dim`, which suggests a later exercise on export or PyTorch quantization APIs. Check with the course material whether more exercises follow.
- Find out which GPU is used for the timings (the course machines) and keep using the same one for every measurement.
