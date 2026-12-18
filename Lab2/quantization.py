import torch
from torch.export import Dim
from torchvision.transforms import Compose, ToTensor


import argparse
import contextlib
import csv
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

LAB1 = Path(__file__).resolve().parent.parent / "Lab1"
sys.path.insert(0, str(LAB1 / "src"))
from model import ConvNet
from model import (
    environment_info,
    evaluate,
    file_sha256,
    load_model,
    make_loaders,
    seed_everything,
    write_json,
)

DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}
BASELINE_VALIDATION, BASELINE_TEST = 0.7361, 0.7323


"""
Exercise 1: Evaluation of floating-point data format

Switching between similar data format (here, floating-point) by simply rounding the weights is possible by calling the
 'to' method from a module, and by giving a value to the 'dtype' parameter. Let's first evaluate the model size, the
 accuracy, and the model latence when models are converted in this way.

Measuring latency on GPU is a bit tricky, especially because lots of PyTorch functionalities are lazily loaded (i.e.,
the cuda kernels aren't loaded at the strat of the script when doing 'import torch', but only when the first time the
computation is required). Practically, this means that PyTorch needs a "warmup step" to provide more accurate results.
Moreover, lots of GPU processing do their computation asynchronously, which means that overhead might appear when running
multiple time the same function.

One way to deal with these practical issues is to rely on 'torch.utils.benchmark', and especially the 'Timer' class.
https://docs.pytorch.org/tutorials/recipes/recipes/benchmark.html#benchmarking-with-torch-utils-benchmark-timer

[TIPS]
1) Implement an evaluation function that takes a model and compute the accuracy / latency / model size as you'll need it later.
2) Remember to reload the original weights before every data format convertion, it might lead to important quantization error otherwise.
3) You can use 'torch.compile(model, mode="max-autotune", fullgraph=True)' to further accelerate the model forward.
    This function optimize the computation graph of your model, using a JiT compiler (just-in-time). Note that it means the first few runs of the
    model will have an important overhead. It is better to compute the median of all runs instead of the average when computing the latency over many runs.

[QUESTIONS]
1) Compare the baseline model (float32) with float16 and bfloat16 data format in terms of accuracy, latency, and model size, on both GPU and CPU
2) Given your architecture, which format would you choose if your network had to run on CPU?
3) For a larger model such as ResNet150, what are the latency and model size for the different configurations ? You don't have to train the architecture, and neither have
    to report the accuracy. Which configuration would you choose on a GPU with only 4Gb of RAM?
"""


class CastInputs(torch.nn.Module):
    """Feed inputs in the model's dtype; return float32 logits for the loss only."""

    def __init__(self, model, dtype):
        super().__init__()
        self.model, self.dtype = model, dtype

    def forward(self, x):
        # Argmax is taken on the model's own logits; the upcast cannot change it.
        return self.model(x.to(self.dtype)).float()


@contextlib.contextmanager
def benchmark_mode():
    """Latency uses PyTorch's performance defaults; accuracy keeps Lab 1's deterministic mode."""
    saved = (
        torch.are_deterministic_algorithms_enabled(),
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
    )
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = False, True
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(saved[0])
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = saved[1:]


def compile_model(model):
    torch._dynamo.reset()  # every configuration compiles from scratch
    return torch.compile(model, mode="max-autotune", fullgraph=True)


def state_dict_bytes(model):
    return sum(t.numel() * t.element_size() for t in model.state_dict().values())


def saved_file_bytes(state):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "state.pt"
        torch.save(state, path)
        return path.stat().st_size


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def time_forward(model, x, device, min_run_time, warmup):
    """Median latency of model(x) with torch.utils.benchmark.Timer.

    Explicit warm-up runs first: for a compiled model the first call triggers
    compilation/autotuning, and its duration is returned as compile_s.
    """
    from torch.utils.benchmark import Timer

    out = {}
    with torch.inference_mode():
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            resident = torch.cuda.memory_allocated()
        sync(device)
        start = time.perf_counter()
        model(x)
        sync(device)
        out["first_call_s"] = time.perf_counter() - start
        for _ in range(warmup):
            model(x)
        sync(device)
        if str(device).startswith("cuda"):
            # Includes the first call: cuDNN algorithm search / autotuning workspaces.
            out["peak_memory_mb"] = torch.cuda.max_memory_allocated() / 1e6
            out["resident_before_mb"] = resident / 1e6
            # Steady state: one more call after warm-up, as a deployed model runs.
            torch.cuda.reset_peak_memory_stats()
            model(x)
            sync(device)
            out["steady_peak_memory_mb"] = torch.cuda.max_memory_allocated() / 1e6
        # Timer defaults to one thread; pass the fixed thread count explicitly.
        timer = Timer(
            stmt="model(x)",
            globals={"model": model, "x": x},
            num_threads=torch.get_num_threads(),
        )
        measurement = timer.blocked_autorange(min_run_time=min_run_time)
    out.update(
        median_ms=measurement.median * 1e3,
        iqr_ms=measurement.iqr * 1e3,
        measurements=len(measurement.times),
        runs_per_measurement=measurement.number_per_run,
    )
    return out


def measure(
    model,
    dtype,
    device,
    val_loader=None,
    test_loader=None,
    batch_sizes=(1, 128),
    input_shape=(3, 32, 32),
    compiled=False,
    min_run_time=1.0,
    warmup=10,
):
    """Accuracy, size and latency of one already converted model on one device.

    model must already be in `dtype` and on `device`; it is put in eval mode.
    Returns a flat dictionary. A compilation failure is recorded, not raised.
    """
    model.eval()
    row = {
        "dtype": str(dtype).replace("torch.", ""),
        "device": str(device),
        "mode": "compiled" if compiled else "eager",
        "status": "ok",
        "error": "",
        "state_dict_mb": state_dict_bytes(model) / 1e6,
        "file_mb": saved_file_bytes({k: v.cpu() for k, v in model.state_dict().items()})
        / 1e6,
    }
    try:
        if val_loader is not None:
            runner = CastInputs(compile_model(model) if compiled else model, dtype)
            for split, loader in (("val", val_loader), ("test", test_loader)):
                metrics = evaluate(runner, loader, device)
                row[f"{split}_accuracy"], row[f"{split}_loss"] = (
                    metrics["accuracy"],
                    metrics["loss"],
                )
        with benchmark_mode():
            for batch in batch_sizes:
                generator = torch.Generator().manual_seed(batch)
                x = torch.randn(batch, *input_shape, generator=generator).to(
                    device, dtype
                )
                runner = compile_model(model) if compiled else model
                timing = time_forward(runner, x, device, min_run_time, warmup)
                if compiled:
                    timing["compile_s"] = timing["first_call_s"]
                row.update({f"{key}_bs{batch}": value for key, value in timing.items()})
    except Exception as error:  # e.g. a dtype/device combination inductor rejects
        row["status"] = "failed"
        row["error"] = f"{type(error).__name__}: {str(error).splitlines()[0][:300]}"
    finally:
        torch._dynamo.reset()
    print(
        {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()},
        flush=True,
    )
    return row


def onednn_isa():
    """oneDNN prints its selected ISA only in verbose mode; ask a short subprocess."""
    code = (
        "import torch\nc=torch.nn.Conv2d(8,8,3).eval().to(dtype=torch.bfloat16)\n"
        "with torch.inference_mode(): c(torch.randn(1,8,8,8,dtype=torch.bfloat16))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={**os.environ, "ONEDNN_VERBOSE": "1"},
        timeout=120,
    )
    lines = (result.stdout + result.stderr).splitlines()
    isa = next((line.split("isa:")[1] for line in lines if "isa:" in line), "unknown")
    kernel = next(
        (line.split(",")[6] for line in lines if ",exec,cpu,convolution," in line),
        "unknown",
    )
    return {"isa": isa, "bf16_convolution_kernel": kernel}


def hardware_info():
    info = {
        "platform": platform.platform(),
        "cpu_threads_used": torch.get_num_threads(),
        "logical_cpus": os.cpu_count(),
        "torch_cpu_capability": torch.backends.cpu.get_cpu_capability(),
    }
    cpuinfo = (
        Path("/proc/cpuinfo").read_text() if Path("/proc/cpuinfo").exists() else ""
    )
    info["cpu_model"] = next(
        (
            line.split(":", 1)[1].strip()
            for line in cpuinfo.splitlines()
            if line.startswith("model name")
        ),
        platform.processor(),
    )
    flags = set(
        next(
            (
                line.split(":", 1)[1].split()
                for line in cpuinfo.splitlines()
                if line.startswith("flags")
            ),
            [],
        )
    )
    wanted = (
        "avx2",
        "f16c",
        "avx_vnni",
        "avx512f",
        "avx512_bf16",
        "avx512_fp16",
        "amx_tile",
        "amx_bf16",
        "amx_fp16",
        "avx_ne_convert",
        "avx_vnni_int8",
    )
    info["cpu_flags"] = {flag: flag in flags for flag in wanted}
    info["cpu_flags_note"] = (
        "/proc/cpuinfo may omit newer flags such as avx_ne_convert; "
        "the oneDNN ISA below is what the kernels actually use."
    )
    info["onednn"] = onednn_isa()
    info["mkldnn_bf16_supported"] = bool(torch.ops.mkldnn._is_mkldnn_bf16_supported())
    info["mkldnn_fp16_supported"] = bool(torch.ops.mkldnn._is_mkldnn_fp16_supported())
    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)
        info.update(
            gpu=properties.name,
            gpu_memory_gb=properties.total_memory / 1e9,
            gpu_capability=".".join(map(str, torch.cuda.get_device_capability(0))),
            gpu_bf16_supported=torch.cuda.is_bf16_supported(),
            cudnn=torch.backends.cudnn.version(),
            cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
            matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        )
    return info


def write_rows(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def exercise1(args, devices, val_loader, test_loader, output_dir, hardware):
    rows = []
    for device in devices:
        for name, dtype in DTYPES.items():
            for compiled in (False, True):
                # Tip 2: reload the original float32 weights before every conversion.
                model = load_model(args.baseline, "cpu").to(device=device, dtype=dtype)
                row = measure(
                    model,
                    dtype,
                    device,
                    val_loader,
                    test_loader,
                    args.batch_sizes,
                    compiled=compiled,
                    min_run_time=args.min_run_time,
                    warmup=args.warmup,
                )
                row["model"] = "ConvNet"
                rows.append(row)
                write_json(
                    output_dir / "exercise1_results.json",
                    {"hardware": hardware, "torch": torch.__version__, "rows": rows},
                )
                write_rows(output_dir / "exercise1_results.csv", rows)
                del model
    return rows


def exercise1_resnet(args, devices, output_dir, hardware):
    """Question 3: torchvision has no ResNet150, so ResNet152 (random weights) is used."""
    from torchvision.models import resnet152

    torch.manual_seed(args.seed)
    reference = {k: v.clone() for k, v in resnet152(weights=None).state_dict().items()}
    shape = (3, args.resnet_size, args.resnet_size)
    rows, memory = [], []
    result = {
        "hardware": hardware,
        "torch": torch.__version__,
        "model": "torchvision resnet152",
        "weights": None,
        "input_shape": list(shape),
        "parameters": sum(
            v.numel()
            for k, v in reference.items()
            if not k.endswith(("running_mean", "running_var", "num_batches_tracked"))
        ),
        "rows": rows,
        "gpu_memory_sweep": memory,
    }

    def fresh(device, dtype):
        model = resnet152(weights=None)
        model.load_state_dict(reference)
        return model.to(device=device, dtype=dtype)

    def save():
        write_json(output_dir / "exercise1_resnet152.json", result)
        write_rows(output_dir / "exercise1_resnet152.csv", rows)

    for device in devices:
        for name, dtype in DTYPES.items():
            for compiled in (False, True):
                row = measure(
                    fresh(device, dtype),
                    dtype,
                    device,
                    batch_sizes=args.resnet_batch_sizes,
                    input_shape=shape,
                    compiled=compiled,
                    min_run_time=args.min_run_time,
                    warmup=args.warmup,
                )
                row["model"] = "ResNet152"
                rows.append(row)
                save()
    if "cuda" in devices:
        # Peak allocated memory against batch size, eager mode, for the 4 GB question.
        for name, dtype in DTYPES.items():
            model = fresh("cuda", dtype).eval()
            for batch in args.memory_batch_sizes:
                entry = {"dtype": name, "batch_size": batch}
                try:
                    with benchmark_mode():
                        x = torch.randn(batch, *shape, device="cuda", dtype=dtype)
                        timing = time_forward(model, x, "cuda", args.min_run_time, 3)
                    entry.update(
                        peak_memory_mb=timing["peak_memory_mb"],
                        steady_peak_memory_mb=timing["steady_peak_memory_mb"],
                        weights_mb=state_dict_bytes(model) / 1e6,
                        input_mb=x.numel() * x.element_size() / 1e6,
                        median_ms=timing["median_ms"],
                        images_per_s=batch / timing["median_ms"] * 1e3,
                    )
                    del x
                except torch.OutOfMemoryError as error:
                    entry["error"] = (
                        f"OutOfMemoryError: {str(error).splitlines()[0][:200]}"
                    )
                memory.append(entry)
                print(entry, flush=True)
                save()
            del model
            torch.cuda.empty_cache()
    save()
    return result


"""
Exercise 2: Manual linear quantization

In a first step, we will manually perform the linear quantization on a given layer. Our target data types will be 16-bit and 8-bit integer.

You have to:
1) Extract the weights of a given layer.
2) Get the minimum and maximum of these weights
3) Compute the scaling S and the bias z as explained in the course.
4) Quantize the weights to obtained Q

[QUESTIONS]
From S, z, and Q, de-quantize the weights (i.e., recompute the weights in float following the formula), and compute the
squared error between the original weights and the dequantized ones. Comment on the obtained results.

How many parameters do you have to save in you wanted to re-load the model later?
"""

INT_TYPES = {8: torch.int8, 16: torch.int16}


def linear_quantize(weight, bits):
    """Asymmetric (affine) per-tensor quantization of a float32 tensor."""
    info = torch.iinfo(INT_TYPES[bits])
    q_min, q_max = info.min, info.max
    w_min, w_max = weight.min(), weight.max()
    scale = (w_max - w_min) / (q_max - q_min)
    zero_point = torch.clamp(torch.round(q_min - w_min / scale), q_min, q_max)
    q = torch.clamp(torch.round(weight / scale + zero_point), q_min, q_max).to(
        INT_TYPES[bits]
    )
    return q, scale, zero_point.to(INT_TYPES[bits]), q_min, q_max


def dequantize(q, scale, zero_point):
    return scale * (q.float() - zero_point.float())


def quantization_error(weight, bits):
    q, scale, zero_point, q_min, q_max = linear_quantize(weight, bits)
    restored = dequantize(q, scale, zero_point)
    error = weight.double() - restored.double()
    s = scale.item()
    return {
        "bits": bits,
        "q_min": q_min,
        "q_max": q_max,
        "numel": weight.numel(),
        "w_min": weight.min().item(),
        "w_max": weight.max().item(),
        "scale": s,
        "zero_point": int(zero_point.item()),
        "q_used_min": int(q.min().item()),
        "q_used_max": int(q.max().item()),
        "sum_squared_error": error.pow(2).sum().item(),
        "mean_squared_error": error.pow(2).mean().item(),
        "uniform_noise_mse_s2_over_12": s * s / 12,
        "max_abs_error": error.abs().max().item(),
        "half_scale": s / 2,
        "excess_over_half_scale": error.abs().max().item() - s / 2,
        # W_hat is itself a float32 number, so S/2 can only hold up to float32 resolution.
        "float32_ulp_at_max_abs_weight": torch.finfo(torch.float32).eps
        * weight.abs().max().item(),
        "max_error_within_half_scale": error.abs().max().item()
        <= s / 2 + torch.finfo(torch.float32).eps * weight.abs().max().item(),
        "weight_variance": weight.double().var().item(),
        "sqnr_db": 10
        * torch.log10(weight.double().pow(2).mean() / error.pow(2).mean()).item(),
    }


def quantized_layers(model):
    return [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear))
    ]


def quantized_checkpoint(model, bits):
    """What must be stored: Q + (S, z) per Conv/Linear weight; everything else stays float32."""
    state, weights = {}, {f"{name}.weight" for name, _ in quantized_layers(model)}
    for key, value in model.state_dict().items():
        if key in weights:
            q, scale, zero_point, *_ = linear_quantize(value.detach().cpu(), bits)
            state[key + ".q"], state[key + ".scale"], state[key + ".zero_point"] = (
                q,
                scale.reshape(1),
                zero_point.reshape(1),
            )
        elif not key.endswith("num_batches_tracked"):  # training-only counter
            state[key] = value.detach().cpu().clone()
    return state


def restore_checkpoint(state):
    model = ConvNet()
    restored = {}
    for key in model.state_dict():
        if key + ".q" in state:
            restored[key] = dequantize(
                state[key + ".q"],
                state[key + ".scale"][0],
                state[key + ".zero_point"][0],
            )
        elif key in state:
            restored[key] = state[key]
    missing = model.load_state_dict(restored, strict=False)
    assert all(key.endswith("num_batches_tracked") for key in missing.missing_keys), (
        missing
    )
    assert not missing.unexpected_keys, missing
    return model


def storage_accounting(model, bits):
    sd = model.state_dict()
    weights = {f"{name}.weight" for name, _ in quantized_layers(model)}
    integers = sum(sd[key].numel() for key in weights)
    tensors = len(weights)
    float_keys = [
        k for k in sd if k not in weights and not k.endswith("num_batches_tracked")
    ]
    floats = sum(sd[k].numel() for k in float_keys)
    per_channel_scalars = 2 * sum(sd[key].shape[0] for key in weights)
    all_float = [k for k in sd if not k.endswith("num_batches_tracked")]
    all_values = sum(sd[k].numel() for k in all_float)
    fp32_bytes = 4 * all_values
    zero_point_bytes = bits // 8  # z stored in the same integer type as Q
    bytes_per_tensor = (
        integers * bits // 8 + tensors * (4 + zero_point_bytes) + floats * 4
    )
    return {
        "bits": bits,
        "quantized_tensors": tensors,
        "quantized_tensor_names": sorted(weights),
        "integers_Q": integers,
        "scale_and_zero_point_scalars": 2 * tensors,
        "float32_values_kept": floats,
        "float32_tensors_kept": float_keys,
        "total_stored_values": integers + 2 * tensors + floats,
        "float32_reference_values": all_values,
        "bytes_per_tensor_scheme": bytes_per_tensor,
        "float32_bytes": fp32_bytes,
        "compression_vs_float32": fp32_bytes / bytes_per_tensor,
        "per_channel_scale_and_zero_point_scalars": per_channel_scalars,
        "bytes_per_channel_scheme": integers * bits // 8
        + per_channel_scalars // 2 * (4 + zero_point_bytes)
        + floats * 4,
        "everything_quantized": {
            "tensors": len(all_float),
            "integers_Q": all_values,
            "scale_and_zero_point_scalars": 2 * len(all_float),
            "bytes": all_values * bits // 8 + len(all_float) * (4 + zero_point_bytes),
        },
        "num_batches_tracked_dropped": [
            k for k in sd if k.endswith("num_batches_tracked")
        ],
    }


def exercise2(args, device, val_loader, test_loader, output_dir):
    model = load_model(args.baseline, "cpu").eval()
    layers = dict(quantized_layers(model))
    if args.layer not in layers:
        raise ValueError(f"--layer must be one of {sorted(layers)}")
    # 1) extract the weights of the chosen layer (float32, as trained)
    weight = layers[args.layer].weight.detach().clone()
    result = {
        "layer": args.layer,
        "shape": list(weight.shape),
        "scheme": "asymmetric (affine), per tensor, round half to even (torch.round)",
        "formulas": {
            "S": "(w_max - w_min) / (q_max - q_min)",
            "z": "clamp(round(q_min - w_min / S), q_min, q_max)",
            "Q": "clamp(round(W / S + z), q_min, q_max)",
            "W_hat": "S * (Q - z)",
        },
        "selected": {},
        "all_layers": [],
        "accuracy": {},
        "storage": {},
    }
    # 2)-4) min/max, S and z, Q; then de-quantize and measure the error.
    for bits in (8, 16):
        result["selected"][f"int{bits}"] = quantization_error(weight, bits)
    s8, s16 = result["selected"]["int8"], result["selected"]["int16"]
    result["selected"]["mse_ratio_int8_over_int16"] = (
        s8["mean_squared_error"] / s16["mean_squared_error"]
    )
    result["selected"]["scale_ratio_int8_over_int16"] = s8["scale"] / s16["scale"]
    for name, module in quantized_layers(model):
        w = module.weight.detach()
        row = {
            "layer": name,
            "type": type(module).__name__,
            "numel": w.numel(),
            "w_min": w.min().item(),
            "w_max": w.max().item(),
            "abs_max_over_std": (w.abs().max() / w.std()).item(),
        }
        for bits in (8, 16):
            stats = quantization_error(w, bits)
            row.update(
                {
                    f"int{bits}_{key}": stats[key]
                    for key in (
                        "scale",
                        "zero_point",
                        "mean_squared_error",
                        "sum_squared_error",
                        "max_abs_error",
                        "max_error_within_half_scale",
                        "sqnr_db",
                    )
                }
            )
        row["mse_ratio_int8_over_int16"] = (
            row["int8_mean_squared_error"] / row["int16_mean_squared_error"]
        )
        result["all_layers"].append(row)
    write_rows(output_dir / "exercise2_layers.csv", result["all_layers"])

    # Optional: put the dequantized weights back (all Conv/Linear weights) and evaluate.
    for bits in (8, 16):
        state = quantized_checkpoint(model, bits)
        size = saved_file_bytes(state)
        restored = restore_checkpoint(state).to(device)
        metrics = {
            split: evaluate(restored, loader, device)
            for split, loader in (("val", val_loader), ("test", test_loader))
        }
        result["accuracy"][f"int{bits}"] = {**metrics, "saved_file_mb": size / 1e6}
        result["storage"][f"int{bits}"] = storage_accounting(model, bits)
        print(f"int{bits}", result["accuracy"][f"int{bits}"], flush=True)
    reference = load_model(args.baseline, device)
    result["accuracy"]["float32"] = {
        split: evaluate(reference, loader, device)
        for split, loader in (("val", val_loader), ("test", test_loader))
    }
    result["accuracy"]["float32"]["saved_file_mb"] = (
        Path(args.baseline).stat().st_size / 1e6
    )
    result["accuracy"]["device"] = str(device)
    write_json(output_dir / "exercise2_results.json", result)
    print(json.dumps(result["selected"], indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description="CIFAR100 quantization exercises 1-2")
    parser.add_argument("--exercise", choices=("all", "1", "2"), default="all")
    parser.add_argument(
        "--device",
        choices=("all", "cuda", "cpu"),
        default="all",
        help="Exercise 1 grid devices; Exercise 2 evaluates on CUDA if available",
    )
    parser.add_argument(
        "--output-dir", default=str(Path(__file__).resolve().parent / "artifacts")
    )
    parser.add_argument("--download", action="store_true")
    parser.add_argument(
        "--baseline", default=str(LAB1 / "artifacts/baseline/best_model_params.pt")
    )
    parser.add_argument(
        "--split", default=str(LAB1 / "artifacts/baseline/train_val_split.pt")
    )
    parser.add_argument("--data-dir", default=str(LAB1 / "data"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 128])
    parser.add_argument("--cpu-threads", type=int, default=os.cpu_count())
    parser.add_argument("--min-run-time", type=float, default=1.0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--skip-resnet", action="store_true")
    parser.add_argument("--resnet-size", type=int, default=224)
    parser.add_argument("--resnet-batch-sizes", type=int, nargs="+", default=[1, 32])
    parser.add_argument(
        "--memory-batch-sizes",
        type=int,
        nargs="+",
        default=[1, 8, 16, 32, 64, 128, 256],
    )
    parser.add_argument("--layer", default="features.14")
    args = parser.parse_args()

    torch.set_num_threads(args.cpu_threads)
    devices = (
        [d for d in ("cuda", "cpu") if d == "cpu" or torch.cuda.is_available()]
        if args.device == "all"
        else [args.device]
    )
    if "cuda" in devices and not torch.cuda.is_available():
        parser.error("CUDA requested but not available.")
    output_dir = Path(args.output_dir)
    # Never overwrite previously measured experiments accidentally.
    if output_dir.exists() and any(output_dir.iterdir()):
        parser.error(
            "Output directory is nonempty; choose a new --output-dir for this run."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(args.seed)
    _, val_loader, test_loader = make_loaders(
        args.data_dir, args.split, args.eval_batch_size, args.seed, args.download
    )
    # Step 0: the float32 baseline must reproduce Lab 1 before anything else.
    main_device = "cuda" if torch.cuda.is_available() else "cpu"
    baseline = load_model(args.baseline, main_device)
    check = {
        "device": main_device,
        "validation": evaluate(baseline, val_loader, main_device),
        "test": evaluate(baseline, test_loader, main_device),
        "expected": {"validation": BASELINE_VALIDATION, "test": BASELINE_TEST},
    }
    check["reproduced"] = (
        round(check["validation"]["accuracy"], 4) == BASELINE_VALIDATION
        and round(check["test"]["accuracy"], 4) == BASELINE_TEST
    )
    print("Baseline check:", check, flush=True)
    if not check["reproduced"]:
        raise RuntimeError("The float32 baseline does not reproduce Lab 1's accuracy.")
    del baseline

    hardware = hardware_info()
    write_json(
        output_dir / "config.json",
        {
            **vars(args),
            "devices": devices,
            "environment": environment_info(),
            "hardware": hardware,
            "baseline_check": check,
            "checkpoint_sha256": file_sha256(args.baseline),
            "split_sha256": file_sha256(args.split),
            "quantization_py_sha256": file_sha256(Path(__file__)),
            "accuracy_settings": "Lab 1 seed_everything: deterministic algorithms, cudnn.benchmark off",
            "latency_settings": (
                "torch.utils.benchmark.Timer.blocked_autorange median under "
                "torch.inference_mode, model.eval(), deterministic algorithms off, "
                "cudnn.benchmark on, explicit warm-up before timing"
            ),
            "compile": 'torch.compile(model, mode="max-autotune", fullgraph=True), '
            "torch._dynamo.reset() before every configuration",
        },
    )

    if args.exercise in ("all", "1"):
        exercise1(args, devices, val_loader, test_loader, output_dir, hardware)
        if not args.skip_resnet:
            exercise1_resnet(args, devices, output_dir, hardware)
    if args.exercise in ("all", "2"):
        exercise2(args, main_device, val_loader, test_loader, output_dir)


if __name__ == "__main__":
    main()
