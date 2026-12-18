"""Exercise 1: float32, float16 and bfloat16 on ConvNet and ResNet152."""

import torch
from torchvision.models import resnet152

from benchmark import benchmark_mode, measure, state_dict_bytes, time_forward
from common import DTYPES, load_model, write_json, write_rows


def convnet_grid(args, devices, val_loader, test_loader, output_dir, hardware):
    """Questions 1-2: every format, device and execution mode for ConvNet."""
    rows = []
    for device in devices:
        for dtype in DTYPES.values():
            for compiled in (False, True):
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


def resnet152_grid(args, devices, output_dir, hardware):
    """Question 3: torchvision has no ResNet150, so ResNet152 with random weights."""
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
        for dtype in DTYPES.values():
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
        memory.extend(_gpu_memory_sweep(args, fresh, shape, save))
    save()
    return result


def _gpu_memory_sweep(args, fresh, shape, save):
    """Eager peak memory and throughput against batch size, for the 4 GB question."""
    entries = []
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
                entry["error"] = f"OutOfMemoryError: {str(error).splitlines()[0][:200]}"
            entries.append(entry)
            print(entry, flush=True)
            save()
        del model
        torch.cuda.empty_cache()
    return entries
