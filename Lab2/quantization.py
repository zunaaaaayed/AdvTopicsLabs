import torch
from torch.export import Dim
from torchvision.transforms import Compose, ToTensor

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import float_formats  # noqa: E402
import linear_quant  # noqa: E402
from common import (  # noqa: E402
    LAB1,
    LAB2,
    environment_info,
    evaluate,
    file_sha256,
    load_model,
    make_loaders,
    seed_everything,
    write_json,
)
from hardware import hardware_info  # noqa: E402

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


def exercise1(args, devices, val_loader, test_loader, output_dir, hardware):
    float_formats.convnet_grid(
        args, devices, val_loader, test_loader, output_dir, hardware
    )
    if not args.skip_resnet:
        float_formats.resnet152_grid(args, devices, output_dir, hardware)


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


def exercise2(args, device, val_loader, test_loader, output_dir):
    return linear_quant.run(args, device, val_loader, test_loader, output_dir)


def parse_args():
    parser = argparse.ArgumentParser(description="CIFAR100 quantization exercises 1-2")
    parser.add_argument("--exercise", choices=("all", "1", "2"), default="all")
    parser.add_argument(
        "--device",
        choices=("all", "cuda", "cpu"),
        default="all",
        help="Exercise 1 grid devices; Exercise 2 evaluates on CUDA if available",
    )
    parser.add_argument("--output-dir", default=str(LAB2 / "artifacts"))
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
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but not available.")
    output_dir = Path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        parser.error("Output directory is nonempty; choose a new --output-dir.")
    return args


def check_baseline(args, device, val_loader, test_loader):
    """The float32 baseline must reproduce Lab 1 before any experiment."""
    baseline = load_model(args.baseline, device)
    check = {
        "device": device,
        "validation": evaluate(baseline, val_loader, device),
        "test": evaluate(baseline, test_loader, device),
        "expected": {"validation": BASELINE_VALIDATION, "test": BASELINE_TEST},
    }
    check["reproduced"] = (
        round(check["validation"]["accuracy"], 4) == BASELINE_VALIDATION
        and round(check["test"]["accuracy"], 4) == BASELINE_TEST
    )
    print("Baseline check:", check, flush=True)
    if not check["reproduced"]:
        raise RuntimeError("The float32 baseline does not reproduce Lab 1's accuracy.")
    return check


def write_config(args, devices, check, hardware, output_dir):
    sources = [LAB2 / "quantization.py", *sorted((LAB2 / "src").glob("*.py"))]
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
            "lab2_source_sha256": {
                str(path.relative_to(LAB2)): file_sha256(path) for path in sources
            },
            "accuracy_settings": (
                "Lab 1 seed_everything: deterministic algorithms, cudnn.benchmark off"
            ),
            "latency_settings": (
                "torch.utils.benchmark.Timer.blocked_autorange median under "
                "torch.inference_mode, model.eval(), deterministic algorithms off, "
                "cudnn.benchmark on, explicit warm-up before timing"
            ),
            "compile": 'torch.compile(model, mode="max-autotune", fullgraph=True), '
            "torch._dynamo.reset() before every configuration",
        },
    )


def main():
    args = parse_args()
    torch.set_num_threads(args.cpu_threads)
    if args.device == "all":
        devices = (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]
    else:
        devices = [args.device]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(args.seed)
    _, val_loader, test_loader = make_loaders(
        args.data_dir, args.split, args.eval_batch_size, args.seed, args.download
    )
    main_device = "cuda" if torch.cuda.is_available() else "cpu"
    check = check_baseline(args, main_device, val_loader, test_loader)
    hardware = hardware_info()
    write_config(args, devices, check, hardware, output_dir)

    if args.exercise in ("all", "1"):
        exercise1(args, devices, val_loader, test_loader, output_dir, hardware)
    if args.exercise in ("all", "2"):
        exercise2(args, main_device, val_loader, test_loader, output_dir)


if __name__ == "__main__":
    main()
