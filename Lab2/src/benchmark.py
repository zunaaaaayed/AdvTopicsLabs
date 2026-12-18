"""Accuracy, size and latency measurement of a converted model."""

import contextlib
import tempfile
import time
from pathlib import Path

import torch
from torch.utils.benchmark import Timer

from common import evaluate


class CastInputs(torch.nn.Module):
    """Cast inputs to the model's dtype; upcast logits so the loss is float32.

    The upcast happens after the model, so it cannot change the predicted class.
    """

    def __init__(self, model, dtype):
        super().__init__()
        self.model, self.dtype = model, dtype

    def forward(self, x):
        return self.model(x.to(self.dtype)).float()


@contextlib.contextmanager
def benchmark_mode():
    """Use PyTorch's performance settings for timing, then restore Lab 1's."""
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
    torch._dynamo.reset()
    return torch.compile(model, mode="max-autotune", fullgraph=True)


def state_dict_bytes(model):
    return sum(t.numel() * t.element_size() for t in model.state_dict().values())


def saved_file_bytes(state):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "state.pt"
        torch.save(state, path)
        return path.stat().st_size


def _sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def time_forward(model, x, device, min_run_time, warmup):
    """Median latency of model(x), plus first-call time and CUDA peak memory.

    peak_memory_mb includes the first call (cuDNN algorithm search, compilation);
    steady_peak_memory_mb is one further call after warm-up.
    """
    cuda = str(device).startswith("cuda")
    out = {}
    with torch.inference_mode():
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            resident = torch.cuda.memory_allocated()
        _sync(device)
        start = time.perf_counter()
        model(x)
        _sync(device)
        out["first_call_s"] = time.perf_counter() - start
        for _ in range(warmup):
            model(x)
        _sync(device)
        if cuda:
            out["peak_memory_mb"] = torch.cuda.max_memory_allocated() / 1e6
            out["resident_before_mb"] = resident / 1e6
            torch.cuda.reset_peak_memory_stats()
            model(x)
            _sync(device)
            out["steady_peak_memory_mb"] = torch.cuda.max_memory_allocated() / 1e6
        # Timer runs single-threaded unless told otherwise.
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
    """Accuracy, size and latency of a model already in `dtype` on `device`.

    Returns a flat dictionary; a compilation failure is recorded, not raised.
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
                row[f"{split}_accuracy"] = metrics["accuracy"]
                row[f"{split}_loss"] = metrics["loss"]
        with benchmark_mode():
            for batch in batch_sizes:
                generator = torch.Generator().manual_seed(batch)
                x = torch.randn(batch, *input_shape, generator=generator)
                x = x.to(device, dtype)
                runner = compile_model(model) if compiled else model
                timing = time_forward(runner, x, device, min_run_time, warmup)
                if compiled:
                    timing["compile_s"] = timing["first_call_s"]
                row.update({f"{key}_bs{batch}": value for key, value in timing.items()})
    except Exception as error:
        row["status"] = "failed"
        row["error"] = f"{type(error).__name__}: {str(error).splitlines()[0][:300]}"
    finally:
        torch._dynamo.reset()
    print(
        {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()},
        flush=True,
    )
    return row
