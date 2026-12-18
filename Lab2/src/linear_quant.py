"""Exercise 2: asymmetric (affine) per-tensor quantization to int8 and int16."""

import json
from pathlib import Path

import torch

from benchmark import saved_file_bytes
from common import ConvNet, evaluate, load_model, write_json, write_rows

INT_TYPES = {8: torch.int8, 16: torch.int16}
FLOAT32_EPS = torch.finfo(torch.float32).eps


def linear_quantize(weight, bits):
    info = torch.iinfo(INT_TYPES[bits])
    q_min, q_max = info.min, info.max
    w_min, w_max = weight.min(), weight.max()
    scale = (w_max - w_min) / (q_max - q_min)
    zero_point = torch.clamp(torch.round(q_min - w_min / scale), q_min, q_max)
    q = torch.clamp(torch.round(weight / scale + zero_point), q_min, q_max)
    return q.to(INT_TYPES[bits]), scale, zero_point.to(INT_TYPES[bits]), q_min, q_max


def dequantize(q, scale, zero_point):
    return scale * (q.float() - zero_point.float())


def quantization_error(weight, bits):
    q, scale, zero_point, q_min, q_max = linear_quantize(weight, bits)
    error = weight.double() - dequantize(q, scale, zero_point).double()
    s = scale.item()
    max_error = error.abs().max().item()
    # W_hat is a float32 number, so |W - W_hat| <= S/2 holds up to float32 spacing.
    ulp = FLOAT32_EPS * weight.abs().max().item()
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
        "max_abs_error": max_error,
        "half_scale": s / 2,
        "excess_over_half_scale": max_error - s / 2,
        "float32_ulp_at_max_abs_weight": ulp,
        "max_error_within_half_scale": max_error <= s / 2 + ulp,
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


def _is_counter(key):
    return key.endswith("num_batches_tracked")


def quantized_checkpoint(model, bits):
    """Q, S and z for every Conv/Linear weight; all other tensors stay float32."""
    weights = {f"{name}.weight" for name, _ in quantized_layers(model)}
    state = {}
    for key, value in model.state_dict().items():
        if key in weights:
            q, scale, zero_point, *_ = linear_quantize(value.detach().cpu(), bits)
            state[key + ".q"] = q
            state[key + ".scale"] = scale.reshape(1)
            state[key + ".zero_point"] = zero_point.reshape(1)
        elif not _is_counter(key):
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
    assert all(_is_counter(key) for key in missing.missing_keys), missing
    assert not missing.unexpected_keys, missing
    return model


def storage_accounting(model, bits):
    """Values and bytes needed to reload the model; z uses the same type as Q."""
    sd = model.state_dict()
    weights = {f"{name}.weight" for name, _ in quantized_layers(model)}
    integers = sum(sd[key].numel() for key in weights)
    tensors = len(weights)
    float_keys = [k for k in sd if k not in weights and not _is_counter(k)]
    floats = sum(sd[k].numel() for k in float_keys)
    per_channel_scalars = 2 * sum(sd[key].shape[0] for key in weights)
    all_float = [k for k in sd if not _is_counter(k)]
    all_values = sum(sd[k].numel() for k in all_float)
    fp32_bytes = 4 * all_values
    zero_point_bytes = bits // 8
    q_bytes = integers * bits // 8
    bytes_per_tensor = q_bytes + tensors * (4 + zero_point_bytes) + floats * 4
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
        "bytes_per_channel_scheme": q_bytes
        + per_channel_scalars // 2 * (4 + zero_point_bytes)
        + floats * 4,
        "everything_quantized": {
            "tensors": len(all_float),
            "integers_Q": all_values,
            "scale_and_zero_point_scalars": 2 * len(all_float),
            "bytes": all_values * bits // 8 + len(all_float) * (4 + zero_point_bytes),
        },
        "num_batches_tracked_dropped": [k for k in sd if _is_counter(k)],
    }


LAYER_FIELDS = (
    "scale",
    "zero_point",
    "mean_squared_error",
    "sum_squared_error",
    "max_abs_error",
    "max_error_within_half_scale",
    "sqnr_db",
)


def _layer_row(name, module):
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
        row.update({f"int{bits}_{key}": stats[key] for key in LAYER_FIELDS})
    row["mse_ratio_int8_over_int16"] = (
        row["int8_mean_squared_error"] / row["int16_mean_squared_error"]
    )
    return row


def _accuracy(model, device, val_loader, test_loader):
    return {
        split: evaluate(model, loader, device)
        for split, loader in (("val", val_loader), ("test", test_loader))
    }


def run(args, device, val_loader, test_loader, output_dir):
    model = load_model(args.baseline, "cpu").eval()
    layers = dict(quantized_layers(model))
    if args.layer not in layers:
        raise ValueError(f"--layer must be one of {sorted(layers)}")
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
    selected = result["selected"]
    for bits in (8, 16):
        selected[f"int{bits}"] = quantization_error(weight, bits)
    s8, s16 = selected["int8"], selected["int16"]
    selected["mse_ratio_int8_over_int16"] = (
        s8["mean_squared_error"] / s16["mean_squared_error"]
    )
    selected["scale_ratio_int8_over_int16"] = s8["scale"] / s16["scale"]
    result["all_layers"] = [_layer_row(n, m) for n, m in quantized_layers(model)]
    write_rows(output_dir / "exercise2_layers.csv", result["all_layers"])

    for bits in (8, 16):
        state = quantized_checkpoint(model, bits)
        size = saved_file_bytes(state)
        restored = restore_checkpoint(state).to(device)
        result["accuracy"][f"int{bits}"] = {
            **_accuracy(restored, device, val_loader, test_loader),
            "saved_file_mb": size / 1e6,
        }
        result["storage"][f"int{bits}"] = storage_accounting(model, bits)
        print(f"int{bits}", result["accuracy"][f"int{bits}"], flush=True)
    reference = load_model(args.baseline, device)
    result["accuracy"]["float32"] = _accuracy(
        reference, device, val_loader, test_loader
    )
    result["accuracy"]["float32"]["saved_file_mb"] = (
        Path(args.baseline).stat().st_size / 1e6
    )
    result["accuracy"]["device"] = str(device)
    write_json(output_dir / "exercise2_results.json", result)
    print(json.dumps(selected, indent=2))
    return result
