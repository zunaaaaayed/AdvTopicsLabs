"""CPU and GPU description recorded with every run."""

import os
import platform
import subprocess
import sys
from pathlib import Path

import torch

CPU_FLAGS = (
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


def onednn_isa():
    """ISA and bfloat16 convolution kernel that oneDNN selects on this CPU.

    oneDNN reports them only in verbose mode, so a short subprocess is used.
    """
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


def _cpuinfo_field(cpuinfo, name):
    return next(
        (
            line.split(":", 1)[1].strip()
            for line in cpuinfo.splitlines()
            if line.startswith(name)
        ),
        "",
    )


def hardware_info():
    cpuinfo_path = Path("/proc/cpuinfo")
    cpuinfo = cpuinfo_path.read_text() if cpuinfo_path.exists() else ""
    flags = set(_cpuinfo_field(cpuinfo, "flags").split())
    info = {
        "platform": platform.platform(),
        "cpu_threads_used": torch.get_num_threads(),
        "logical_cpus": os.cpu_count(),
        "torch_cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "cpu_model": _cpuinfo_field(cpuinfo, "model name") or platform.processor(),
        "cpu_flags": {flag: flag in flags for flag in CPU_FLAGS},
        "cpu_flags_note": (
            "/proc/cpuinfo may omit newer flags such as avx_ne_convert; "
            "the oneDNN ISA below is what the kernels actually use."
        ),
        "onednn": onednn_isa(),
        "mkldnn_bf16_supported": bool(torch.ops.mkldnn._is_mkldnn_bf16_supported()),
        "mkldnn_fp16_supported": bool(torch.ops.mkldnn._is_mkldnn_fp16_supported()),
    }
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
