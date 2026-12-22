"""Read-only capability checks. No Torch import, training context or tensor allocation."""

from __future__ import annotations

import ctypes
import os
import platform
import re
from importlib import metadata
from typing import Any

# Nominal FP32 FMA ceilings, separate from Tensor Core throughput or measurements.
# https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5060-family/
ROOFLINES = {
    "NVIDIA GeForce RTX 5060 Ti": {"memory_gb_s": 448, "fp32_tflops": 2 * 4608 * 2.57 / 1000},
    "NVIDIA GeForce RTX 5060": {"memory_gb_s": 448, "fp32_tflops": 2 * 3840 * 2.50 / 1000},
}


def _cuda_bus_id(ordinal: int) -> str:
    """Resolve the logical ordinal after CUDA_VISIBLE_DEVICES, including order/UUID masks."""
    cuda = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
    device = ctypes.c_int()
    bus = ctypes.create_string_buffer(32)
    for fn, args in [
        ("cuInit", (0,)),
        ("cuDeviceGet", (ctypes.byref(device), ordinal)),
        ("cuDeviceGetPCIBusId", (bus, len(bus), device)),
    ]:
        status = getattr(cuda, fn)(*args)
        if status:
            raise RuntimeError(f"{fn} returned CUDA error {status} for cuda:{ordinal}")
    return bus.value.decode("ascii")


def probe(device: str = "cuda:0", *, live: bool = False) -> dict[str, Any]:
    """Missing CUDA is a reported capability, never a reason to silently pick another GPU."""
    out: dict[str, Any] = {"device": device, "available": False}
    if device == "cpu":
        return {**out, "available": True, "processor": platform.machine()}
    if not re.fullmatch(r"cuda:[0-9]+", device):
        raise ValueError("Select 'cpu' or an explicit 'cuda:N' device")
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() in {"", "-1"}
        and "CUDA_VISIBLE_DEVICES" in os.environ
    ):
        return {**out, "error": "CUDA_VISIBLE_DEVICES hides all devices"}
    try:
        import pynvml as nv
    except ImportError as exc:
        return {**out, "error": str(exc)}
    try:
        bus = _cuda_bus_id(int(device.split(":")[1]))
        nv.nvmlInit()
        try:
            h = nv.nvmlDeviceGetHandleByPciBusId(bus)
            name = nv.nvmlDeviceGetName(h)
            ram = nv.nvmlDeviceGetMemoryInfo(h)
            major, minor = nv.nvmlDeviceGetCudaComputeCapability(h)
            version = nv.nvmlSystemGetCudaDriverVersion_v2()
            out.update(
                available=True,
                bus=bus,
                name=name,
                uuid=nv.nvmlDeviceGetUUID(h),
                compute_capability=f"sm_{major}{minor}",
                total_bytes=ram.total,
                driver=nv.nvmlSystemGetDriverVersion(),
                roofline=ROOFLINES.get(name),
                cuda_driver_api=f"{version // 1000}.{version % 1000 // 10}",
            )
            if live:
                out.update(used_bytes=ram.used, free_bytes=ram.free)
                for key, reader in {
                    "temperature_c": lambda: nv.nvmlDeviceGetTemperature(
                        h, nv.NVML_TEMPERATURE_GPU
                    ),
                    "power_w": lambda: nv.nvmlDeviceGetPowerUsage(h) / 1000,
                    "sm_mhz": lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM),
                    "throttle_reasons": lambda: nv.nvmlDeviceGetCurrentClocksEventReasons(h),
                    "gpu_util_pct": lambda: nv.nvmlDeviceGetUtilizationRates(h).gpu,
                }.items():
                    try:
                        out[key] = reader()
                    except (nv.NVMLError, AttributeError) as exc:
                        out.setdefault("sensor_errors", {})[key] = str(exc)
        finally:
            nv.nvmlShutdown()
    except (nv.NVMLError, AttributeError, OSError, RuntimeError) as exc:
        out["error"] = str(exc)
    return out


def environment(device: str) -> dict:
    """Keep changing telemetry out of the fingerprint used for immutable lineage."""
    packages = {}
    for pkg in (
        "forged-in-tokens",
        "polars",
        "tokenizers",
        "numpy",
        "pydantic",
        "regex",
        "datasketch",
        "torch",
        "triton",
        "liger-kernel",
        "torchao",
        "nvidia-ml-py",
    ):
        try:
            packages[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            packages[pkg] = None
    gpu = probe(device)
    cuda = gpu["available"] and device.startswith("cuda:")
    return {
        "python": platform.python_version(),
        "system": platform.platform(),
        "packages": packages,
        "hardware": gpu,
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "kernel_candidates": {
            "eager": bool(packages["torch"]),
            "chunked_torch": bool(packages["torch"]),
            "liger": bool(
                cuda and packages["torch"] and packages["triton"] and packages["liger-kernel"]
            ),
            "torchao_float8": bool(cuda and packages["torch"] and packages["torchao"]),
            "torchao_mxfp8": bool(
                cuda
                and packages["torch"]
                and packages["torchao"]
                and int(gpu["compute_capability"][3:]) >= 100
            ),
        },
        "active_kernels": [],
    }
