"""Unified hardware detection for AMD ROCm, NVIDIA CUDA (Colab), Windows DirectML, and CPU."""

from __future__ import annotations

import os
import platform
from dataclasses import asdict, dataclass
from typing import Any

import torch


@dataclass
class HardwareInfo:
    backend: str  # "rocm" | "cuda" | "directml" | "cpu"
    torch_device: str  # "cuda" | "privateuseone:0" | "cpu"
    gpu_name: str
    vram_gb: float
    torch_version: str
    accelerator_version: str
    cpu_count: int
    os_platform: str
    hsa_override_gfx: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _try_directml() -> tuple[Any, str] | None:
    try:
        import torch_directml  # type: ignore[import-not-found]

        if torch_directml.is_available():
            dev = torch_directml.device()
            name = torch_directml.device_name(0)
            return dev, str(name)
    except ImportError:
        return None
    return None


def detect_hardware() -> HardwareInfo:
    """Detect active PyTorch accelerator (ROCm, CUDA, Windows DirectML, or CPU)."""
    cpu_count = os.cpu_count() or 1
    hip_ver = getattr(torch.version, "hip", None)
    cuda_ver = getattr(torch.version, "cuda", None)
    hsa_override = os.environ.get("HSA_OVERRIDE_GFX_VERSION", "")

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_name = props.name
        vram_gb = round(props.total_memory / (1024**3), 2)
        if hip_ver:
            return HardwareInfo(
                backend="rocm",
                torch_device="cuda",
                gpu_name=gpu_name,
                vram_gb=vram_gb,
                torch_version=torch.__version__,
                accelerator_version=f"ROCm/HIP {hip_ver}",
                cpu_count=cpu_count,
                os_platform=platform.platform(),
                hsa_override_gfx=hsa_override,
            )
        return HardwareInfo(
            backend="cuda",
            torch_device="cuda",
            gpu_name=gpu_name,
            vram_gb=vram_gb,
            torch_version=torch.__version__,
            accelerator_version=f"CUDA {cuda_ver}",
            cpu_count=cpu_count,
            os_platform=platform.platform(),
            hsa_override_gfx=hsa_override,
        )

    dml = _try_directml()
    if dml is not None:
        dev, name = dml
        return HardwareInfo(
            backend="directml",
            torch_device=str(dev),
            gpu_name=name,
            vram_gb=0.0,
            torch_version=torch.__version__,
            accelerator_version="DirectML (DirectX 12)",
            cpu_count=cpu_count,
            os_platform=platform.platform(),
            hsa_override_gfx=hsa_override,
        )

    accel_ver = (
        f"ROCm build ({hip_ver}) - GPU not visible"
        if hip_ver
        else (f"CUDA build ({cuda_ver}) - GPU not visible" if cuda_ver else "CPU-only")
    )
    return HardwareInfo(
        backend="cpu",
        torch_device="cpu",
        gpu_name="None (CPU fallback)",
        vram_gb=0.0,
        torch_version=torch.__version__,
        accelerator_version=accel_ver,
        cpu_count=cpu_count,
        os_platform=platform.platform(),
        hsa_override_gfx=hsa_override,
    )


def select_device(requested: str = "auto") -> tuple[str | torch.device, HardwareInfo]:
    """Resolve `auto` | `cuda` | `rocm` | `directml` | `cpu` into a PyTorch device."""
    info = detect_hardware()
    req = requested.lower().strip()
    if req == "auto":
        if info.backend == "directml":
            dml = _try_directml()
            if dml is not None:
                return dml[0], info
        return info.torch_device, info
    if req in ("cuda", "rocm", "gpu"):
        if info.torch_device == "cuda":
            return "cuda", info
        raise RuntimeError(
            f"Requested device '{requested}' but no CUDA/ROCm GPU is visible to PyTorch "
            f"(detected: {info.accelerator_version})."
        )
    if req in ("directml", "dml"):
        dml = _try_directml()
        if dml is not None:
            return dml[0], info
        raise RuntimeError(
            "Requested 'directml' but `torch-directml` is not installed or unavailable."
        )
    if req == "cpu":
        return "cpu", info
    return req, info
