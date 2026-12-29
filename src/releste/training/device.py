"""What Releste trains with: PyTorch on the CPU."""

from __future__ import annotations

import os
import platform

import torch

DEVICE = "cpu"


def describe_machine() -> dict[str, object]:
    return {
        "device": DEVICE,
        "cpu_count": os.cpu_count() or 1,
        "torch_threads": torch.get_num_threads(),
        "torch_version": torch.__version__,
        "os_platform": platform.platform(),
    }
